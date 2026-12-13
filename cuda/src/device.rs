//! Device-resident model weights and the dense/hybrid decode path.
//!
//! Milestones A and B of the CUDA host layer. The model runs entirely on
//! device, following the per-layer order of `engine::forward` and the CUDA
//! fast-path kernel selection:
//!
//! - dense BF16/F32 projections use `cublasGemmEx`;
//! - cached int8 weights use `mantleCudaQuantMatVecInt8BlocksF32`, with the
//!   fused multi-segment launch for attention Q|gate|K|V and FFN up|gate;
//! - raw `q4` / `k4` weights use `mantleCudaQuantMatVecQ4F32` /
//!   `mantleCudaQuantMatVecK4F32` on the on-disk payload, no int8 expansion;
//! - raw `nq4` and `tq` weights stay packed too: decode uses
//!   `mantleCudaQuantDecodeTableDp4a` and prefill the
//!   `mantleCudaQuantMatVecTableBatch*` kernels;
//! - the LFM2/LFM3 short-conv block uses `mantleCudaShortConvDepthwise`.
//!
//! # Residency
//!
//! Every weight is uploaded once at load and never moves again. The loader
//! plans the resident bytes and uses the plan only as an early, cheap refusal:
//! if weights, scratch and the KV cache at the smallest acceptable context
//! (the fitting floor, or the explicit context) cannot fit in free device
//! memory, it returns [`DeviceError::InsufficientVram`] before uploading
//! anything.
//!
//! Allocation then runs in this order: weights and aux tensors, per-layer
//! inputs, the cuBLAS handle, scratch, and the context-independent state of a
//! looped decoder. Free memory is read again, and only then is the context
//! chosen and the KV cache allocated. With [`DeviceOptions::fit_context`] set,
//! that is the largest context whose KV cache fits the measured free memory
//! less [`FIT_HEADROOM`], down to the given floor. Without it, an explicit
//! context that does not fit the measured memory is refused with the real
//! numbers rather than failing inside `cudaMalloc`.
//! The plan is a lower bound: it omits the cuBLAS handle and the allocator
//! rounding of every buffer of 2 MiB or more, so a refusal from it is certain
//! and a pass is confirmed by the measurement. [`DeviceOptions::vram_budget`]
//! still caps the plan on top of the device.
//! [`ResidencyReport`] records both contexts and the measured resident bytes
//! beside the planned ones.
//! There is no silent per-layer streaming.
//!
//! With [`DeviceOptions::host_routed_experts`] set, a routed (MoE) layer's
//! router and experts are the exception: they stay mapped in host memory and
//! the block runs on the CPU between the device FFN norm and residual (see
//! `HostRoutedFfn`). Each token moves one input row down and one output row up
//! per routed layer; the experts never cross the bus.
//!
//! The token embedding table is resident in its stored format when it is tied
//! to the output projection (it then costs nothing) or fits beside the
//! requested context, and one row is gathered and dequantized on the device per
//! token. Otherwise one row is produced on the host per token and queued to the
//! device, which keeps a large table off the card at the cost of one
//! asynchronous copy per token. The Gemma 4 per-layer table always stays on the
//! host.
//!
//! # Synchronisation
//!
//! One stream, no intermediate synchronisation. `forward_token` returns only
//! after the blocking download of the logits; `forward_token_argmax` downloads
//! only the selected index. Both are the sampling boundary.
//!
//! # Supported subset
//!
//! Dense or quantized attention and gated SiLU/GELU FFN layers (including
//! heterogeneous per-layer head dimensions, KV head counts, and FFN widths),
//! the LFM2/LFM3 short-conv block, Qwen3.5 Gated DeltaNet and fused Q+gate
//! attention, per-head Q/K/V norms, `value_from_key`, shared-KV consumer
//! layers, per-layer input (PLE) gated residuals, BF16 activation rounding,
//! per-layer residual scalars, attention output gates, sandwich post-attention
//! and post-FFN norms, optional projection biases, partial (zero-tail) RoPE
//! and sliding windows, looped and block-attention-residual stacks, native
//! `NVFP4`/`MXFP8` routed MoE layers on device, and arbitrary routed MoE layers
//! on the host as above. Gemma 4 MoE, non-native MoE without host routing, and
//! Mamba are rejected with a typed error at load. Multimodal containers whose
//! text decoder lies inside this subset still load for text-only decoding.

mod cost;
mod generate;
mod looped;
mod mtp;
mod prefill;
mod streams;

pub use prefill::PrefillStats;
use streams::{
    DeviceHeadInput, DeviceNgramEmbedding, DeviceResidual, StreamScratch, account_mixer_weights,
    account_ngram_weights, layer_is_qsa_sparse, planned_stream_aux_bytes, prepare_ngram_rows,
    run_stream_decoder_layers_inner, stream_dims, upload_mixer, upload_ngram, validate_streams,
};

use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::path::Path;
use std::rc::Rc;

use mantle_engine::forward::{
    MoeScratch, moe_block, moe_block_prerouted, moe_block_seq, moe_scratch_widths,
};
use mantle_engine::kv::KvDtype;
use mantle_engine::loader::{self, LoadError, LoadOptions};
use mantle_engine::model::Mat;
use mantle_engine::profile::Phase;

use crate::nvtx::{self, nvtx_range};
use crate::profile::{Compute, Cost, Op, Stage, StageGuard, span};
use mantle_engine::runtime::{
    ConvKernel, DeltaNetLayer, GateActivation, HeadInput, Instance, Layer, LoadedVec,
    MoEActivation, MoEExperts, MoELayer, MoEShared, Residual, StackedMat, StackedRows, Weight,
    largest_context_within,
};
use mantle_kernels::gemm::quant::{QuantMat, dequantize_row};
use mantle_kernels::quant::{K6_BLOCK_BYTES, K6Weights, decode_k6_row};
use mcf::DType as ModelDType;

use crate::graph::{CudaGraphExec, capture_graph, capture_graph_no_warmup};
use crate::moe::{
    NativeRoutedBatchScratch, RoutedActivation, TableExpertLayout, TableExpertMatrix,
    TableGateUpLayout, TablePreQuant, TableRoutedBatchScratch, TableRoutedScratch,
    dot_sigmoid_scale_f32, routed_table_ffn_batch, table_mat_regions,
};
use crate::{
    AttentionOutEpilogue, AttentionSplits, Blas, Cuda, CudaError, DECODE_MAX_CHUNKS, DType,
    DeviceBuffer, EmbeddingFormat, EmbeddingTable, GatedActivation, GemmShape, PinnedBuffer,
    QkPrep, QkSide, QuantActivation, QuantK4Segment, QuantSegment, QuantTableSegment, QuantTarget,
    ResidualRmsNorm, StreamEvent, TableFormat, act_mul_quantize, add_vectors, add_vectors_n,
    argmax_into_n, attention_decode_mixed_biased_epilogue, attention_decode_mixed_selected,
    attention_inner_f16_cache, attention_inner_f16_cache_dev, attention_inner_mixed_cache,
    attention_inner_mixed_cache_dev, attn_gate_scale_quant, convert_f32_to_bf16_n, decode_chunks,
    decode_head_warps, deltanet_conv_silu_batch, deltanet_prefill_batch, embed_gather,
    embed_gather_dev, gelu_mul_n, logit_softcap, qk_prep_store_kv_q8, qsa_score_blocks_u64_at,
    qsa_select_positions, qsa_step_tail_compress, qsa_topk_temp_bytes, quant_decode_dp4a,
    quant_decode_dp4a_multi, quant_decode_dp4a_multi_split, quant_decode_k4_dp4a,
    quant_decode_k4_dp4a_multi, quant_decode_quantize_x, quant_decode_table_dp4a_multi,
    quant_matvec_int8_blocks, quant_matvec_int8_blocks_multi, quant_matvec_k4, quant_matvec_q4,
    quant_matvec_table, rmsnorm, rmsnorm_gated_heads_quant, rmsnorm_rows, round_bf16_n,
    scale_by_sigmoid_rows, scale_f32_in_place, scale_f32_in_place_n, shortconv_depthwise,
    shortconv_depthwise_exact, silu_mul_n, small_bf16_matvec_f32_slice, small_bf16_matvec2_f32,
    split_fused_q_gate, store_kv_pairs_f16, store_kv_pairs_f16_dev,
    store_kv_pairs_q8_row_broadcast, store_kv_pairs_q8_row_broadcast_dev,
    supports_fused_out_gate_quant,
};

/// Errors from device loading and decoding.
#[derive(Debug)]
pub enum DeviceError {
    /// A CUDA runtime, cuBLAS or validation failure.
    Cuda(CudaError),
    /// The model could not be loaded by the engine loader.
    Load(LoadError),
    /// The container declares something outside the device subset.
    Unsupported(String),
    /// A tensor does not have the shape the device path validated at load.
    Shape { tensor: String, message: String },
    /// The resident set does not fit in the available device memory. `weights`,
    /// `kv` and `scratch` add up to `needed`; `kv` is for `context` positions.
    /// Once weights are uploaded, `weights` is the larger of the plan and the
    /// measured upload.
    InsufficientVram {
        needed: usize,
        free: usize,
        weights: usize,
        kv: usize,
        scratch: usize,
        context: usize,
    },
    /// The position is past the cache allocated at load.
    ContextExceeded { pos: usize, max: usize },
    /// The token id is outside the embedding table.
    TokenOutOfRange { token: u32, vocab: usize },
    /// A quantized payload is malformed.
    Quant { tensor: String, message: String },
}

use human_repr::HumanCount;

impl std::fmt::Display for DeviceError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cuda(error) => write!(formatter, "{error}"),
            Self::Load(error) => write!(formatter, "{error}"),
            Self::Unsupported(message) => write!(formatter, "unsupported on device: {message}"),
            Self::Shape { tensor, message } => write!(formatter, "{tensor}: {message}"),
            Self::InsufficientVram {
                needed,
                free,
                weights,
                kv,
                scratch,
                context,
            } => {
                let bytes = |n: &usize| u64::try_from(*n).unwrap_or(u64::MAX).human_count_bytes();
                write!(
                    formatter,
                    "model needs {} of device memory (weights {}, KV cache {} for {context} tokens, \
                     scratch {}), {} free",
                    bytes(needed),
                    bytes(weights),
                    bytes(kv),
                    bytes(scratch),
                    bytes(free)
                )
            }
            Self::ContextExceeded { pos, max } => {
                write!(formatter, "context length exceeded: {pos} >= {max}")
            }
            Self::TokenOutOfRange { token, vocab } => {
                write!(formatter, "token id {token} out of range (vocab {vocab})")
            }
            Self::Quant { tensor, message } => write!(formatter, "{tensor}: {message}"),
        }
    }
}

impl std::error::Error for DeviceError {}

impl From<CudaError> for DeviceError {
    fn from(error: CudaError) -> Self {
        Self::Cuda(error)
    }
}

impl From<LoadError> for DeviceError {
    fn from(error: LoadError) -> Self {
        Self::Load(error)
    }
}

fn shape(tensor: &str, message: impl Into<String>) -> DeviceError {
    DeviceError::Shape {
        tensor: tensor.to_string(),
        message: message.into(),
    }
}

fn unsupported(message: impl Into<String>) -> DeviceError {
    DeviceError::Unsupported(message.into())
}

fn quant_error(tensor: &str, message: impl Into<String>) -> DeviceError {
    DeviceError::Quant {
        tensor: tensor.to_string(),
        message: message.into(),
    }
}

/// Which cached-int8 decode kernel a device model runs.
///
/// The two are separate numeric contracts (ADR-010). [`Self::Exact`] is the
/// reference kernel: one warp per row with a per-element float fold.
/// [`Self::Fast`] quantizes each activation to int8 per 32-element block and
/// dots it against the int8 weights with `__dp4a`; the integer dots are exact,
/// but the activation quantization and the per-lane float fold are not, so
/// logits differ in the low bits.
#[derive(Clone, Copy, Debug, Default, Hash, PartialEq, Eq)]
pub enum Int8Decode {
    /// Reference per-element float-fold kernel.
    Exact,
    /// int8 `__dp4a` decode with per-block activation quantization.
    #[default]
    Fast,
}

/// Element encoding for the device KV cache.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DeviceKvType {
    /// IEEE binary16 keys and values.
    #[default]
    F16,
    /// Per-row absmax-quantized int8 keys and values with f32 block scales.
    Q8,
}

/// Device memory a fitted context leaves free beyond the plan.
///
/// The fitted context is chosen from measured free memory, so this only covers
/// what is allocated after the KV cache: the cuBLAS workspace, CUDA graphs and
/// allocator granularity. Measured on an RTX 3050 Laptop GPU (2026-12-05, 4096-token
/// context, after load, a 2048-token prefill and 64 decode steps), that was
/// 12 to 98 MiB over five models (Qwen3-0.6B, Qwen3-1.7B.k4, gemma-3-270m,
/// LFM3-1.7B.q8, Qwen3.5-0.8B). Prefill batch buffers come and go per call and
/// shrink their chunk when short, so the rest leaves them room for a few
/// hundred rows rather than forcing token-by-token prefill.
pub const FIT_HEADROOM: usize = 256 << 20;

/// Free-VRAM floor kept after allocating batched prefill scratch so cuBLAS
/// workspace and driver/allocator fragmentation do not trigger OOM mid-prefill.
pub(super) const PREFILL_WORKSPACE_HEADROOM: usize = 64 << 20;

pub(super) fn ensure_prefill_headroom(cuda: &Cuda) -> Result<(), CudaError> {
    let (free, _) = cuda.mem_info()?;
    if free < PREFILL_WORKSPACE_HEADROOM {
        return Err(CudaError::invalid(
            "prefill batch",
            format!(
                "insufficient free VRAM after batch scratch ({free} B < {PREFILL_WORKSPACE_HEADROOM} B)"
            ),
        ));
    }
    Ok(())
}

/// Driver, cuBLAS handle, and allocator fragmentation reserve kept aside by
/// `MoePlacement::Auto` and untied embedding placement against real device
/// free VRAM (omitted under an explicit `vram_budget`, which bounds planned
/// bytes directly).
const AUTO_MOE_DRIVER_OVERHEAD: usize = 144 << 20;

/// Working-context KV reserve kept aside by `MoePlacement::Auto` when fitting
/// context against real device free VRAM (`fit_context` set, no explicit
/// `vram_budget`), so hot experts do not starve interactive context down to
/// the fitting floor.
const AUTO_MOE_FIT_CONTEXT_RESERVE: usize = 16_384;

/// `cudaMalloc` rounds an allocation of this size or more up to a multiple of it.
const ALLOC_GRANULE: usize = 2 << 20;

/// How many int8 terms carry the activations in the tensor-core prefill GEMM.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MmaTerms {
    /// One Q8 block per 32 activations, as llama.cpp's MMQ does. Half the
    /// tensor-core work of [`MmaTerms::Two`].
    #[default]
    One,
    /// A hi/lo split that carries roughly 14 bits of activation precision
    /// instead of 8, for runs that must agree with the per-token path tightly.
    Two,
}

impl MmaTerms {
    /// Parses the `MANTLE_CUDA_MMA_TERMS` value: `2` selects [`MmaTerms::Two`],
    /// anything else (or unset) [`MmaTerms::One`].
    pub fn from_env_value(value: Option<&str>) -> Self {
        if value == Some("2") {
            Self::Two
        } else {
            Self::One
        }
    }
}

/// Where routed MoE experts are placed across layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoePlacement {
    /// All MoE layers run on the device; unsupported MoE layers are refused.
    DeviceOnly,
    /// All MoE layers stay in host memory (`HostRoutedFfn`).
    HostOnly,
    /// Place as many device-capable MoE layers on the device as fit in the
    /// VRAM budget (prioritising higher heat density: visits per byte),
    /// spilling the rest to host memory.
    Auto,
}

/// Load-time options for the device model.
#[derive(Clone, Copy, Debug)]
pub struct DeviceOptions {
    /// Positions the KV cache is allocated for. The loader clamps it to the
    /// container's `max_position_embeddings`.
    pub max_context: usize,
    /// Optional ceiling on resident bytes. `None` accepts whatever the device
    /// reports as free.
    pub vram_budget: Option<usize>,
    /// Cached-int8 decode kernel. See [`Int8Decode`].
    pub int8_decode: Int8Decode,
    /// KV cache storage dtype. See [`DeviceKvType`].
    pub kv_type: DeviceKvType,
    /// Replay static quantized and device-routed FFN kernel sequences.
    /// `MANTLE_CUDA_GRAPHS=0` disables it without a CLI flag.
    pub graph_replay: bool,
    /// Disable sliding-window attention clamping across all layers, allocating
    /// full-context KV caches while keeping each layer's weight geometry.
    pub disable_swa: bool,
    /// When the requested context does not fit, shrink it to the largest that
    /// does, but no lower than this many positions. `None` refuses instead.
    pub fit_context: Option<usize>,
    /// Run routed (mixture-of-experts) FFN layers on the CPU from host memory
    /// while the rest of the model stays on the device. Off, non-native routed
    /// models are refused as unsupported.
    pub host_routed_experts: bool,
    /// Per-layer MoE placement strategy. Overrides `host_routed_experts` when
    /// set (`None` maps `host_routed_experts` false/true to
    /// `DeviceOnly`/`HostOnly`).
    pub moe_placement: Option<MoePlacement>,
    /// Number of loop passes for a looped decoder (`None` uses the container's
    /// `loop_passes_max`).
    pub loop_passes: Option<usize>,
    /// Activation terms in the tensor-core prefill GEMM. See [`MmaTerms`].
    pub mma_terms: MmaTerms,
    /// Time every operation on the device with CUDA events and keep a table
    /// of the totals (see [`DeviceModel::profile_handle`]). Replays no CUDA
    /// graphs, because a replayed FFN is one launch and its operations would
    /// not show.
    pub profile: bool,
    /// Explicitly enable integrated Inkling MTP speculative decoding on device.
    /// Never inferred from container contents.
    pub mtp: bool,
    /// Optional override for MTP draft tokens per round (`None` uses the
    /// container's `block_size - 1`).
    pub mtp_steps: Option<usize>,
}

impl DeviceOptions {
    /// Resolves `moe_placement` with fallback to `host_routed_experts`.
    pub(crate) fn effective_moe_placement(&self) -> MoePlacement {
        match self.moe_placement {
            Some(placement) => placement,
            None if self.host_routed_experts => MoePlacement::HostOnly,
            None => MoePlacement::DeviceOnly,
        }
    }
}

impl Default for DeviceOptions {
    fn default() -> Self {
        Self {
            max_context: 4096,
            vram_budget: None,
            int8_decode: Int8Decode::Fast,
            kv_type: DeviceKvType::F16,
            graph_replay: true,
            disable_swa: false,
            fit_context: None,
            host_routed_experts: false,
            moe_placement: None,
            loop_passes: None,
            mma_terms: MmaTerms::One,
            profile: false,
            mtp: false,
            mtp_steps: None,
        }
    }
}

fn graphs_env_enabled(value: Option<&str>) -> bool {
    !matches!(
        value,
        Some(
            "0" | "f" | "F" | "false" | "False" | "FALSE" | "off" | "OFF" | "no" | "NO" | "n" | "N"
        )
    )
}

/// Counts of direct FFN launches, graph launches, and replay fallbacks.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GraphStats {
    /// FFN sequences submitted directly to the stream.
    pub direct_launches: u64,
    /// FFN sequences submitted through a graph executable.
    pub graph_launches: u64,
    /// Why replay fell back to direct launches.
    pub fallback_reasons: Vec<String>,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
struct QuantGraphMatrix {
    layout: ResidentLayout,
    data: usize,
    scales: usize,
    sub_scales: usize,
    rows: usize,
    cols: usize,
}

impl QuantGraphMatrix {
    fn new(weight: &Resident) -> Option<Self> {
        match weight.layout {
            ResidentLayout::CachedInt8 { .. }
            | ResidentLayout::RawQ4 { .. }
            | ResidentLayout::RawK4 { .. }
            | ResidentLayout::RawTable { .. } => {}
            ResidentLayout::DenseBf16 | ResidentLayout::DenseF32 => return None,
        }
        let scales = weight.buffers.scales.as_deref()?;
        Some(Self {
            layout: weight.layout,
            data: weight.buffers.primary.address(),
            scales: scales.address(),
            sub_scales: weight
                .buffers
                .sub_scales
                .as_deref()
                .map_or(0, DeviceBuffer::address),
            rows: weight.rows,
            cols: weight.cols,
        })
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
struct FfnGraphKey {
    up: QuantGraphMatrix,
    gate: QuantGraphMatrix,
    down: QuantGraphMatrix,
    norm: usize,
    x_quant: usize,
    x_scale: usize,
    act_quant: usize,
    act_scale: usize,
    ffn_up: usize,
    ffn_gate: usize,
    ffn_act: usize,
    proj: usize,
    width: usize,
    hidden: usize,
    mode: Int8Decode,
    activation: FfnActivation,
    gemma4_round: bool,
    /// Width of an activation a fused norm already quantized.
    ready: Option<usize>,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
struct RoutedFfnGraphKey {
    layer_index: usize,
    router: usize,
    input: usize,
    out: usize,
    pre_quant_xq: usize,
    pre_quant_xs: usize,
    mode: Int8Decode,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq)]
struct TokenGraphKey {
    mode: Int8Decode,
    include_embed: bool,
    include_argmax: bool,
    mtp_taps: bool,
    chunk_counts: Vec<u8>,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq)]
pub(super) struct SegmentGraphKey {
    pub(super) start: usize,
    pub(super) end: usize,
    pub(super) mode: Int8Decode,
    pub(super) chunk_counts: Vec<u8>,
}

const TOKEN_GRAPH_CAP: usize = 8;
const SEGMENT_GRAPH_CAP: usize = 64;
const DELTANET_GRAPH_CAP: usize = 128;

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
struct DeltaNetGraphKey {
    recurrent_state: usize,
    conv_state: usize,
    norm: usize,
    proj: usize,
    x_quant: usize,
    x_scale: usize,
    bf16_act: usize,
    qkv: usize,
    a: usize,
    b: usize,
    z: usize,
    conv: usize,
    out: usize,
    v: usize,
    mode: Int8Decode,
    ready: Option<usize>,
}

/// Captured graphs keyed by `K`, evicting the oldest capture when full.
///
/// Dropping one entry rather than the whole map keeps the live keys cached:
/// segment keys change as attention chunk counts grow with the position, so
/// the oldest captures are the ones no longer replayed.
struct BoundedGraphs<K, V = CudaGraphExec> {
    execs: HashMap<K, V>,
    order: VecDeque<K>,
    cap: usize,
}

impl<K: Clone + Eq + std::hash::Hash, V> BoundedGraphs<K, V> {
    fn new(cap: usize) -> Self {
        Self {
            execs: HashMap::new(),
            order: VecDeque::new(),
            cap,
        }
    }

    fn get(&self, key: &K) -> Option<&V> {
        self.execs.get(key)
    }

    fn insert(&mut self, key: K, exec: V) {
        if !self.execs.contains_key(&key) {
            while self.execs.len() >= self.cap {
                let Some(oldest) = self.order.pop_front() else {
                    break;
                };
                self.execs.remove(&oldest);
            }
            self.order.push_back(key.clone());
        }
        self.execs.insert(key, exec);
    }
}

pub(super) struct GraphCache {
    enabled: bool,
    execs: HashMap<FfnGraphKey, CudaGraphExec>,
    routed_execs: HashMap<RoutedFfnGraphKey, CudaGraphExec>,
    token_enabled: bool,
    token_warmed: bool,
    token_execs: Vec<(TokenGraphKey, CudaGraphExec)>,
    segment_enabled: bool,
    segment_warmed: HashSet<(usize, usize)>,
    segment_execs: BoundedGraphs<SegmentGraphKey>,
    deltanet_warmed: HashSet<usize>,
    deltanet_execs: BoundedGraphs<DeltaNetGraphKey>,
    stats: GraphStats,
}

impl GraphCache {
    fn new(enabled: bool) -> Self {
        Self {
            enabled,
            execs: HashMap::new(),
            routed_execs: HashMap::new(),
            token_enabled: enabled,
            token_warmed: false,
            token_execs: Vec::new(),
            segment_enabled: enabled,
            segment_warmed: HashSet::new(),
            segment_execs: BoundedGraphs::new(SEGMENT_GRAPH_CAP),
            deltanet_warmed: HashSet::new(),
            deltanet_execs: BoundedGraphs::new(DELTANET_GRAPH_CAP),
            stats: GraphStats::default(),
        }
    }

    fn run_delta_net<F>(
        &mut self,
        cuda: &Cuda,
        key: DeltaNetGraphKey,
        direct: F,
    ) -> Result<(), DeviceError>
    where
        F: FnMut(&Cuda) -> Result<(), DeviceError>,
    {
        let layer_id = key.recurrent_state;
        let warmed = self.deltanet_warmed.contains(&layer_id);
        Self::capture_or_launch_stateful(
            &mut self.enabled,
            warmed,
            || {
                self.deltanet_warmed.insert(layer_id);
            },
            key,
            &mut self.deltanet_execs,
            |execs, key| execs.get(key),
            |execs, key, exec| execs.insert(key, exec),
            &mut self.stats,
            cuda,
            "deltanet",
            direct,
        )
    }

    pub(super) fn segment_enabled(&self) -> bool {
        self.segment_enabled
    }

    fn run_token<F>(
        &mut self,
        cuda: &Cuda,
        key: TokenGraphKey,
        direct: F,
    ) -> Result<(), DeviceError>
    where
        F: FnMut(&Cuda) -> Result<(), DeviceError>,
    {
        let warmed = self.token_warmed;
        Self::capture_or_launch_stateful(
            &mut self.token_enabled,
            warmed,
            || self.token_warmed = true,
            key,
            &mut self.token_execs,
            |execs, key| execs.iter().find(|(k, _)| k == key).map(|(_, exec)| exec),
            |execs, key, exec| {
                if execs.len() >= TOKEN_GRAPH_CAP {
                    execs.remove(0);
                }
                execs.push((key, exec));
            },
            &mut self.stats,
            cuda,
            "token",
            direct,
        )
    }

    pub(super) fn run_segment<F>(
        &mut self,
        cuda: &Cuda,
        key: SegmentGraphKey,
        direct: F,
    ) -> Result<(), DeviceError>
    where
        F: FnMut(&Cuda) -> Result<(), DeviceError>,
    {
        let range = (key.start, key.end);
        let warmed = self.segment_warmed.contains(&range);
        Self::capture_or_launch_stateful(
            &mut self.segment_enabled,
            warmed,
            || {
                self.segment_warmed.insert(range);
            },
            key,
            &mut self.segment_execs,
            |execs, key| execs.get(key),
            |execs, key, exec| execs.insert(key, exec),
            &mut self.stats,
            cuda,
            "segment",
            direct,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn capture_or_launch_stateful<K, E, F>(
        enabled: &mut bool,
        warmed: bool,
        mark_warmed: impl FnOnce(),
        key: K,
        execs: &mut E,
        find_cached: impl for<'a> FnOnce(&'a E, &K) -> Option<&'a CudaGraphExec>,
        insert_cached: impl FnOnce(&mut E, K, CudaGraphExec),
        stats: &mut GraphStats,
        cuda: &Cuda,
        label: &'static str,
        mut direct: F,
    ) -> Result<(), DeviceError>
    where
        F: FnMut(&Cuda) -> Result<(), DeviceError>,
    {
        let fallback = |enabled: &mut bool, stats: &mut GraphStats, reason: String| {
            eprintln!("CUDA {label} graph replay disabled, using direct launches: {reason}");
            stats.fallback_reasons.push(reason);
            *enabled = false;
        };

        if !*enabled {
            direct(cuda)?;
            stats.direct_launches += 1;
            return Ok(());
        }

        if !warmed {
            direct(cuda)?;
            mark_warmed();
            stats.direct_launches += 1;
            return Ok(());
        }

        if let Some(exec) = find_cached(execs, &key) {
            match exec.launch(cuda) {
                Ok(()) => {
                    stats.graph_launches += 1;
                    return Ok(());
                }
                Err(error) => {
                    fallback(
                        enabled,
                        stats,
                        format!("{label} graph launch failed: {error}"),
                    );
                    direct(cuda)?;
                    stats.direct_launches += 1;
                    return Ok(());
                }
            }
        }

        match capture_graph_no_warmup(cuda, &mut direct) {
            Ok(exec) => match exec.launch(cuda) {
                Ok(()) => {
                    insert_cached(execs, key, exec);
                    stats.graph_launches += 1;
                    Ok(())
                }
                Err(error) => {
                    drop(exec);
                    fallback(
                        enabled,
                        stats,
                        format!("{label} graph launch failed: {error}"),
                    );
                    direct(cuda)?;
                    stats.direct_launches += 1;
                    Ok(())
                }
            },
            Err(reason) => {
                fallback(
                    enabled,
                    stats,
                    format!("{label} graph capture failed: {reason}"),
                );
                direct(cuda)?;
                stats.direct_launches += 1;
                Ok(())
            }
        }
    }

    fn run<F>(&mut self, cuda: &Cuda, key: FfnGraphKey, direct: F) -> Result<(), DeviceError>
    where
        F: FnMut(&Cuda) -> Result<(), DeviceError>,
    {
        Self::run_in(
            &mut self.enabled,
            &mut self.stats,
            &mut self.execs,
            cuda,
            key,
            direct,
        )
    }

    fn run_routed<F>(
        &mut self,
        cuda: &Cuda,
        key: RoutedFfnGraphKey,
        direct: F,
    ) -> Result<(), DeviceError>
    where
        F: FnMut(&Cuda) -> Result<(), DeviceError>,
    {
        Self::run_in(
            &mut self.enabled,
            &mut self.stats,
            &mut self.routed_execs,
            cuda,
            key,
            direct,
        )
    }

    fn run_in<K, F>(
        enabled: &mut bool,
        stats: &mut GraphStats,
        execs: &mut HashMap<K, CudaGraphExec>,
        cuda: &Cuda,
        key: K,
        mut direct: F,
    ) -> Result<(), DeviceError>
    where
        K: Eq + std::hash::Hash,
        F: FnMut(&Cuda) -> Result<(), DeviceError>,
    {
        let fallback = |enabled: &mut bool, stats: &mut GraphStats, reason: String| {
            eprintln!("CUDA FFN graph replay disabled, using direct launches: {reason}");
            stats.fallback_reasons.push(reason);
            *enabled = false;
        };

        if !*enabled {
            direct(cuda)?;
            stats.direct_launches += 1;
            return Ok(());
        }

        let launch_result = execs.get(&key).map(|exec| exec.launch(cuda));
        match launch_result {
            Some(Ok(())) => {
                stats.graph_launches += 1;
                return Ok(());
            }
            Some(Err(error)) => {
                fallback(enabled, stats, format!("FFN graph launch failed: {error}"));
                direct(cuda)?;
                stats.direct_launches += 1;
                return Ok(());
            }
            None => {}
        }

        // The first direct sequence warms up the kernels outside capture mode.
        stats.direct_launches += 1;
        match capture_graph(cuda, &mut direct) {
            Ok(exec) => match exec.launch(cuda) {
                Ok(()) => {
                    execs.insert(key, exec);
                    stats.graph_launches += 1;
                    Ok(())
                }
                Err(error) => {
                    drop(exec);
                    fallback(enabled, stats, format!("FFN graph launch failed: {error}"));
                    direct(cuda)?;
                    stats.direct_launches += 1;
                    Ok(())
                }
            },
            Err(reason) => {
                fallback(
                    enabled,
                    stats,
                    format!("FFN graph capture failed: {reason}"),
                );
                direct(cuda)?;
                stats.direct_launches += 1;
                Ok(())
            }
        }
    }
}

fn ffn_graph_key(
    layer: &DeviceLayer,
    scratch: &Scratch,
    hidden: usize,
    mode: Int8Decode,
    ready: Option<usize>,
) -> Option<FfnGraphKey> {
    let ffn = layer.ffn.dense()?;
    Some(FfnGraphKey {
        up: QuantGraphMatrix::new(&ffn.up)?,
        gate: QuantGraphMatrix::new(&ffn.gate)?,
        down: QuantGraphMatrix::new(&ffn.down)?,
        norm: scratch.norm.address(),
        x_quant: scratch.x_quant.address(),
        x_scale: scratch.x_scale.address(),
        act_quant: scratch.act_quant.address(),
        act_scale: scratch.act_scale.address(),
        ffn_up: scratch.ffn_up.address(),
        ffn_gate: scratch.ffn_gate.address(),
        ffn_act: scratch.ffn_act.address(),
        proj: scratch.proj.address(),
        width: ffn.width,
        hidden,
        mode,
        activation: layer.ffn_activation,
        gemma4_round: layer.gemma4_round,
        ready,
    })
}

/// How a resident matrix is laid out on device.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum ResidentLayout {
    /// The container's BF16 bytes, unchanged.
    DenseBf16,
    /// f32 bytes, unchanged.
    DenseF32,
    /// Dequantized int8 codes (`rows * blocks_per_row * 32`) and one f32 scale
    /// per 32-element block.
    CachedInt8 { blocks_per_row: usize },
    /// The raw `q4` payload: f16 scales and 16-byte packed blocks.
    RawQ4 { blocks_per_row: usize },
    /// The raw `k4` payload: f16 super scales, u8 sub scales and 16-byte packed
    /// blocks.
    RawK4 { blocks_per_row: usize },
    /// A raw level-table payload (`nq4`, `tq`): bf16 scales per group of
    /// columns and the packed indices.
    RawTable {
        blocks_per_row: usize,
        format: TableFormat,
    },
}

impl ResidentLayout {
    fn tag(self) -> u8 {
        match self {
            Self::DenseBf16 => 1,
            Self::DenseF32 => 2,
            Self::CachedInt8 { .. } => 3,
            Self::RawQ4 { .. } => 4,
            Self::RawK4 { .. } => 5,
            Self::RawTable { .. } => 6,
        }
    }

    fn blocks_per_row(self) -> Option<usize> {
        match self {
            Self::CachedInt8 { blocks_per_row }
            | Self::RawQ4 { blocks_per_row }
            | Self::RawK4 { blocks_per_row }
            | Self::RawTable { blocks_per_row, .. } => Some(blocks_per_row),
            _ => None,
        }
    }
}

/// The device buffers behind one resident matrix.
#[derive(Clone)]
struct ResidentBuffers {
    primary: Rc<DeviceBuffer>,
    /// f32 per-block scales (int8 cache), f16 block scales (q4), f16 super
    /// scales (k4) or bf16 group scales (nq4, tq).
    scales: Option<Rc<DeviceBuffer>>,
    /// k4 per-block u8 sub scales.
    sub_scales: Option<Rc<DeviceBuffer>>,
}

/// One matrix resident on device.
#[derive(Clone)]
struct Resident {
    name: String,
    layout: ResidentLayout,
    rows: usize,
    cols: usize,
    stride: usize,
    buffers: ResidentBuffers,
}

impl Resident {
    fn new(
        name: &str,
        layout: ResidentLayout,
        rows: usize,
        cols: usize,
        stride: usize,
        buffers: ResidentBuffers,
    ) -> Self {
        Self {
            name: name.to_string(),
            layout,
            rows,
            cols,
            stride,
            buffers,
        }
    }

    fn cached_int8(&self) -> Option<(&DeviceBuffer, &DeviceBuffer, usize)> {
        match self.layout {
            ResidentLayout::CachedInt8 { blocks_per_row } => {
                let scales = self.buffers.scales.as_deref()?;
                Some((&self.buffers.primary, scales, blocks_per_row))
            }
            _ => None,
        }
    }

    fn raw_k4(&self) -> Option<(&DeviceBuffer, &DeviceBuffer, &DeviceBuffer, usize)> {
        match self.layout {
            ResidentLayout::RawK4 { blocks_per_row } => {
                let super_scales = self.buffers.scales.as_deref()?;
                let sub_scales = self.buffers.sub_scales.as_deref()?;
                Some((
                    &self.buffers.primary,
                    super_scales,
                    sub_scales,
                    blocks_per_row,
                ))
            }
            _ => None,
        }
    }

    fn raw_table(&self) -> Option<(&DeviceBuffer, &DeviceBuffer, usize, TableFormat)> {
        match self.layout {
            ResidentLayout::RawTable {
                blocks_per_row,
                format,
            } => {
                let scales = self.buffers.scales.as_deref()?;
                Some((&self.buffers.primary, scales, blocks_per_row, format))
            }
            _ => None,
        }
    }

    pub(crate) fn bf16_matrix(&self) -> Option<(&DeviceBuffer, usize, usize)> {
        (self.layout == ResidentLayout::DenseBf16 && self.stride == self.cols).then_some((
            &self.buffers.primary,
            self.rows,
            self.cols,
        ))
    }

    /// `out = W * x`. `x` must hold at least `self.cols` elements, `out` at
    /// least `self.rows`, and `bf16` at least `self.cols` (only written for
    /// BF16 weights).
    fn matvec(
        &self,
        cuda: &Cuda,
        blas: &Blas,
        out: &mut DeviceBuffer,
        x: &DeviceBuffer,
        bf16: &mut DeviceBuffer,
    ) -> Result<(), DeviceError> {
        if x.len() < self.cols {
            return Err(shape(
                &self.name,
                format!(
                    "input has {} elements, weight has {} columns",
                    x.len(),
                    self.cols
                ),
            ));
        }
        if out.len() < self.rows {
            return Err(shape(
                &self.name,
                format!(
                    "output has {} elements, weight has {} rows",
                    out.len(),
                    self.rows
                ),
            ));
        }
        match self.layout {
            ResidentLayout::DenseBf16 => {
                convert_activation(cuda, bf16, x, self)?;
                blas.matvec_bf16(
                    out,
                    &self.buffers.primary,
                    bf16,
                    self.rows,
                    self.cols,
                    self.stride,
                )?;
            }
            ResidentLayout::DenseF32 => {
                blas.matvec_f32(
                    out,
                    &self.buffers.primary,
                    x,
                    self.rows,
                    self.cols,
                    self.stride,
                )?;
            }
            ResidentLayout::CachedInt8 { blocks_per_row } => {
                let scales = self
                    .buffers
                    .scales
                    .as_ref()
                    .ok_or_else(|| shape(&self.name, "cached int8 matrix has no scales"))?;
                quant_matvec_int8_blocks(
                    cuda,
                    &self.buffers.primary,
                    scales,
                    x,
                    out,
                    self.rows,
                    blocks_per_row,
                    self.cols,
                )?;
            }
            ResidentLayout::RawQ4 { blocks_per_row } => {
                let scales = self
                    .buffers
                    .scales
                    .as_ref()
                    .ok_or_else(|| shape(&self.name, "q4 matrix has no scales"))?;
                quant_matvec_q4(
                    cuda,
                    &self.buffers.primary,
                    scales,
                    x,
                    out,
                    self.rows,
                    blocks_per_row,
                    self.cols,
                )?;
            }
            ResidentLayout::RawK4 { blocks_per_row } => {
                let super_scales = self
                    .buffers
                    .scales
                    .as_ref()
                    .ok_or_else(|| shape(&self.name, "k4 matrix has no super scales"))?;
                let sub_scales = self
                    .buffers
                    .sub_scales
                    .as_ref()
                    .ok_or_else(|| shape(&self.name, "k4 matrix has no sub scales"))?;
                quant_matvec_k4(
                    cuda,
                    &self.buffers.primary,
                    super_scales,
                    sub_scales,
                    x,
                    out,
                    self.rows,
                    blocks_per_row,
                    self.cols,
                )?;
            }
            ResidentLayout::RawTable {
                blocks_per_row,
                format,
            } => {
                let scales = self
                    .buffers
                    .scales
                    .as_ref()
                    .ok_or_else(|| shape(&self.name, "table matrix has no scales"))?;
                quant_matvec_table(
                    cuda,
                    &self.buffers.primary,
                    scales,
                    format,
                    x,
                    out,
                    self.rows,
                    blocks_per_row,
                    self.cols,
                )?;
            }
        }
        Ok(())
    }
}

/// Per-layer feed-forward (and per-layer-input) gated activation.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum FfnActivation {
    Silu,
    Gelu,
}

fn parse_ffn_activation(raw: &str) -> Result<FfnActivation, DeviceError> {
    let lower = raw.to_ascii_lowercase();
    if lower.is_empty() || lower == "silu" {
        Ok(FfnActivation::Silu)
    } else if lower.contains("gelu") {
        Ok(FfnActivation::Gelu)
    } else {
        Err(unsupported(format!("FFN activation {raw:?}")))
    }
}

fn apply_activation_mul(
    cuda: &Cuda,
    activation: FfnActivation,
    out: &mut DeviceBuffer,
    gate: &DeviceBuffer,
    up: &DeviceBuffer,
    n: usize,
) -> Result<(), CudaError> {
    match activation {
        FfnActivation::Silu => silu_mul_n(cuda, out, gate, up, n),
        FfnActivation::Gelu => gelu_mul_n(cuda, out, gate, up, n),
    }
}

/// The attention half of one layer.
struct DeviceAttention {
    wq: Resident,
    /// Absent on shared-KV consumer layers.
    wk: Option<Resident>,
    /// Absent on shared-KV consumer layers and on `value_from_key` layers that
    /// omit a separate value projection.
    wv: Option<Resident>,
    wo: Resident,
    /// Standalone output gate (`gate_proj`), applied before `wo`.
    gate: Option<Resident>,
    gate_per_head: bool,
    /// Query projection packs `[q_0 | gate_0 | q_1 | gate_1 ...]`.
    fused_q_gate: bool,
    /// Per-head Q/K norm weights (`head_dim` elements, shared across heads via
    /// `rmsnorm_rows` / `rmsnorm_rows_pair`).
    q_norm: Option<DeviceBuffer>,
    k_norm: Option<DeviceBuffer>,
    /// All-ones `head_dim` weight vector for weightless per-head V RMSNorm on
    /// non-consumer layers with `apply_v_norm`.
    v_ones: Option<Rc<DeviceBuffer>>,
    q_bias: Option<DeviceBuffer>,
    k_bias: Option<DeviceBuffer>,
    v_bias: Option<DeviceBuffer>,
    rope_inv_freq: Rc<DeviceBuffer>,
    rope_half: usize,
    rope_scale: f32,
    apply_rope: bool,
    head_count: usize,
    head_dim: usize,
    q_dim: usize,
    kv_heads: usize,
    kv_stride: usize,
    window: usize,
    scale: f32,
    value_from_key: bool,
    /// The layer whose KV cache this layer reads.
    kv_source: usize,
    /// False on a shared-KV consumer layer, which reads `kv_source`'s cache and
    /// writes nothing.
    owns_kv: bool,
    /// Why the batched prefill gate refuses this layer's RoPE setup, if it
    /// does (the reference's `batchedLayerEligible` NoRoPE and table checks).
    prefill_blocker: Option<String>,
    /// Query-selected attention indexer weights and config, when present.
    qsa_indexer: Option<Box<DeviceQsaIndexer>>,
}

/// Static device weights and metadata for one attention layer's QSA indexer.
struct DeviceQsaIndexer {
    qk_proj: Resident,
    q_norm: DeviceBuffer,
    k_norm: DeviceBuffer,
    heads: usize,
    head_dim: usize,
    budget: usize,
    compress_ratio: usize,
    apply_rope: bool,
}

/// The LFM2/LFM3 short-conv block of one recurrent layer.
///
/// The short-conv fast path is quantized-only: a dense BF16/F32 in- or
/// out-projection runs the depthwise stage with separate multiply and add
/// (matching the host fallback). The ordinary CUDA kernel contracts those into
/// FMA, a different rounding, so `exact` selects the non-contracting kernel for
/// the dense case. Both stay on device.
struct DeviceShortConv {
    /// Row-major `[embd, klen]` f32, uploaded once.
    kernel: DeviceBuffer,
    /// `embd * (klen - 1)` f32, oldest-first; updated in place per token.
    state: DeviceBuffer,
    in_proj: Resident,
    out_proj: Resident,
    embd: usize,
    klen: usize,
    exact: bool,
}

/// Model-level Gemma 4 per-layer inputs.
///
/// `embeddings` remains on the host and is decoded row by row per token so the
/// large `[vocab, layers * hidden_size]` table does not consume device VRAM.
struct DevicePerLayerInputs {
    embeddings: Weight,
    projection: Resident,
    projection_norm: DeviceBuffer,
    hidden_size: usize,
    layer_count: usize,
    embedding_scale: f32,
    projection_scale: f32,
    input_scale: f32,
}

impl DevicePerLayerInputs {
    fn total_size(&self) -> usize {
        self.layer_count * self.hidden_size
    }
}

/// One layer's Gemma 4 per-layer input (PLE) gated residual weights.
struct DevicePleLayer {
    input_gate: Resident,
    projection: Resident,
    post_norm: DeviceBuffer,
}

/// One layer's Gated DeltaNet linear-attention block (Qwen3.5).
struct DeviceDeltaNet {
    qkv_proj: Resident,
    a_proj: Resident,
    b_proj: Resident,
    z_proj: Resident,
    out_proj: Resident,
    conv_kernel: DeviceBuffer,
    conv_state: DeviceBuffer,
    norm: DeviceBuffer,
    a_log: DeviceBuffer,
    dt_bias: DeviceBuffer,
    recurrent_state: DeviceBuffer,
    num_key_heads: usize,
    num_value_heads: usize,
    head_key_dim: usize,
    head_value_dim: usize,
    value_dim: usize,
    conv_dim: usize,
    conv_klen: usize,
    output_gate: GateActivation,
}

/// Per-layer resident parameters.
struct DeviceLayer {
    residual: DeviceResidual,
    post_attn_norm: Option<DeviceBuffer>,
    post_ffn_norm: Option<DeviceBuffer>,
    attention: Option<DeviceAttention>,
    short_conv: Option<DeviceShortConv>,
    delta_net: Option<DeviceDeltaNet>,
    ngram_embed: Option<Box<DeviceNgramEmbedding>>,
    ffn: DeviceFfn,
    ffn_activation: FfnActivation,
    gemma4_round: bool,
    layer_scale: f32,
    ple: Option<DevicePleLayer>,
    block: Option<Box<looped::DeviceBlockLayer>>,
}

impl DeviceLayer {
    pub(super) fn single_norms(&self) -> Result<(&DeviceBuffer, &DeviceBuffer), DeviceError> {
        match &self.residual {
            DeviceResidual::Single {
                attn_norm,
                ffn_norm,
            } => Ok((attn_norm, ffn_norm)),
            DeviceResidual::Streams { .. } => {
                Err(shape("residual", "expected single-stream layer norms"))
            }
        }
    }
}

/// A layer's feed-forward block.
enum DeviceFfn {
    /// A gated FFN resident on the device.
    Dense(Box<DenseFfn>),
    /// Routed experts left in host memory and run on the CPU. See
    /// [`HostRoutedFfn`].
    HostRouted(Box<HostRoutedFfn>),
    /// Routed experts resident on the device (`NVFP4`/`MXFP8` or level-table
    /// `nq4`/`tq`).
    DeviceRouted(Box<DeviceRoutedFfn>),
}

/// A dense gated FFN resident on the device.
struct DenseFfn {
    up: Resident,
    gate: Resident,
    down: Resident,
    width: usize,
}

impl DeviceFfn {
    fn dense(&self) -> Option<&DenseFfn> {
        match self {
            Self::Dense(ffn) => Some(ffn),
            Self::HostRouted(_) | Self::DeviceRouted(_) => None,
        }
    }
}

/// Uploads a router weight matrix (decoded to f32 for cuBLAS GEMV) and optional
/// selection bias vector to the device.
pub(super) fn router_is_bf16(moe: &MoELayer, experts: usize, hidden: usize) -> bool {
    matches!(
        &moe.router,
        Weight::Dense { mat, .. }
            if mat.dtype == ModelDType::BF16
                && mat.rows >= experts
                && mat.cols == hidden
                && mat.raw().len() >= experts * hidden * 2
    )
}

pub(super) fn router_planned_bytes(moe: &MoELayer, experts: usize, hidden: usize) -> usize {
    experts
        * hidden
        * if router_is_bf16(moe, experts, hidden) {
            2
        } else {
            4
        }
}

pub(super) fn upload_router_and_bias(
    cuda: &Cuda,
    moe: &MoELayer,
    experts: usize,
    hidden: usize,
) -> Result<(DeviceBuffer, Option<DeviceBuffer>, usize), DeviceError> {
    let router = if router_is_bf16(moe, experts, hidden) {
        let Weight::Dense { mat, .. } = &moe.router else {
            return Err(unsupported("expected dense bf16 router"));
        };
        let buf = cuda.alloc_bf16(experts * hidden)?;
        buf.upload_bytes(cuda, &mat.raw()[..experts * hidden * 2])?;
        buf
    } else {
        let mut router_f32 = vec![0.0f32; experts * hidden];
        let mut row = Vec::with_capacity(hidden);
        for expert in 0..experts {
            host_embedding_row(&moe.router, expert as u32, &mut row)?;
            router_f32[expert * hidden..(expert + 1) * hidden].copy_from_slice(&row);
        }
        cuda.alloc_from(&router_f32)?
    };
    let (bias, bias_len) = if moe.expert_bias.is_empty() {
        (None, 0)
    } else {
        let len = moe.expert_bias.len();
        (Some(upload_values(cuda, &moe.expert_bias)?), len)
    };
    Ok((router, bias, bias_len))
}

pub(super) fn routed_activation(activation: MoEActivation) -> RoutedActivation {
    match activation {
        MoEActivation::Silu => RoutedActivation::Silu,
        MoEActivation::SoftcappedSwiglu { gate_cap, up_cap } => {
            RoutedActivation::SoftcappedSwiglu { gate_cap, up_cap }
        }
    }
}

/// Always-on shared expert inside an on-device MoE block.
struct DeviceSharedFfn {
    up: Resident,
    gate: Resident,
    down: Resident,
    hidden: usize,
    width: usize,
    output_gate: Option<DeviceBuffer>,
    up_out: DeviceBuffer,
    gate_out: DeviceBuffer,
    act_out: DeviceBuffer,
    bf16_act: DeviceBuffer,
    x_quant: DeviceBuffer,
    x_scale: DeviceBuffer,
}

impl DeviceSharedFfn {
    fn from_shared(
        cuda: &Cuda,
        shared: &MoEShared,
        hidden: usize,
        cache: &mut WeightCache,
    ) -> Result<Self, DeviceError> {
        let width = shared.intermediate;
        let up = upload_weight(cuda, &shared.up, cache)?;
        let gate = upload_weight(cuda, &shared.gate, cache)?;
        let down = upload_weight(cuda, &shared.down, cache)?;
        let output_gate = match &shared.output_gate {
            Some(weight) => {
                let mut row = Vec::with_capacity(hidden);
                host_embedding_row(weight, 0, &mut row)?;
                Some(cuda.alloc_from(&row)?)
            }
            None => None,
        };
        let max_w = hidden.max(width);
        let max_blocks = max_w.div_ceil(32).max(1);
        Ok(Self {
            up,
            gate,
            down,
            hidden,
            width,
            output_gate,
            up_out: cuda.alloc_f32(width)?,
            gate_out: cuda.alloc_f32(width)?,
            act_out: cuda.alloc_f32(width)?,
            bf16_act: cuda.alloc_bf16(max_w)?,
            x_quant: cuda.alloc_i8(max_blocks * 32)?,
            x_scale: cuda.alloc_f32(max_blocks)?,
        })
    }

    fn planned_aux_bytes(shared: &MoEShared, hidden: usize) -> (usize, usize) {
        let width = shared.intermediate;
        let max_w = hidden.max(width);
        let max_blocks = max_w.div_ceil(32).max(1);
        let gate_bytes = if shared.output_gate.is_some() {
            hidden * 4
        } else {
            0
        };
        let gate_tensors = usize::from(shared.output_gate.is_some());
        let bytes =
            gate_bytes + (3 * width * 4) + (max_w * 2) + (max_blocks * 32) + (max_blocks * 4);
        (bytes, 6 + gate_tensors)
    }

    fn aux_byte_len(&self) -> usize {
        self.output_gate.as_ref().map_or(0, DeviceBuffer::byte_len)
            + self.up_out.byte_len()
            + self.gate_out.byte_len()
            + self.act_out.byte_len()
            + self.bf16_act.byte_len()
            + self.x_quant.byte_len()
            + self.x_scale.byte_len()
    }

    fn is_cublas_free(&self, mode: Int8Decode, has_pre_quant: bool) -> bool {
        mode == Int8Decode::Fast
            && has_pre_quant
            && quantised_width(&self.up) == Some(self.hidden)
            && quantised_width(&self.gate) == Some(self.hidden)
            && quantised_width(&self.down) == Some(self.width)
    }

    fn run(
        &mut self,
        cuda: &Cuda,
        blas: &Blas,
        mode: Int8Decode,
        input: &DeviceBuffer,
        out: &mut DeviceBuffer,
        pre_quant: Option<(&DeviceBuffer, &DeviceBuffer)>,
    ) -> Result<(), DeviceError> {
        let up_gate_fused = {
            let mut pairs = [
                (&self.up, &mut self.up_out),
                (&self.gate, &mut self.gate_out),
            ];
            if let Some((xq, xs)) = pre_quant {
                try_dp4a_group_with(cuda, mode, &mut pairs, xq, xs)?
            } else {
                try_dp4a_group(
                    cuda,
                    mode,
                    &mut pairs,
                    input,
                    &mut self.x_quant,
                    &mut self.x_scale,
                    None,
                )?
            }
        };
        if !up_gate_fused {
            matvec_selected(
                cuda,
                blas,
                mode,
                &self.up,
                &mut self.up_out,
                input,
                &mut self.bf16_act,
                &mut self.x_quant,
                &mut self.x_scale,
            )?;
            matvec_selected(
                cuda,
                blas,
                mode,
                &self.gate,
                &mut self.gate_out,
                input,
                &mut self.bf16_act,
                &mut self.x_quant,
                &mut self.x_scale,
            )?;
        }
        let fused_down_quant = (mode == Int8Decode::Fast
            && quantised_width(&self.down) == Some(self.width))
        .then_some(self.width);
        if fused_down_quant.is_some() {
            act_mul_quantize(
                cuda,
                GatedActivation::Silu,
                &mut self.act_out,
                &self.gate_out,
                &self.up_out,
                QuantTarget {
                    xq: &mut self.x_quant,
                    xs: &mut self.x_scale,
                    cols: self.width,
                },
                self.width,
            )?;
        } else {
            silu_mul_n(
                cuda,
                &mut self.act_out,
                &self.gate_out,
                &self.up_out,
                self.width,
            )?;
        }
        matvec_selected_ready(
            cuda,
            blas,
            mode,
            &self.down,
            out,
            &self.act_out,
            &mut self.bf16_act,
            &mut self.x_quant,
            &mut self.x_scale,
            fused_down_quant,
        )?;
        if let Some(gate_w) = &self.output_gate {
            dot_sigmoid_scale_f32(cuda, out, gate_w, input, self.hidden)?;
        }
        Ok(())
    }

    fn run_batch(
        &mut self,
        gemm: &prefill::Gemm,
        scratch: &mut Option<SharedBatchScratch>,
        input: &DeviceBuffer,
        out: &mut DeviceBuffer,
        n: usize,
    ) -> Result<(), DeviceError> {
        let buf = SharedBatchScratch::ensure(
            scratch,
            gemm.cuda,
            n,
            self.width,
            self.hidden,
            self.output_gate.is_some(),
        )?;
        gemm.project(
            Op::GateUp,
            &mut buf.gemm,
            &self.up,
            input,
            &mut buf.up_out,
            n,
        )?;
        gemm.project_again(
            Op::GateUp,
            &mut buf.gemm,
            &self.gate,
            input,
            &mut buf.gate_out,
            n,
        )?;
        silu_mul_n(
            gemm.cuda,
            &mut buf.act_out,
            &buf.gate_out,
            &buf.up_out,
            n * self.width,
        )?;
        gemm.project(Op::Down, &mut buf.gemm, &self.down, &buf.act_out, out, n)?;
        if let (Some(gate_w), Some(logits)) = (&self.output_gate, &mut buf.gate_logits) {
            gemm.blas.gemm_f32(
                logits,
                gate_w,
                input,
                GemmShape {
                    rows: 1,
                    n,
                    cols: self.hidden,
                    stride: self.hidden,
                },
            )?;
            scale_by_sigmoid_rows(gemm.cuda, out, logits, n, self.hidden)?;
        }
        Ok(())
    }
}

/// Prefill-scoped temporary scratch for batched [`DeviceSharedFfn`] execution.
struct SharedBatchScratch {
    up_out: DeviceBuffer,
    gate_out: DeviceBuffer,
    act_out: DeviceBuffer,
    gate_logits: Option<DeviceBuffer>,
    gemm: prefill::GemmScratch,
}

impl SharedBatchScratch {
    fn ensure<'a>(
        slot: &'a mut Option<Self>,
        cuda: &Cuda,
        n: usize,
        width: usize,
        hidden: usize,
        need_gate_logits: bool,
    ) -> Result<&'a mut Self, CudaError> {
        let widest = hidden.max(width);
        let blocks = widest.div_ceil(32).max(1);
        let fits = slot.as_ref().is_some_and(|s| {
            s.up_out.len() >= n * width
                && s.gate_out.len() >= n * width
                && s.act_out.len() >= n * width
                && s.gemm.bf16.iter().any(|b| b.len() >= n * widest)
                && s.gemm.xq.len() >= n * blocks * 32
                && s.gemm.xsc.len() >= n * blocks
                && (!need_gate_logits || s.gate_logits.as_ref().is_some_and(|b| b.len() >= n))
        });
        if !fits {
            *slot = None;
            let gemm = prefill::GemmScratch {
                bf16: vec![cuda.alloc_bf16(n * widest)?],
                xq: cuda.alloc_i8(n * blocks * 32)?,
                xsc: cuda.alloc_f32(n * blocks)?,
                xq2: cuda.alloc_i8(n * blocks * 32)?,
                xsc2: cuda.alloc_f32(n * blocks)?,
                reuse: Default::default(),
            };
            let gate_logits = if need_gate_logits {
                Some(cuda.alloc_f32(n)?)
            } else {
                None
            };
            *slot = Some(Self {
                up_out: cuda.alloc_f32(n * width)?,
                gate_out: cuda.alloc_f32(n * width)?,
                act_out: cuda.alloc_f32(n * width)?,
                gate_logits,
                gemm,
            });
        }
        Ok(slot.as_mut().expect("shared batch scratch allocated"))
    }
}

/// Prefill-scoped temporary scratch reused across MoE layers in one prefill.
///
/// Initialises empty (zero device bytes) and drops when the prefill batch ends,
/// keeping load-time residency budgets unchanged.
#[derive(Default)]
pub(super) struct MoeBatchScratch {
    table: TableRoutedBatchScratch,
    native: NativeRoutedBatchScratch,
    shared: Option<SharedBatchScratch>,
    host_routed_out: Option<DeviceBuffer>,
    host_batch_xs: Option<PinnedBuffer>,
    host_batch_ys: Option<PinnedBuffer>,
    host_h2d_event: Option<StreamEvent>,
    host_h2d_pending: bool,
}

impl MoeBatchScratch {
    /// Pre-allocates worst-case MoE batch scratch across `model.layers` for `n`
    /// rows so VRAM budgeting happens during batch-size probing instead of
    /// failing lazily inside `prefill_batched` / `prefill_looped`.
    pub(super) fn preallocate(
        cuda: &Cuda,
        model: &DeviceModel,
        n: usize,
    ) -> Result<Self, CudaError> {
        let mut shared_shape: Option<(usize, usize, bool)> = None;
        let mut host_routed_hidden: Option<usize> = None;
        let mut table_shape: Option<(usize, usize, usize, usize)> = None;
        let mut native_shape: Option<(usize, usize, usize, usize)> = None;

        let record_shared = |acc: &mut Option<(usize, usize, bool)>, s: &DeviceSharedFfn| {
            let need_gate = s.output_gate.is_some();
            *acc = Some(match *acc {
                Some((w, h, g)) => (w.max(s.width), h.max(s.hidden), g || need_gate),
                None => (s.width, s.hidden, need_gate),
            });
        };
        let record_moe = |acc: &mut Option<(usize, usize, usize, usize)>,
                          shape: (usize, usize, usize, usize)| {
            *acc = Some(match *acc {
                Some((e, k, w, h)) => (
                    e.max(shape.0),
                    k.max(shape.1),
                    w.max(shape.2),
                    h.max(shape.3),
                ),
                None => shape,
            });
        };

        for layer in &model.layers {
            match &layer.ffn {
                DeviceFfn::Dense(_) => {}
                DeviceFfn::HostRouted(host) => {
                    if let Some(shared) = &host.gpu_shared {
                        record_shared(&mut shared_shape, shared);
                        host_routed_hidden =
                            Some(host_routed_hidden.map_or(host.hidden, |h| h.max(host.hidden)));
                    }
                }
                DeviceFfn::DeviceRouted(routed) => match routed.as_ref() {
                    DeviceRoutedFfn::Table(table) => {
                        if let Some(shared) = &table.shared {
                            record_shared(&mut shared_shape, shared);
                        }
                        record_moe(
                            &mut table_shape,
                            (
                                table.experts.experts(),
                                table.top_k,
                                table.experts.intermediate(),
                                table.experts.hidden(),
                            ),
                        );
                    }
                    DeviceRoutedFfn::Native(native) => {
                        record_moe(&mut native_shape, native.batch_shape());
                    }
                },
            }
        }

        let mut scratch = Self::default();
        if let Some((width, hidden, need_gate)) = shared_shape {
            SharedBatchScratch::ensure(&mut scratch.shared, cuda, n, width, hidden, need_gate)?;
        }
        if let Some(hidden) = host_routed_hidden {
            scratch.host_routed_out = Some(cuda.alloc_f32(n * hidden)?);
            scratch.host_h2d_event = Some(StreamEvent::new(cuda)?);
        }
        if let Some((experts, top_k, width, hidden)) = table_shape {
            scratch
                .table
                .preallocate(cuda, n, experts, top_k, width, hidden)?;
        }
        if let Some((experts, top_k, width, hidden)) = native_shape {
            scratch
                .native
                .preallocate(cuda, n, experts, top_k, width, hidden)?;
        }
        Ok(scratch)
    }
}

impl Drop for MoeBatchScratch {
    fn drop(&mut self) {
        if self.host_h2d_pending {
            if let Some(event) = &self.host_h2d_event {
                let _ = event.synchronize();
            }
            self.host_h2d_pending = false;
        }
    }
}

/// On-device level-table (`nq4` / `tq`) routed mixture-of-experts FFN.
struct TableRoutedFfn {
    router: DeviceBuffer,
    bias: Option<DeviceBuffer>,
    bias_len: usize,
    experts: TableExpertLayout,
    shared: Option<DeviceSharedFfn>,
    top_k: usize,
    route_scale: f32,
    norm_eps: f32,
    router_score: mantle_engine::RouterScore,
    activation: RoutedActivation,
    scratch: TableRoutedScratch,
}

fn raw_table_mat(weight: &Weight) -> Result<&Mat, DeviceError> {
    match weight {
        Weight::QuantRaw { mat, .. } | Weight::Packed4 { mat, .. } => Ok(mat),
        _ => Err(unsupported(format!(
            "{}: on-device table MoE requires raw nq4/tq weights",
            weight.name()
        ))),
    }
}

impl TableRoutedFfn {
    fn from_moe(
        cuda: &Cuda,
        moe: &MoELayer,
        hidden: usize,
        cache: &mut WeightCache,
    ) -> Result<Self, DeviceError> {
        let experts = moe.experts.len();
        let (router, bias, bias_len) = upload_router_and_bias(cuda, moe, experts, hidden)?;
        let (experts_layout, intermediate) = match &moe.experts {
            MoEExperts::Separate(list) => {
                let mut gates = Vec::with_capacity(list.len());
                let mut ups = Vec::with_capacity(list.len());
                let mut downs = Vec::with_capacity(list.len());
                for expert in list {
                    gates.push(raw_table_mat(&expert.gate)?);
                    ups.push(raw_table_mat(&expert.up)?);
                    downs.push(raw_table_mat(&expert.down)?);
                }
                let width = ups[0].rows;
                (
                    TableExpertLayout::Separate {
                        gate: TableExpertMatrix::from_separate(cuda, &gates)?,
                        up: TableExpertMatrix::from_separate(cuda, &ups)?,
                        down: TableExpertMatrix::from_separate(cuda, &downs)?,
                    },
                    width,
                )
            }
            MoEExperts::Stacked(stacked) => {
                let (StackedMat::Quant(gu), StackedMat::Quant(dn)) =
                    (&stacked.gate_up, &stacked.down)
                else {
                    return Err(unsupported(
                        "on-device table MoE requires stacked quant experts",
                    ));
                };
                let layout = match stacked.rows {
                    StackedRows::Interleaved => TableGateUpLayout::Interleaved,
                    StackedRows::Halves => TableGateUpLayout::Halves,
                };
                (
                    TableExpertLayout::Stacked {
                        gate_up: TableExpertMatrix::from_stacked(
                            cuda,
                            gu,
                            stacked.experts,
                            2 * stacked.intermediate,
                        )?,
                        down: TableExpertMatrix::from_stacked(cuda, dn, stacked.experts, hidden)?,
                        layout,
                    },
                    stacked.intermediate,
                )
            }
        };
        let shared = moe
            .shared
            .as_ref()
            .map(|s| DeviceSharedFfn::from_shared(cuda, s, hidden, cache))
            .transpose()?;
        let scratch = TableRoutedScratch::new(cuda, experts, moe.top_k, intermediate, hidden)?;
        Ok(Self {
            router,
            bias,
            bias_len,
            experts: experts_layout,
            shared,
            top_k: moe.top_k,
            route_scale: moe.route_scale,
            norm_eps: moe.norm_eps,
            router_score: moe.router_score,
            activation: routed_activation(moe.activation),
            scratch,
        })
    }

    fn aux_byte_len(&self) -> usize {
        self.router.byte_len()
            + self.bias.as_ref().map_or(0, DeviceBuffer::byte_len)
            + self.experts.byte_len()
            + self
                .shared
                .as_ref()
                .map_or(0, DeviceSharedFfn::aux_byte_len)
            + self.scratch.byte_len()
    }

    fn run(
        &mut self,
        cuda: &Cuda,
        blas: &Blas,
        mode: Int8Decode,
        input: &DeviceBuffer,
        out: &mut DeviceBuffer,
        pre_quant: Option<(&DeviceBuffer, &DeviceBuffer)>,
    ) -> Result<(), DeviceError> {
        let can_fork_shared = cuda.profile_handle().is_none()
            && self
                .shared
                .as_ref()
                .is_some_and(|s| s.is_cublas_free(mode, true));
        let (accumulate, pending_join, routed_pre_quant) = if let Some((xq, xs)) = pre_quant {
            let (acc, join) = if let Some(shared) = &mut self.shared {
                if can_fork_shared {
                    let (aux, guard) = cuda.fork_aux()?;
                    shared.run(&aux, blas, mode, input, out, Some((xq, xs)))?;
                    (true, Some(guard))
                } else {
                    shared.run(cuda, blas, mode, input, out, Some((xq, xs)))?;
                    (true, None)
                }
            } else {
                (false, None)
            };
            (acc, join, TablePreQuant::External { xq, xs })
        } else if mode == Int8Decode::Fast {
            let hidden = self.experts.hidden();
            self.scratch.quantize_x(cuda, input, hidden)?;
            let (acc, join) = if let Some(shared) = &mut self.shared {
                let (xq, xs) = self.scratch.x_quant_buffers();
                if can_fork_shared {
                    let (aux, guard) = cuda.fork_aux()?;
                    shared.run(&aux, blas, mode, input, out, Some((xq, xs)))?;
                    (true, Some(guard))
                } else {
                    shared.run(cuda, blas, mode, input, out, Some((xq, xs)))?;
                    (true, None)
                }
            } else {
                (false, None)
            };
            (acc, join, TablePreQuant::ScratchReady)
        } else {
            let acc = if let Some(shared) = &mut self.shared {
                shared.run(cuda, blas, mode, input, out, None)?;
                true
            } else {
                false
            };
            (acc, None, TablePreQuant::QuantizeScratch)
        };
        crate::moe::routed_table_ffn_inner(
            cuda,
            blas,
            input,
            &self.router,
            self.bias.as_ref(),
            self.bias_len,
            &self.experts,
            self.top_k,
            self.route_scale,
            self.norm_eps,
            self.router_score,
            self.activation,
            &mut self.scratch,
            out,
            accumulate,
            routed_pre_quant,
            pending_join,
        )?;
        Ok(())
    }

    fn run_batch(
        &mut self,
        gemm: &prefill::Gemm,
        moe_scratch: &mut MoeBatchScratch,
        input: &DeviceBuffer,
        out: &mut DeviceBuffer,
        n: usize,
    ) -> Result<(), DeviceError> {
        let accumulate = if let Some(shared) = &mut self.shared {
            shared.run_batch(gemm, &mut moe_scratch.shared, input, out, n)?;
            true
        } else {
            false
        };
        routed_table_ffn_batch(
            gemm.cuda,
            gemm.blas,
            input,
            &self.router,
            self.bias.as_ref(),
            self.bias_len,
            &self.experts,
            self.top_k,
            self.route_scale,
            self.norm_eps,
            self.router_score,
            self.activation,
            &mut moe_scratch.table,
            out,
            n,
            accumulate,
        )?;
        Ok(())
    }
}

/// On-device routed MoE FFN (native `NVFP4`/`MXFP8` or level-table `nq4`/`tq`).
enum DeviceRoutedFfn {
    Native(Box<looped::NativeRoutedFfn>),
    Table(Box<TableRoutedFfn>),
}

impl DeviceRoutedFfn {
    fn from_moe(
        cuda: &Cuda,
        moe: &MoELayer,
        hidden: usize,
        cache: &mut WeightCache,
    ) -> Result<Self, DeviceError> {
        if looped::supports_native_device_moe(moe) {
            Ok(Self::Native(Box::new(looped::NativeRoutedFfn::from_moe(
                cuda, moe, hidden,
            )?)))
        } else {
            Ok(Self::Table(Box::new(TableRoutedFfn::from_moe(
                cuda, moe, hidden, cache,
            )?)))
        }
    }

    fn aux_byte_len(&self) -> usize {
        match self {
            Self::Native(native) => native.byte_len(),
            Self::Table(table) => table.aux_byte_len(),
        }
    }

    fn graph_key(
        &self,
        layer_index: usize,
        input: &DeviceBuffer,
        out: &DeviceBuffer,
        pre_quant: Option<(&DeviceBuffer, &DeviceBuffer)>,
        mode: Int8Decode,
    ) -> RoutedFfnGraphKey {
        let router = match self {
            Self::Native(native) => native.router_address(),
            Self::Table(table) => table.router.address(),
        };
        let (pre_quant_xq, pre_quant_xs) =
            pre_quant.map_or((0, 0), |(xq, xs)| (xq.address(), xs.address()));
        RoutedFfnGraphKey {
            layer_index,
            router,
            input: input.address(),
            out: out.address(),
            pre_quant_xq,
            pre_quant_xs,
            mode,
        }
    }

    pub(super) fn run(
        &mut self,
        cuda: &Cuda,
        blas: &Blas,
        mode: Int8Decode,
        input: &DeviceBuffer,
        out: &mut DeviceBuffer,
        pre_quant: Option<(&DeviceBuffer, &DeviceBuffer)>,
    ) -> Result<(), DeviceError> {
        match self {
            Self::Native(native) => native.run(cuda, blas, input, out),
            Self::Table(table) => table.run(cuda, blas, mode, input, out, pre_quant),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_graphed(
        &mut self,
        cuda: &Cuda,
        blas: &Blas,
        mode: Int8Decode,
        layer_index: usize,
        input: &DeviceBuffer,
        out: &mut DeviceBuffer,
        pre_quant: Option<(&DeviceBuffer, &DeviceBuffer)>,
        graphs: Option<&mut GraphCache>,
    ) -> Result<(), DeviceError> {
        if let Some(graphs) = graphs {
            let key = self.graph_key(layer_index, input, out, pre_quant, mode);
            return graphs.run_routed(cuda, key, |cuda| {
                self.run(cuda, blas, mode, input, out, pre_quant)
            });
        }
        self.run(cuda, blas, mode, input, out, pre_quant)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_batch(
        &mut self,
        gemm: &prefill::Gemm,
        mode: Int8Decode,
        moe_scratch: &mut MoeBatchScratch,
        input: &DeviceBuffer,
        out: &mut DeviceBuffer,
        row_in: &mut DeviceBuffer,
        row_out: &mut DeviceBuffer,
        hidden: usize,
        n: usize,
    ) -> Result<(), DeviceError> {
        if n == 0 {
            return Ok(());
        }
        if n == 1 {
            row_in.copy_device_range(gemm.cuda, row_in, 0, input, 0, hidden)?;
            self.run(gemm.cuda, gemm.blas, mode, row_in, row_out, None)?;
            out.copy_device_range(gemm.cuda, out, 0, row_out, 0, hidden)?;
            return Ok(());
        }
        match self {
            Self::Native(native) => {
                native.run_batch(gemm.cuda, gemm.blas, &mut moe_scratch.native, input, out, n)
            }
            Self::Table(table) => table.run_batch(gemm, moe_scratch, input, out, n),
        }
    }
}

const MAX_ROUTED_TOP_K: usize = 16;

fn supports_device_host_router(moe: &MoELayer, hidden: usize) -> bool {
    let experts = moe.experts.len();
    hidden > 0
        && experts > 0
        && moe.top_k > 0
        && moe.top_k <= MAX_ROUTED_TOP_K
        && moe.top_k <= experts
        && moe.router.rows() == experts
        && moe.router.cols() == hidden
        && require_device_embedding(&moe.router).is_ok()
        && (moe.expert_bias.is_empty() || moe.expert_bias.len() == experts)
}

/// Device-resident router for a [`HostRoutedFfn`] layer: evaluates the router
/// matvec and top-k selection on the GPU stream and stages the `top_k` weights
/// and expert indices down alongside the normed hidden state.
struct DeviceHostRouter {
    router: DeviceBuffer,
    bias: Option<DeviceBuffer>,
    bias_len: usize,
    logits: DeviceBuffer,
    indices: DeviceBuffer,
    weights: DeviceBuffer,
    experts: usize,
    top_k: usize,
    route_scale: f32,
    norm_eps: f32,
    router_score: mantle_engine::RouterScore,
}

impl DeviceHostRouter {
    fn from_moe(cuda: &Cuda, moe: &MoELayer, hidden: usize) -> Result<Self, DeviceError> {
        let experts = moe.experts.len();
        let top_k = moe.top_k;
        let (router, bias, bias_len) = upload_router_and_bias(cuda, moe, experts, hidden)?;
        Ok(Self {
            router,
            bias,
            bias_len,
            logits: cuda.alloc_f32(experts)?,
            indices: cuda.alloc_i32(top_k)?,
            weights: cuda.alloc_f32(top_k)?,
            experts,
            top_k,
            route_scale: moe.route_scale,
            norm_eps: moe.norm_eps,
            router_score: moe.router_score,
        })
    }

    fn planned_aux_bytes(moe: &MoELayer, hidden: usize) -> (usize, usize) {
        let experts = moe.experts.len();
        let router_bytes = router_planned_bytes(moe, experts, hidden);
        let bias_bytes = if moe.expert_bias.is_empty() {
            0
        } else {
            moe.expert_bias.len() * 4
        };
        let scratch_bytes = (experts + 2 * moe.top_k) * 4;
        let tensors = 1 + usize::from(!moe.expert_bias.is_empty());
        (router_bytes + bias_bytes + scratch_bytes, tensors)
    }

    fn planned_footprint(moe: &MoELayer, hidden: usize) -> usize {
        let experts = moe.experts.len();
        let router_bytes = granule_round(router_planned_bytes(moe, experts, hidden));
        let bias_bytes = if moe.expert_bias.is_empty() {
            0
        } else {
            moe.expert_bias.len() * 4
        };
        let scratch_bytes = (experts + 2 * moe.top_k) * 4;
        router_bytes
            .saturating_add(bias_bytes)
            .saturating_add(scratch_bytes)
    }

    fn aux_byte_len(&self) -> usize {
        self.router.byte_len()
            + self.bias.as_ref().map_or(0, DeviceBuffer::byte_len)
            + self.logits.byte_len()
            + self.indices.byte_len()
            + self.weights.byte_len()
    }

    fn can_run(&self, blas: Option<&Blas>) -> bool {
        self.router.dtype() == DType::BF16 || blas.is_some()
    }

    fn run_and_stage(
        &mut self,
        cuda: &Cuda,
        blas: Option<&Blas>,
        x: &DeviceBuffer,
        pinned_in: &mut PinnedBuffer,
        hidden: usize,
    ) -> Result<(), CudaError> {
        crate::moe::route_single_token(
            cuda,
            blas,
            x,
            &self.router,
            self.bias.as_ref(),
            self.bias_len,
            self.experts,
            hidden,
            self.top_k,
            self.route_scale,
            self.norm_eps,
            self.router_score,
            &mut self.logits,
            &mut self.indices,
            &mut self.weights,
        )?;
        self.weights
            .download_words_into_pinned_at(cuda, pinned_in, hidden, self.top_k)?;
        self.indices.download_words_into_pinned_at(
            cuda,
            pinned_in,
            hidden + self.top_k,
            self.top_k,
        )?;
        Ok(())
    }
}

fn supports_device_shared_ffn(moe: &MoELayer, hidden: usize) -> bool {
    let Some(shared) = &moe.shared else {
        return false;
    };
    let width = shared.intermediate;
    if !matches!(moe.activation, MoEActivation::Silu)
        || width == 0
        || check_weight_shape(&shared.up, hidden, width, "shared.up").is_err()
        || check_weight_shape(&shared.gate, hidden, width, "shared.gate").is_err()
        || check_weight_shape(&shared.down, width, hidden, "shared.down").is_err()
        || require_device_weight(&shared.up, "shared.up").is_err()
        || require_device_weight(&shared.gate, "shared.gate").is_err()
        || require_device_weight(&shared.down, "shared.down").is_err()
    {
        return false;
    }
    if let Some(gate) = &shared.output_gate
        && (check_weight_shape(gate, hidden, 1, "shared.output_gate").is_err()
            || require_device_embedding(gate).is_err())
    {
        return false;
    }
    true
}

fn supports_table_device_moe(moe: &MoELayer, hidden: usize) -> bool {
    let experts = moe.experts.len();
    if hidden == 0
        || experts == 0
        || moe.top_k == 0
        || moe.top_k > MAX_ROUTED_TOP_K
        || moe.top_k > experts
        || moe.router.rows() != experts
        || moe.router.cols() != hidden
        || require_device_embedding(&moe.router).is_err()
        || (!moe.expert_bias.is_empty() && moe.expert_bias.len() != experts)
    {
        return false;
    }
    if moe.shared.is_some() && !supports_device_shared_ffn(moe, hidden) {
        return false;
    }
    match &moe.experts {
        MoEExperts::Separate(list) => {
            let width = list[0].up.rows();
            if width == 0 {
                return false;
            }
            list.iter().all(|expert| {
                expert.up.rows() == width
                    && expert.up.cols() == hidden
                    && expert.gate.rows() == width
                    && expert.gate.cols() == hidden
                    && expert.down.rows() == hidden
                    && expert.down.cols() == width
                    && [&expert.gate, &expert.up, &expert.down]
                        .into_iter()
                        .all(|w| raw_table_mat(w).is_ok_and(|mat| table_mat_regions(mat).is_ok()))
            })
        }
        MoEExperts::Stacked(stacked) => {
            stacked.intermediate > 0
                && matches!(
                    (&stacked.gate_up, &stacked.down),
                    (StackedMat::Quant(gu), StackedMat::Quant(dn))
                        if gu.rows == stacked.experts * 2 * stacked.intermediate
                            && gu.cols == hidden
                            && dn.rows == stacked.experts * hidden
                            && dn.cols == stacked.intermediate
                            && table_mat_regions(gu).is_ok()
                            && table_mat_regions(dn).is_ok()
                )
        }
    }
}

fn supports_device_moe(moe: &MoELayer, hidden: usize) -> bool {
    looped::supports_native_device_moe(moe) || supports_table_device_moe(moe, hidden)
}

fn planned_table_moe_aux_bytes(
    moe: &MoELayer,
    hidden: usize,
) -> Result<(usize, usize), DeviceError> {
    let experts = moe.experts.len();
    let router_bytes = router_planned_bytes(moe, experts, hidden);
    let bias_bytes = if moe.expert_bias.is_empty() {
        0
    } else {
        moe.expert_bias.len() * 4
    };
    let (intermediate, exp_bytes, exp_tensors) = match &moe.experts {
        MoEExperts::Separate(list) => {
            let gates: Vec<&Mat> = list
                .iter()
                .map(|e| raw_table_mat(&e.gate))
                .collect::<Result<_, _>>()?;
            let ups: Vec<&Mat> = list
                .iter()
                .map(|e| raw_table_mat(&e.up))
                .collect::<Result<_, _>>()?;
            let downs: Vec<&Mat> = list
                .iter()
                .map(|e| raw_table_mat(&e.down))
                .collect::<Result<_, _>>()?;
            let (gb, gt) = TableExpertMatrix::planned_separate_bytes(&gates)?;
            let (ub, ut) = TableExpertMatrix::planned_separate_bytes(&ups)?;
            let (db, dt) = TableExpertMatrix::planned_separate_bytes(&downs)?;
            (ups[0].rows, gb + ub + db, gt + ut + dt)
        }
        MoEExperts::Stacked(stacked) => {
            let (StackedMat::Quant(gu), StackedMat::Quant(dn)) = (&stacked.gate_up, &stacked.down)
            else {
                return Err(unsupported(
                    "on-device table MoE requires stacked quant experts",
                ));
            };
            let (gb, gt) = TableExpertMatrix::planned_stacked_bytes(
                gu,
                stacked.experts,
                2 * stacked.intermediate,
            )?;
            let (db, dt) = TableExpertMatrix::planned_stacked_bytes(dn, stacked.experts, hidden)?;
            (stacked.intermediate, gb + db, gt + dt)
        }
    };
    let (shared_bytes, shared_tensors) = moe
        .shared
        .as_ref()
        .map_or((0, 0), |s| DeviceSharedFfn::planned_aux_bytes(s, hidden));
    let scratch_bytes = TableRoutedScratch::planned_bytes(experts, moe.top_k, intermediate, hidden);
    let tensors = 1 + usize::from(!moe.expert_bias.is_empty()) + exp_tensors + shared_tensors;
    Ok((
        router_bytes + bias_bytes + exp_bytes + shared_bytes + scratch_bytes,
        tensors,
    ))
}

fn planned_device_moe_aux_bytes(
    moe: &MoELayer,
    hidden: usize,
) -> Result<(usize, usize), DeviceError> {
    if looped::supports_native_device_moe(moe) {
        looped::planned_native_moe_bytes(moe, hidden)
    } else {
        planned_table_moe_aux_bytes(moe, hidden)
    }
}

fn granule_round(bytes: usize) -> usize {
    if bytes >= ALLOC_GRANULE {
        bytes.div_ceil(ALLOC_GRANULE).saturating_mul(ALLOC_GRANULE)
    } else {
        bytes
    }
}

fn planned_shared_ffn_footprint(shared: &MoEShared, hidden: usize) -> Result<usize, DeviceError> {
    let mut seen = HashMap::new();
    let mut footprint = 0usize;
    for w in [&shared.up, &shared.gate, &shared.down] {
        let mut w_bytes = 0usize;
        account_weight(w, &mut seen, &mut w_bytes)?;
        footprint = footprint.saturating_add(granule_round(w_bytes));
    }
    Ok(footprint.saturating_add(DeviceSharedFfn::planned_aux_bytes(shared, hidden).0))
}

fn planned_host_shared_footprint(shared: &MoEShared, hidden: usize) -> Result<usize, DeviceError> {
    Ok(planned_shared_ffn_footprint(shared, hidden)?.saturating_add(hidden.saturating_mul(4)))
}

fn planned_device_moe_footprint(moe: &MoELayer, hidden: usize) -> Result<usize, DeviceError> {
    let mut footprint = granule_round(router_planned_bytes(moe, moe.experts.len(), hidden));
    if !moe.expert_bias.is_empty() {
        footprint = footprint.saturating_add(moe.expert_bias.len() * 4);
    }
    if looped::supports_native_device_moe(moe) {
        let MoEExperts::Stacked(stacked) = &moe.experts else {
            return Err(unsupported("expected stacked native experts"));
        };
        let (StackedMat::Native(gu), StackedMat::Native(dn)) = (&stacked.gate_up, &stacked.down)
        else {
            return Err(unsupported("expected native NVFP4/MXFP8 experts"));
        };
        footprint = footprint
            .saturating_add(granule_round(gu.layout.codes_len as usize))
            .saturating_add(granule_round(gu.layout.scales_len as usize))
            .saturating_add(granule_round(dn.layout.codes_len as usize))
            .saturating_add(granule_round(dn.layout.scales_len as usize))
            .saturating_add(
                (stacked.experts + moe.top_k * 2 + 3 * stacked.intermediate + hidden) * 4,
            );
        return Ok(footprint);
    }
    let intermediate = match &moe.experts {
        MoEExperts::Separate(list) => {
            let gates: Vec<&Mat> = list
                .iter()
                .map(|e| raw_table_mat(&e.gate))
                .collect::<Result<_, _>>()?;
            let ups: Vec<&Mat> = list
                .iter()
                .map(|e| raw_table_mat(&e.up))
                .collect::<Result<_, _>>()?;
            let downs: Vec<&Mat> = list
                .iter()
                .map(|e| raw_table_mat(&e.down))
                .collect::<Result<_, _>>()?;
            for group in [&gates, &ups, &downs] {
                let mut total_q = 0usize;
                let mut total_s = 0usize;
                for mat in group {
                    let reg = table_mat_regions(mat)?;
                    total_q = total_q.saturating_add(reg.data.len() + 63);
                    total_s = total_s.saturating_add(reg.scales.len());
                }
                footprint = footprint
                    .saturating_add(granule_round(total_q))
                    .saturating_add(granule_round(total_s))
                    .saturating_add(group.len() * 32);
            }
            ups[0].rows
        }
        MoEExperts::Stacked(stacked) => {
            let (StackedMat::Quant(gu), StackedMat::Quant(dn)) = (&stacked.gate_up, &stacked.down)
            else {
                return Err(unsupported("expected stacked quant experts"));
            };
            for mat in [gu, dn] {
                let reg = table_mat_regions(mat)?;
                footprint = footprint
                    .saturating_add(granule_round(reg.data.len()))
                    .saturating_add(granule_round(reg.scales.len()))
                    .saturating_add(stacked.experts * 32);
            }
            stacked.intermediate
        }
    };
    footprint = footprint.saturating_add(TableRoutedScratch::planned_bytes(
        moe.experts.len(),
        moe.top_k,
        intermediate,
        hidden,
    ));
    if let Some(shared) = &moe.shared {
        footprint = footprint.saturating_add(planned_shared_ffn_footprint(shared, hidden)?);
    }
    Ok(footprint)
}

#[allow(clippy::too_many_arguments)]
fn moe_kv_reserve(
    instance: &Instance,
    kv_type: DeviceKvType,
    loop_passes: usize,
    has_fit_context: bool,
    custom_budget: bool,
    floor_context: usize,
    requested: usize,
) -> Result<usize, DeviceError> {
    if custom_budget {
        if has_fit_context {
            Ok(
                planned_kv_bytes(instance, kv_type, floor_context, loop_passes)?
                    .saturating_add(FIT_HEADROOM),
            )
        } else {
            planned_kv_bytes(instance, kv_type, requested, loop_passes)
        }
    } else if has_fit_context {
        let reserve_context = requested
            .min(AUTO_MOE_FIT_CONTEXT_RESERVE)
            .max(floor_context);
        Ok(
            planned_kv_footprint(instance, kv_type, reserve_context, loop_passes)?
                .saturating_add(FIT_HEADROOM)
                .saturating_add(AUTO_MOE_DRIVER_OVERHEAD),
        )
    } else {
        Ok(
            planned_kv_footprint(instance, kv_type, requested, loop_passes)?
                .saturating_add(64 << 20)
                .saturating_add(AUTO_MOE_DRIVER_OVERHEAD),
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn host_placement_running_base(
    instance: &Instance,
    moe_on_device: &[bool],
    shared_on_device: &[bool],
    router_on_device: &[bool],
    kv_type: DeviceKvType,
    loop_passes: usize,
    scratch_bytes: usize,
    has_fit_context: bool,
    custom_budget: bool,
    floor_context: usize,
    requested: usize,
) -> Result<usize, DeviceError> {
    let base_matrices =
        planned_weight_bytes_with(instance, false, moe_on_device, shared_on_device)?;
    let (base_aux, _) = planned_aux_bytes_with(
        instance,
        moe_on_device,
        shared_on_device,
        router_on_device,
        loop_passes,
    )?;
    let kv_reserve = moe_kv_reserve(
        instance,
        kv_type,
        loop_passes,
        has_fit_context,
        custom_budget,
        floor_context,
        requested,
    )?;
    Ok(base_matrices
        .saturating_add(base_aux)
        .saturating_add(scratch_bytes)
        .saturating_add(kv_reserve))
}

/// Decides which host-routed MoE layers keep their router resident on the
/// device so routing executes on the GPU stream and sends only the `top_k`
/// indices and weights down with the hidden state.
#[allow(clippy::too_many_arguments)]
fn plan_host_router_placement(
    instance: &Instance,
    moe_on_device: &[bool],
    shared_on_device: &[bool],
    kv_type: DeviceKvType,
    loop_passes: usize,
    budget: usize,
    scratch_bytes: usize,
    has_fit_context: bool,
    custom_budget: bool,
    floor_context: usize,
    requested: usize,
) -> Result<Vec<bool>, DeviceError> {
    let n = instance.layers.len();
    let mut router_on_device = vec![false; n];
    if looped::is_block_residual_model(instance) {
        return Ok(router_on_device);
    }
    let hidden = instance.config.embedding_length;
    let has_candidate = instance.layers.iter().enumerate().any(|(index, layer)| {
        !moe_on_device[index]
            && layer
                .moe
                .as_ref()
                .is_some_and(|moe| supports_device_host_router(moe, hidden))
    });
    if !has_candidate {
        return Ok(router_on_device);
    }
    let mut running = host_placement_running_base(
        instance,
        moe_on_device,
        shared_on_device,
        &router_on_device,
        kv_type,
        loop_passes,
        scratch_bytes,
        has_fit_context,
        custom_budget,
        floor_context,
        requested,
    )?;
    for (index, layer) in instance.layers.iter().enumerate() {
        if moe_on_device[index] {
            continue;
        }
        if let Some(moe) = &layer.moe
            && supports_device_host_router(moe, hidden)
        {
            let footprint = DeviceHostRouter::planned_footprint(moe, hidden);
            if running.saturating_add(footprint) <= budget {
                router_on_device[index] = true;
                running = running.saturating_add(footprint);
            }
        }
    }
    Ok(router_on_device)
}

/// Decides which host-routed MoE layers keep their always-on shared expert
/// resident on the device so it can overlap with CPU routed experts without
/// exceeding the VRAM budget.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn plan_host_shared_placement(
    instance: &Instance,
    moe_on_device: &[bool],
    kv_type: DeviceKvType,
    loop_passes: usize,
    budget: usize,
    scratch_bytes: usize,
    has_fit_context: bool,
    custom_budget: bool,
    floor_context: usize,
    requested: usize,
) -> Result<Vec<bool>, DeviceError> {
    let no_routers = vec![false; instance.layers.len()];
    plan_host_shared_placement_with_routers(
        instance,
        moe_on_device,
        &no_routers,
        kv_type,
        loop_passes,
        budget,
        scratch_bytes,
        has_fit_context,
        custom_budget,
        floor_context,
        requested,
    )
}

#[allow(clippy::too_many_arguments)]
fn plan_host_shared_placement_with_routers(
    instance: &Instance,
    moe_on_device: &[bool],
    router_on_device: &[bool],
    kv_type: DeviceKvType,
    loop_passes: usize,
    budget: usize,
    scratch_bytes: usize,
    has_fit_context: bool,
    custom_budget: bool,
    floor_context: usize,
    requested: usize,
) -> Result<Vec<bool>, DeviceError> {
    let n = instance.layers.len();
    let mut shared_on_device = vec![false; n];
    // Looped block-residual layers dispatch host-routed FFNs without a cuBLAS
    // handle, so keep any shared expert on the host for looped models.
    if looped::is_block_residual_model(instance) {
        return Ok(shared_on_device);
    }
    let hidden = instance.config.embedding_length;
    let has_candidate = instance.layers.iter().enumerate().any(|(index, layer)| {
        !moe_on_device[index]
            && layer
                .moe
                .as_ref()
                .is_some_and(|moe| supports_device_shared_ffn(moe, hidden))
    });
    if !has_candidate {
        return Ok(shared_on_device);
    }
    let mut running = host_placement_running_base(
        instance,
        moe_on_device,
        &shared_on_device,
        router_on_device,
        kv_type,
        loop_passes,
        scratch_bytes,
        has_fit_context,
        custom_budget,
        floor_context,
        requested,
    )?;
    for (index, layer) in instance.layers.iter().enumerate() {
        if moe_on_device[index] {
            continue;
        }
        if let Some(moe) = &layer.moe
            && supports_device_shared_ffn(moe, hidden)
            && let Some(shared) = &moe.shared
        {
            let footprint = planned_host_shared_footprint(shared, hidden)?;
            if running.saturating_add(footprint) <= budget {
                shared_on_device[index] = true;
                running = running.saturating_add(footprint);
            }
        }
    }
    Ok(shared_on_device)
}

/// `(moe_on_device, shared_on_device, router_on_device)`, one entry per layer.
type LayerResidency = (Vec<bool>, Vec<bool>, Vec<bool>);

/// Plans `(moe_on_device, shared_on_device, router_on_device)` across all
/// layers in descending heat-density order (always-on routers first, always-on
/// shared experts second, full routed expert slabs third).
#[allow(clippy::too_many_arguments)]
fn plan_all_moe_residency(
    instance: &Instance,
    placement: MoePlacement,
    kv_type: DeviceKvType,
    loop_passes: usize,
    budget: usize,
    scratch_bytes: usize,
    has_fit_context: bool,
    custom_budget: bool,
    floor_context: usize,
    requested: usize,
) -> Result<LayerResidency, DeviceError> {
    let n = instance.layers.len();
    match placement {
        MoePlacement::DeviceOnly => {
            let moe_on_device = instance.layers.iter().map(|l| l.moe.is_some()).collect();
            Ok((moe_on_device, vec![false; n], vec![false; n]))
        }
        MoePlacement::HostOnly => {
            let moe_on_device = vec![false; n];
            let no_shared = vec![false; n];
            let router_on_device = plan_host_router_placement(
                instance,
                &moe_on_device,
                &no_shared,
                kv_type,
                loop_passes,
                budget,
                scratch_bytes,
                has_fit_context,
                custom_budget,
                floor_context,
                requested,
            )?;
            let shared_on_device = plan_host_shared_placement_with_routers(
                instance,
                &moe_on_device,
                &router_on_device,
                kv_type,
                loop_passes,
                budget,
                scratch_bytes,
                has_fit_context,
                custom_budget,
                floor_context,
                requested,
            )?;
            Ok((moe_on_device, shared_on_device, router_on_device))
        }
        MoePlacement::Auto => {
            let mut moe_on_device = vec![false; n];
            let no_shared = vec![false; n];
            let mut router_on_device = plan_host_router_placement(
                instance,
                &moe_on_device,
                &no_shared,
                kv_type,
                loop_passes,
                budget,
                scratch_bytes,
                has_fit_context,
                custom_budget,
                floor_context,
                requested,
            )?;
            let mut shared_on_device = plan_host_shared_placement_with_routers(
                instance,
                &moe_on_device,
                &router_on_device,
                kv_type,
                loop_passes,
                budget,
                scratch_bytes,
                has_fit_context,
                custom_budget,
                floor_context,
                requested,
            )?;

            let hidden = instance.config.embedding_length;
            let is_looped = looped::is_block_residual_model(instance);
            let base_matrices =
                planned_weight_bytes_with(instance, false, &moe_on_device, &no_shared)?;
            let (base_aux, _) =
                planned_aux_bytes(instance, &moe_on_device, &no_shared, loop_passes)?;
            let kv_reserve = moe_kv_reserve(
                instance,
                kv_type,
                loop_passes,
                has_fit_context,
                custom_budget,
                floor_context,
                requested,
            )?;
            let mut running = base_matrices
                .saturating_add(base_aux)
                .saturating_add(scratch_bytes)
                .saturating_add(kv_reserve);
            for (index, layer) in instance.layers.iter().enumerate() {
                let Some(moe) = &layer.moe else {
                    continue;
                };
                if router_on_device[index] {
                    running =
                        running.saturating_add(DeviceHostRouter::planned_footprint(moe, hidden));
                }
                if shared_on_device[index]
                    && let Some(shared) = &moe.shared
                {
                    running =
                        running.saturating_add(planned_host_shared_footprint(shared, hidden)?);
                }
            }

            let mut candidates: Vec<(usize, usize, usize)> = Vec::new();
            for (index, layer) in instance.layers.iter().enumerate() {
                let Some(moe) = &layer.moe else {
                    continue;
                };
                if !supports_device_moe(moe, hidden) {
                    continue;
                }
                let visits = if is_looped && loop_passes > 1 {
                    looped::layer_visit_count(instance, index, loop_passes)
                } else {
                    1
                };
                let footprint = planned_device_moe_footprint(moe, hidden)?;
                candidates.push((index, visits, footprint));
            }
            candidates.sort_by(|&(a_idx, a_visits, a_fp), &(b_idx, b_visits, b_fp)| {
                (a_visits as u128 * b_fp as u128)
                    .cmp(&(b_visits as u128 * a_fp as u128))
                    .reverse()
                    .then_with(|| a_idx.cmp(&b_idx))
            });
            for (index, _, full_fp) in candidates {
                let moe = instance.layers[index].moe.as_ref().expect("candidate moe");
                let mut reserved = 0usize;
                if router_on_device[index] {
                    reserved =
                        reserved.saturating_add(DeviceHostRouter::planned_footprint(moe, hidden));
                }
                if shared_on_device[index]
                    && let Some(shared) = &moe.shared
                {
                    reserved =
                        reserved.saturating_add(planned_host_shared_footprint(shared, hidden)?);
                }
                let upgraded = running.saturating_sub(reserved).saturating_add(full_fp);
                if upgraded <= budget {
                    moe_on_device[index] = true;
                    router_on_device[index] = false;
                    shared_on_device[index] = false;
                    running = upgraded;
                }
            }
            Ok((moe_on_device, shared_on_device, router_on_device))
        }
    }
}

fn ensure_pinned_batch_buffers(
    cuda: &Cuda,
    xs: &mut Option<PinnedBuffer>,
    ys: &mut Option<PinnedBuffer>,
    h2d_event: Option<&StreamEvent>,
    h2d_pending: &mut bool,
    elems: usize,
) -> Result<(), CudaError> {
    let need_grow =
        xs.as_ref().is_none_or(|b| b.len() < elems) || ys.as_ref().is_none_or(|b| b.len() < elems);
    if need_grow {
        if *h2d_pending {
            if let Some(event) = h2d_event {
                event.synchronize()?;
            }
            *h2d_pending = false;
        }
        *xs = Some(cuda.alloc_pinned_f32(elems)?);
        *ys = Some(cuda.alloc_pinned_f32(elems)?);
    }
    Ok(())
}

/// A routed (mixture-of-experts) FFN whose router and experts stay in host
/// memory, mapped from the container, and run through the engine's
/// [`moe_block`] on the CPU.
///
/// Transfers stage through page-locked host memory ([`PinnedBuffer`]). When the
/// layer has an eligible shared expert that fits the VRAM budget, the shared
/// expert stays resident on the device (`gpu_shared`) and executes concurrently
/// on the GPU stream while the CPU evaluates the routed experts, then the two
/// outputs are summed on the device.
struct HostRoutedFfn {
    block: MoELayer,
    hidden: usize,
    gpu_router: Option<DeviceHostRouter>,
    gpu_shared: Option<DeviceSharedFfn>,
    routed_out: Option<DeviceBuffer>,
    pinned_in: PinnedBuffer,
    pinned_out: PinnedBuffer,
    batch_xs: Option<PinnedBuffer>,
    batch_ys: Option<PinnedBuffer>,
    d2h_event: StreamEvent,
    h2d_event: StreamEvent,
    h2d_pending: bool,
    logits: Vec<f32>,
    indices: Vec<usize>,
    weights: Vec<f32>,
    gate_up: Vec<f32>,
    act: Vec<f32>,
    expert_out: Vec<f32>,
    up: Vec<f32>,
    gate: Vec<f32>,
    quant_q16: Vec<i16>,
    quant_scales: Vec<f32>,
}

impl Drop for HostRoutedFfn {
    fn drop(&mut self) {
        if self.h2d_pending {
            let _ = self.h2d_event.synchronize();
            self.h2d_pending = false;
        }
    }
}

impl HostRoutedFfn {
    fn new(
        cuda: &Cuda,
        mut block: MoELayer,
        hidden: usize,
        router_on_device: bool,
        shared_on_device: bool,
        cache: &mut WeightCache,
    ) -> Result<Self, DeviceError> {
        let gpu_router = if router_on_device {
            Some(DeviceHostRouter::from_moe(cuda, &block, hidden)?)
        } else {
            None
        };
        let (gpu_shared, routed_out) = if shared_on_device {
            let shared = block.shared.take().ok_or_else(|| {
                shape(
                    "host routed FFN",
                    "shared expert requested on device but absent from layer",
                )
            })?;
            (
                Some(DeviceSharedFfn::from_shared(cuda, &shared, hidden, cache)?),
                Some(cuda.alloc_f32(hidden)?),
            )
        } else {
            (None, None)
        };
        let (intermediate, gate_up_len) = moe_scratch_widths(&block);
        // Every matrix the block reads has `hidden` or `intermediate` columns,
        // so this many 32-element activation blocks covers the widest.
        let quant_blocks = hidden.max(intermediate).div_ceil(32).max(1);
        let experts = block.experts.len();
        let top_k = block.top_k;
        let pinned_in_words = if gpu_router.is_some() {
            hidden + 2 * top_k
        } else {
            hidden
        };
        Ok(Self {
            hidden,
            gpu_router,
            gpu_shared,
            routed_out,
            pinned_in: cuda.alloc_pinned_f32(pinned_in_words)?,
            pinned_out: cuda.alloc_pinned_f32(hidden)?,
            batch_xs: None,
            batch_ys: None,
            d2h_event: StreamEvent::new(cuda)?,
            h2d_event: StreamEvent::new(cuda)?,
            h2d_pending: false,
            logits: vec![0.0; experts],
            indices: vec![0; top_k],
            weights: vec![0.0; top_k],
            gate_up: vec![0.0; gate_up_len],
            act: vec![0.0; intermediate],
            expert_out: vec![0.0; hidden],
            up: vec![0.0; intermediate],
            gate: vec![0.0; intermediate],
            quant_q16: vec![0; quant_blocks * 32],
            quant_scales: vec![0.0; quant_blocks],
            block,
        })
    }

    fn aux_byte_len(&self) -> usize {
        self.gpu_router
            .as_ref()
            .map_or(0, DeviceHostRouter::aux_byte_len)
            + self
                .gpu_shared
                .as_ref()
                .map_or(0, DeviceSharedFfn::aux_byte_len)
            + self.routed_out.as_ref().map_or(0, DeviceBuffer::byte_len)
    }

    /// Runs the block on `norm` (the layer's normed input, on the device) and
    /// writes its output into `proj` (host-only shared expert path).
    fn run(
        &mut self,
        cuda: &Cuda,
        norm: &DeviceBuffer,
        proj: &mut DeviceBuffer,
    ) -> Result<(), DeviceError> {
        self.run_inner(cuda, None, norm, proj)
    }

    /// Runs the block on `norm` and writes its output into `proj`, overlapping
    /// the GPU-resident shared expert with CPU routed experts when resident.
    pub(super) fn run_with_shared(
        &mut self,
        cuda: &Cuda,
        blas: &Blas,
        mode: Int8Decode,
        norm: &DeviceBuffer,
        proj: &mut DeviceBuffer,
    ) -> Result<(), DeviceError> {
        self.run_inner(cuda, Some((blas, mode)), norm, proj)
    }

    fn run_inner(
        &mut self,
        cuda: &Cuda,
        shared_ctx: Option<(&Blas, Int8Decode)>,
        norm: &DeviceBuffer,
        proj: &mut DeviceBuffer,
    ) -> Result<(), DeviceError> {
        use mantle_engine::profile::host_moe;
        let d2h_enq = host_moe::scope(host_moe::Phase::D2hEnqueue);
        norm.download_f32_into_pinned(cuda, &mut self.pinned_in, self.hidden)?;
        let blas_opt = shared_ctx.map(|(blas, _)| blas);
        let routed_on_gpu = if let Some(router) = &mut self.gpu_router
            && router.can_run(blas_opt)
        {
            router.run_and_stage(cuda, blas_opt, norm, &mut self.pinned_in, self.hidden)?;
            true
        } else {
            false
        };
        self.d2h_event.record(cuda)?;
        let has_gpu_shared = if let Some(shared) = &mut self.gpu_shared {
            let (blas, mode) = shared_ctx.ok_or_else(|| {
                shape(
                    "host routed FFN",
                    "GPU shared expert requires cuBLAS context",
                )
            })?;
            shared.run(cuda, blas, mode, norm, proj, None)?;
            true
        } else {
            false
        };
        drop(d2h_enq);
        mantle_kernels::parallel::prewake_moe_pool();
        // Wait only for the D2H copies (`norm` + device routing selection); GPU
        // shared expert continues concurrently on the stream while CPU computes
        // routed experts.
        {
            let _wait = host_moe::scope(host_moe::Phase::D2hWait);
            self.d2h_event.synchronize()?;
        }
        let _host_total = host_moe::scope(host_moe::Phase::HostTotal);
        let pinned_in = self.pinned_in.as_slice();
        if routed_on_gpu {
            let top_k = self.block.top_k;
            let experts = self.block.experts.len();
            let staged_weights = &pinned_in[self.hidden..self.hidden + top_k];
            let staged_indices = &pinned_in[self.hidden + top_k..self.hidden + 2 * top_k];
            for slot in 0..top_k {
                let raw_idx = staged_indices[slot].to_bits() as i32;
                let w = staged_weights[slot];
                if raw_idx >= 0 && (raw_idx as usize) < experts && w != 0.0 {
                    self.indices[slot] = raw_idx as usize;
                    self.weights[slot] = w;
                } else {
                    self.indices[slot] = 0;
                    self.weights[slot] = 0.0;
                }
            }
        }
        let mut scratch = MoeScratch {
            logits: &mut self.logits,
            indices: &mut self.indices,
            weights: &mut self.weights,
            out: self.pinned_out.as_mut_slice(),
            gate_up: &mut self.gate_up,
            act: &mut self.act,
            expert_out: &mut self.expert_out,
            up: &mut self.up,
            gate: &mut self.gate,
        };
        let x = &pinned_in[..self.hidden];
        let res = if routed_on_gpu {
            moe_block_prerouted(
                &self.block,
                self.hidden,
                x,
                &mut self.quant_q16,
                &mut self.quant_scales,
                &mut scratch,
            )
        } else {
            moe_block(
                &self.block,
                self.hidden,
                x,
                &mut self.quant_q16,
                &mut self.quant_scales,
                &mut scratch,
            )
        };
        res.map_err(|error| DeviceError::Shape {
            tensor: "host routed FFN".to_string(),
            message: error.to_string(),
        })?;
        let _h2d = host_moe::scope(host_moe::Phase::H2dEnqueue);
        if has_gpu_shared {
            let routed_out = self
                .routed_out
                .as_ref()
                .ok_or_else(|| shape("host routed FFN", "missing device routed_out buffer"))?;
            routed_out.upload_f32_from_pinned(cuda, &self.pinned_out, self.hidden)?;
            self.h2d_event.record(cuda)?;
            self.h2d_pending = true;
            add_vectors_n(cuda, proj, routed_out, self.hidden)?;
        } else {
            proj.upload_f32_from_pinned(cuda, &self.pinned_out, self.hidden)?;
            self.h2d_event.record(cuda)?;
            self.h2d_pending = true;
        }
        Ok(())
    }

    /// Runs the routed block across `n` contiguous hidden rows on the CPU using
    /// expert-grouped [`moe_block_seq`] and uploads the result back to `proj`.
    pub(super) fn run_batch(
        &mut self,
        cuda: &Cuda,
        norm: &DeviceBuffer,
        proj: &mut DeviceBuffer,
        n: usize,
    ) -> Result<(), DeviceError> {
        self.run_batch_inner(cuda, None, norm, proj, n)
    }

    /// Runs the routed block across `n` rows, overlapping the batched GPU
    /// shared expert with CPU `moe_block_seq` when resident.
    pub(super) fn run_batch_with_shared(
        &mut self,
        gemm: &prefill::Gemm,
        moe_scratch: &mut MoeBatchScratch,
        norm: &DeviceBuffer,
        proj: &mut DeviceBuffer,
        n: usize,
    ) -> Result<(), DeviceError> {
        self.run_batch_inner(gemm.cuda, Some((gemm, moe_scratch)), norm, proj, n)
    }

    fn run_batch_inner(
        &mut self,
        cuda: &Cuda,
        mut shared_ctx: Option<(&prefill::Gemm, &mut MoeBatchScratch)>,
        norm: &DeviceBuffer,
        proj: &mut DeviceBuffer,
        n: usize,
    ) -> Result<(), DeviceError> {
        if n == 0 {
            return Ok(());
        }
        let elems = n * self.hidden;
        if self.gpu_shared.is_some() && shared_ctx.is_none() {
            return Err(shape(
                "host routed FFN",
                "GPU shared expert batch requires GEMM context",
            ));
        }
        let (batch_xs, batch_ys, h2d_event, h2d_pending, shared_runner) = match &mut shared_ctx {
            Some((gemm, moe_scratch)) => {
                if moe_scratch.host_h2d_event.is_none() {
                    moe_scratch.host_h2d_event = Some(StreamEvent::new(cuda)?);
                }
                if self.gpu_shared.is_some()
                    && moe_scratch
                        .host_routed_out
                        .as_ref()
                        .is_none_or(|b| b.len() < elems)
                {
                    if moe_scratch.host_h2d_pending {
                        if let Some(event) = &moe_scratch.host_h2d_event {
                            event.synchronize()?;
                        }
                        moe_scratch.host_h2d_pending = false;
                    }
                    moe_scratch.host_routed_out = Some(cuda.alloc_f32(elems)?);
                }
                (
                    &mut moe_scratch.host_batch_xs,
                    &mut moe_scratch.host_batch_ys,
                    moe_scratch
                        .host_h2d_event
                        .as_ref()
                        .expect("host_h2d_event allocated"),
                    &mut moe_scratch.host_h2d_pending,
                    Some((*gemm, &mut moe_scratch.shared, &moe_scratch.host_routed_out)),
                )
            }
            None => (
                &mut self.batch_xs,
                &mut self.batch_ys,
                &self.h2d_event,
                &mut self.h2d_pending,
                None,
            ),
        };
        ensure_pinned_batch_buffers(
            cuda,
            batch_xs,
            batch_ys,
            Some(h2d_event),
            h2d_pending,
            elems,
        )?;
        let xs_buf = batch_xs.as_mut().expect("batch_xs allocated");
        norm.download_f32_into_pinned(cuda, xs_buf, elems)?;
        self.d2h_event.record(cuda)?;
        let mut routed_out_dev: Option<&DeviceBuffer> = None;
        if let (Some(shared), Some((gemm, shared_scratch, host_routed_out))) =
            (&mut self.gpu_shared, shared_runner)
        {
            shared.run_batch(gemm, shared_scratch, norm, proj, n)?;
            routed_out_dev = host_routed_out.as_ref();
        }
        // Wait only for the D2H copy of `norm`; GPU shared expert continues
        // concurrently on the stream while CPU computes routed experts.
        self.d2h_event.synchronize()?;
        let xs = &batch_xs.as_ref().expect("batch_xs allocated").as_slice()[..elems];
        let ys = &mut batch_ys
            .as_mut()
            .expect("batch_ys allocated")
            .as_mut_slice()[..elems];
        moe_block_seq(&self.block, self.hidden, xs, ys).map_err(|error| DeviceError::Shape {
            tensor: "host routed FFN".to_string(),
            message: error.to_string(),
        })?;
        let ys_buf = batch_ys.as_ref().expect("batch_ys allocated");
        if let Some(routed_out) = routed_out_dev {
            routed_out.upload_f32_from_pinned(cuda, ys_buf, elems)?;
            h2d_event.record(cuda)?;
            *h2d_pending = true;
            add_vectors_n(cuda, proj, routed_out, elems)?;
        } else {
            proj.upload_f32_from_pinned(cuda, ys_buf, elems)?;
            h2d_event.record(cuda)?;
            *h2d_pending = true;
        }
        Ok(())
    }
}

/// Backing storage for one attention layer's device KV cache.
pub(super) enum DeviceKvStorage {
    F16 {
        k: DeviceBuffer,
        v: DeviceBuffer,
    },
    Q8 {
        k: DeviceBuffer,
        k_scales: DeviceBuffer,
        v: DeviceBuffer,
        v_scales: DeviceBuffer,
        blocks_per_row: usize,
    },
}

pub(super) enum DeviceKvSnapshot {
    F16 {
        k: Vec<u8>,
        v: Vec<u8>,
    },
    Q8 {
        k: Vec<u8>,
        k_scales: Vec<u8>,
        v: Vec<u8>,
        v_scales: Vec<u8>,
    },
}

impl DeviceKvSnapshot {
    pub(super) fn capture_async(
        storage: &DeviceKvStorage,
        cuda: &Cuda,
    ) -> Result<Self, DeviceError> {
        Ok(match storage {
            DeviceKvStorage::F16 { k, v } => Self::F16 {
                k: k.snapshot_bytes_async(cuda)?,
                v: v.snapshot_bytes_async(cuda)?,
            },
            DeviceKvStorage::Q8 {
                k,
                k_scales,
                v,
                v_scales,
                ..
            } => Self::Q8 {
                k: k.snapshot_bytes_async(cuda)?,
                k_scales: k_scales.snapshot_bytes_async(cuda)?,
                v: v.snapshot_bytes_async(cuda)?,
                v_scales: v_scales.snapshot_bytes_async(cuda)?,
            },
        })
    }

    pub(super) fn restore_async(
        &self,
        storage: &mut DeviceKvStorage,
        cuda: &Cuda,
    ) -> Result<(), DeviceError> {
        match (self, storage) {
            (Self::F16 { k: sk, v: sv }, DeviceKvStorage::F16 { k, v }) => {
                k.upload_bytes_at(cuda, 0, sk)?;
                v.upload_bytes_at(cuda, 0, sv)?;
                Ok(())
            }
            (
                Self::Q8 {
                    k: sk,
                    k_scales: sks,
                    v: sv,
                    v_scales: svs,
                },
                DeviceKvStorage::Q8 {
                    k,
                    k_scales,
                    v,
                    v_scales,
                    ..
                },
            ) => {
                k.upload_bytes_at(cuda, 0, sk)?;
                k_scales.upload_bytes_at(cuda, 0, sks)?;
                v.upload_bytes_at(cuda, 0, sv)?;
                v_scales.upload_bytes_at(cuda, 0, svs)?;
                Ok(())
            }
            _ => Err(shape("checkpoint", "kv snapshot dtype mismatch")),
        }
    }
}

const MAX_DEVICE_CHECKPOINTS: usize = 2;

struct DeviceCheckpoint {
    pos: usize,
    short_conv: Vec<(usize, Vec<u8>)>,
    delta_net: Vec<(usize, Vec<u8>, Vec<u8>)>,
    ngram_embed: Vec<(usize, Vec<i64>, Vec<u8>)>,
    qsa_tail: Vec<(usize, Vec<u8>)>,
    ring_kv: Vec<(usize, DeviceKvSnapshot)>,
    looped: Option<looped::LoopedCheckpoint>,
    mtp: Option<mtp::MtpCheckpoint>,
}

/// One layer's device KV cache, allocated once for the layer's cache length.
struct DeviceKv {
    storage: DeviceKvStorage,
    kv_stride: usize,
    cache_len: usize,
    /// True when the layer's cache wraps: its length is the sliding window,
    /// which is shorter than the context this run can reach. Attention takes
    /// this from here and never re-derives it from a position count.
    ring: bool,
    /// Raw indexer keys of the incomplete compression block, `[ratio, head_dim]` f32.
    qsa_tail: Option<DeviceBuffer>,
    /// Compressed normalised, first-position-rotated keys, `[blocks, head_dim]` f32.
    qsa_blocks: Option<DeviceBuffer>,
}

impl DeviceKv {
    fn byte_len(&self) -> usize {
        kv_storage_byte_len(&self.storage)
            + self.qsa_tail.as_ref().map_or(0, DeviceBuffer::byte_len)
            + self.qsa_blocks.as_ref().map_or(0, DeviceBuffer::byte_len)
    }
}

fn kv_storage_byte_len(storage: &DeviceKvStorage) -> usize {
    match storage {
        DeviceKvStorage::F16 { k, v } => k.byte_len() + v.byte_len(),
        DeviceKvStorage::Q8 {
            k,
            k_scales,
            v,
            v_scales,
            ..
        } => k.byte_len() + k_scales.byte_len() + v.byte_len() + v_scales.byte_len(),
    }
}

fn allocate_kv_storage(
    cuda: &Cuda,
    kv_type: DeviceKvType,
    rows: usize,
    stride: usize,
) -> Result<DeviceKvStorage, DeviceError> {
    let elems = rows
        .checked_mul(stride)
        .ok_or_else(|| shape("kv cache", "layer allocation overflows usize"))?;
    Ok(match kv_type {
        DeviceKvType::F16 => DeviceKvStorage::F16 {
            k: cuda.alloc_f16(elems)?,
            v: cuda.alloc_f16(elems)?,
        },
        DeviceKvType::Q8 => {
            if !stride.is_multiple_of(32) {
                return Err(unsupported(format!(
                    "Q8 KV cache requires kv_stride ({stride}) to be a multiple of 32"
                )));
            }
            let blocks_per_row = stride / 32;
            let scale_elems = rows
                .checked_mul(blocks_per_row)
                .ok_or_else(|| shape("kv cache", "scale allocation overflows usize"))?;
            DeviceKvStorage::Q8 {
                k: cuda.alloc_i8(elems)?,
                k_scales: cuda.alloc_f32(scale_elems)?,
                v: cuda.alloc_i8(elems)?,
                v_scales: cuda.alloc_f32(scale_elems)?,
                blocks_per_row,
            }
        }
    })
}

/// Per-token QSA indexer scoring and Top-K selection scratch.
struct QsaScratch {
    qk: DeviceBuffer,
    q_normed: DeviceBuffer,
    key_avg: DeviceBuffer,
    key_normed: DeviceBuffer,
    keys: DeviceBuffer,
    topk_keys: DeviceBuffer,
    kept_unsorted: DeviceBuffer,
    kept_sorted: DeviceBuffer,
    selected_pos: DeviceBuffer,
    topk_temp: DeviceBuffer,
}

impl QsaScratch {
    fn new(cuda: &Cuda, dims: &Dims) -> Result<Self, DeviceError> {
        let temp_bytes = qsa_topk_temp_bytes(dims.max_qsa_blocks, dims.max_qsa_keep)?;
        Ok(Self {
            qk: cuda.alloc_f32((dims.max_qsa_heads + 1) * dims.max_qsa_head_dim)?,
            q_normed: cuda.alloc_f32(dims.max_qsa_heads * dims.max_qsa_head_dim)?,
            key_avg: cuda.alloc_f32(dims.max_qsa_head_dim)?,
            key_normed: cuda.alloc_f32(dims.max_qsa_head_dim)?,
            keys: cuda.alloc_u64(dims.max_qsa_blocks)?,
            topk_keys: cuda.alloc_u64(dims.max_qsa_keep)?,
            kept_unsorted: cuda.alloc_i32(dims.max_qsa_keep)?,
            kept_sorted: cuda.alloc_i32(dims.max_qsa_keep)?,
            selected_pos: cuda.alloc_i32(dims.max_qsa_selected_len)?,
            topk_temp: cuda.alloc_u8(temp_bytes)?,
        })
    }

    fn planned_bytes(dims: &Dims) -> Result<usize, DeviceError> {
        if dims.max_qsa_keep == 0 {
            return Ok(0);
        }
        let temp_bytes = qsa_topk_temp_bytes(dims.max_qsa_blocks, dims.max_qsa_keep)?;
        let f32_elems = (dims.max_qsa_heads + 1) * dims.max_qsa_head_dim
            + dims.max_qsa_heads * dims.max_qsa_head_dim
            + 2 * dims.max_qsa_head_dim;
        let u64_elems = dims.max_qsa_blocks + dims.max_qsa_keep;
        let i32_elems = 2 * dims.max_qsa_keep + dims.max_qsa_selected_len;
        Ok(f32_elems * 4 + u64_elems * 8 + i32_elems * 4 + temp_bytes)
    }

    fn byte_len(&self) -> usize {
        self.qk.byte_len()
            + self.q_normed.byte_len()
            + self.key_avg.byte_len()
            + self.key_normed.byte_len()
            + self.keys.byte_len()
            + self.topk_keys.byte_len()
            + self.kept_unsorted.byte_len()
            + self.kept_sorted.byte_len()
            + self.selected_pos.byte_len()
            + self.topk_temp.byte_len()
    }
}

/// Per-token DeltaNet scratch buffers, allocated only when the model has at
/// least one DeltaNet layer.
struct DeltaScratch {
    qkv: DeviceBuffer,
    conv: DeviceBuffer,
    q: DeviceBuffer,
    k: DeviceBuffer,
    v: DeviceBuffer,
    a: DeviceBuffer,
    b: DeviceBuffer,
    z: DeviceBuffer,
    out: DeviceBuffer,
}

impl DeltaScratch {
    fn new(cuda: &Cuda, dims: &Dims) -> Result<Self, CudaError> {
        Ok(Self {
            qkv: cuda.alloc_f32(dims.max_delta_conv_dim)?,
            conv: cuda.alloc_f32(dims.max_delta_conv_dim)?,
            q: cuda.alloc_f32(dims.max_delta_key_dim)?,
            k: cuda.alloc_f32(dims.max_delta_key_dim)?,
            v: cuda.alloc_f32(dims.max_delta_value_dim)?,
            a: cuda.alloc_f32(dims.max_delta_value_heads)?,
            b: cuda.alloc_f32(dims.max_delta_value_heads)?,
            z: cuda.alloc_f32(dims.max_delta_value_dim)?,
            out: cuda.alloc_f32(dims.max_delta_value_dim)?,
        })
    }

    fn byte_len(&self) -> usize {
        self.qkv.byte_len()
            + self.conv.byte_len()
            + self.q.byte_len()
            + self.k.byte_len()
            + self.v.byte_len()
            + self.a.byte_len()
            + self.b.byte_len()
            + self.z.byte_len()
            + self.out.byte_len()
    }
}

/// Reusable per-token device buffers. Sized once from the model's maximum
/// layer width; every layer must fit inside them.
struct Scratch {
    x: DeviceBuffer,
    norm: DeviceBuffer,
    norm2: DeviceBuffer,
    q: DeviceBuffer,
    q_fused: Option<DeviceBuffer>,
    k: DeviceBuffer,
    v: DeviceBuffer,
    /// Post-head-norm Q, K, and optional V. Kept separate from the projection
    /// buffers so the batched norm can run without aliasing its input.
    q_normed: DeviceBuffer,
    k_normed: DeviceBuffer,
    v_normed: Option<DeviceBuffer>,
    attn_out: DeviceBuffer,
    /// Per-chunk partials of the split decode attention, reused by every layer.
    attn_splits: AttentionSplits,
    gate: DeviceBuffer,
    proj: DeviceBuffer,
    ffn_up: DeviceBuffer,
    ffn_gate: DeviceBuffer,
    ffn_act: DeviceBuffer,
    sc_proj: DeviceBuffer,
    sc_conv: DeviceBuffer,
    delta: Option<DeltaScratch>,
    streams: Option<StreamScratch>,
    qsa: Option<QsaScratch>,
    /// Gemma 4 per-layer inputs, `[layer_count * ple_hidden]` each.
    /// `ple_input` holds the per-layer inputs across the layer loop,
    /// `ple_proj` the projection output, `ple_tok` the token row, and
    /// `ple_slice` stages one layer's segment for the activation kernel.
    ple_input: Option<DeviceBuffer>,
    ple_proj: Option<DeviceBuffer>,
    ple_tok: Option<DeviceBuffer>,
    ple_slice: Option<DeviceBuffer>,
    logits: DeviceBuffer,
    /// Quantized activation for the fast cached-int8 path: one int8 block of
    /// 32 per weight block, plus one f32 scale per block.
    x_quant: DeviceBuffer,
    x_scale: DeviceBuffer,
    /// The activation-kernel output for the down projection. Apart from
    /// `x_quant` so a replayed FFN graph, whose first and second runs both see
    /// the norm's blocks, never finds them overwritten.
    act_quant: DeviceBuffer,
    act_scale: DeviceBuffer,
    /// BF16 activation staging sized to the widest matrix input across the
    /// model (`hidden`, `max_q_dim`, `max_ffn`, `ple_hidden`).
    bf16_act: DeviceBuffer,
    argmax_idx: DeviceBuffer,
    host_logits: Vec<f32>,
}

/// What was made resident, and why the loader accepted it.
#[derive(Clone, Copy, Debug)]
pub struct ResidencyReport {
    pub weight_tensors: usize,
    pub weight_bytes: usize,
    /// Positions the KV cache was allocated for.
    pub context: usize,
    /// The context asked for, when fitting lowered it to [`Self::context`].
    pub requested_context: Option<usize>,
    pub kv_bytes: usize,
    pub scratch_bytes: usize,
    /// Routed expert weights left in host memory (see
    /// [`DeviceOptions::host_routed_experts`]); not part of `total_needed`.
    pub host_weight_bytes: usize,
    /// Routed MoE layers whose experts are resident on the device.
    pub device_expert_layers: usize,
    /// Routed MoE layers whose experts remain in host memory.
    pub host_expert_layers: usize,
    pub total_needed: usize,
    /// Device memory the upload took, from the free-memory difference across
    /// weights, scratch and the cuBLAS handle. Compare with
    /// `weight_bytes + scratch_bytes`, which is what the plan counted.
    pub actual_resident_bytes: usize,
    pub free_before: usize,
    /// Free device memory once the KV cache is allocated.
    pub free_after: usize,
    pub total_vram: usize,
}

/// Maximum dimensions across layers of the supported model.
#[derive(Clone, Copy, Debug)]
struct Dims {
    hidden: usize,
    vocab: usize,
    max_ffn: usize,
    head_count: usize,
    max_q_dim: usize,
    max_fused_q_dim: usize,
    max_kv_stride: usize,
    max_delta_key_dim: usize,
    max_delta_value_dim: usize,
    max_delta_conv_dim: usize,
    max_delta_value_heads: usize,
    ple_hidden: usize,
    ple_layer_count: usize,
    max_gate_concat: usize,
    has_v_norm: bool,
    streams: usize,
    max_stream_rank: usize,
    max_ngram_embed: usize,
    max_qsa_heads: usize,
    max_qsa_head_dim: usize,
    max_qsa_keep: usize,
    max_qsa_selected_len: usize,
    max_qsa_blocks: usize,
    max_context: usize,
}

impl Dims {
    /// The per-layer input width a model declares, `0` without per-layer
    /// inputs.
    fn ple_total(&self) -> usize {
        self.ple_hidden * self.ple_layer_count
    }

    /// The widest activation any matrix or norm reads.
    fn max_activation(&self) -> usize {
        self.hidden
            .max(self.max_ffn)
            .max(self.max_q_dim)
            .max(self.max_delta_value_dim)
            .max(self.ple_total())
            .max(self.max_gate_concat)
            .max(self.streams * self.hidden)
            .max(self.max_stream_rank)
            .max(self.max_ngram_embed)
    }
}

/// A decoder resident on one CUDA device.
pub struct DeviceModel {
    /// Destroyed before `cuda` because fields drop in declaration order.
    graphs: GraphCache,
    blas: Blas,
    cuda: Cuda,
    layers: Vec<DeviceLayer>,
    /// `None` for short-conv layers and shared-KV consumer layers.
    kv: Vec<Option<DeviceKv>>,
    scratch: Scratch,
    /// Two-element device buffer holding `[token_id, pos]` for captured decode graphs.
    step_meta: DeviceBuffer,
    /// The embedding weight, kept for the per-token host row lookup.
    embedding: Weight,
    /// The table in its stored format when it is resident, so the decode token
    /// is gathered on the device instead of crossing the bus.
    resident_embedding: Option<Resident>,
    per_layer: Option<DevicePerLayerInputs>,
    looped: Option<Box<looped::DeviceLooped>>,
    mtp: Option<Box<mtp::DeviceInklingMtp>>,
    output: Resident,
    head_input: DeviceHeadInput,
    /// Holds the latest host embedding row until its queued copy completes.
    host_token_row: Vec<f32>,
    /// Holds the latest host per-layer embedding row when `per_layer` is set.
    host_ple_row: Vec<f32>,
    dims: Dims,
    unpadded_vocab_size: usize,
    rms_epsilon: f32,
    embedding_multiplier: f32,
    mu_p_scale: f32,
    residual_scale: f32,
    lm_head_multiplier: f32,
    final_logit_softcap: f32,
    attn_logit_softcap: f32,
    /// Cached-int8 decode kernel selected at load.
    int8_decode: Int8Decode,
    /// KV cache storage dtype selected at load.
    kv_type: DeviceKvType,
    pos: usize,
    checkpoints: Vec<DeviceCheckpoint>,
    residency: ResidencyReport,
    /// What the last [`DeviceModel::prefill`] call did.
    prefill_stats: PrefillStats,
    /// Test hook: run prefill attention through the per-row batch kernels
    /// instead of the tiled kernel, as the reference does when the tiled
    /// kernel is unavailable.
    untiled_prefill_attention: bool,
    /// Activation terms the prefill GEMM carries.
    mma_terms: MmaTerms,
    /// Test hook: rows one batched prefill pass allocates for, capped; 0 uses
    /// the whole prompt.
    prefill_batch_rows_cap: usize,
    /// Test hook: make the batch scratch allocation fail for real.
    inject_batch_alloc_failure: bool,
    /// The engine architecture string (`HFConfig` detection), for callers that
    /// pick a chat template without loading a CPU instance.
    arch: String,
    /// A failed [`DeviceModel::reset`] from the generator's infallible
    /// `reset`, returned by the next forward instead of being dropped.
    reset_error: Option<DeviceError>,
}

impl DeviceModel {
    /// Load `path`, plan residency, upload every weight once and allocate the
    /// KV cache and scratch buffers.
    pub fn load(
        cuda: Cuda,
        path: impl AsRef<Path>,
        options: &DeviceOptions,
    ) -> Result<Self, DeviceError> {
        let path = path.as_ref();
        let file = mcf::File::map(path).map_err(LoadError::from)?;
        Self::load_from_file(cuda, &file, &path.display().to_string(), options)
    }

    /// Load from an already-mapped [`mcf::File`] without reopening the path.
    pub fn load_from_file(
        cuda: Cuda,
        file: &mcf::File,
        label: &str,
        options: &DeviceOptions,
    ) -> Result<Self, DeviceError> {
        if options.max_context == 0 {
            return Err(unsupported("max_context must be greater than zero"));
        }
        let load_options = LoadOptions {
            // Device weights upload straight from the container mapping: neither
            // the CPU int8 quant cache nor the CPU 4-bit repack is read here.
            build_quant_cache: false,
            cache_q8: false,
            cache_type: match options.kv_type {
                DeviceKvType::F16 => KvDtype::F16,
                DeviceKvType::Q8 => KvDtype::Q8,
            },
            disable_swa: options.disable_swa,
            load_mtp: options.mtp,
        };
        let instance =
            loader::load_model_from_file(file, label, options.max_context, &load_options)?;
        Self::from_instance(cuda, instance, options)
    }

    fn from_instance(
        cuda: Cuda,
        mut instance: Instance,
        options: &DeviceOptions,
    ) -> Result<Self, DeviceError> {
        if options.max_context == 0 {
            return Err(unsupported("max_context must be greater than zero"));
        }
        let cuda = if options.profile {
            cuda.with_profiler()?
        } else {
            cuda
        };
        let graphs_enabled =
            graphs_env_enabled(std::env::var("MANTLE_CUDA_GRAPHS").ok().as_deref());
        let placement = options.effective_moe_placement();
        let loop_passes = looped::resolve_loop_passes(&instance, options.loop_passes)?;
        validate_supported(&instance, options.kv_type, placement, loop_passes)?;
        let is_looped = looped::is_block_residual_model(&instance);

        // MTP is strictly opt-in via `options.mtp`; never infer it from container contents.
        if !options.mtp {
            instance.inkling_mtp = None;
            instance.qwen4_mtp = None;
        }
        let mtp_draft_tokens = if options.mtp {
            let mtp_weights = match (
                instance.inkling_mtp.as_deref(),
                instance.qwen4_mtp.as_deref(),
            ) {
                (Some(w), _) => {
                    if !is_looped {
                        return Err(unsupported("this MTP head requires a looped decoder"));
                    }
                    w
                }
                (None, Some(_)) => {
                    return Err(unsupported(
                        "CUDA MTP decoding is not implemented for this model's MTP head",
                    ));
                }
                (None, None) => return Err(unsupported("this model has no MTP head")),
            };
            mtp::validate_mtp_weights(mtp_weights)?;
            let layers_n = instance.layers.len();
            let loop_layers = instance
                .config
                .loop_layer_end
                .min(layers_n)
                .saturating_sub(instance.config.loop_layer_start.min(layers_n));
            let total_visits = layers_n + loop_layers * loop_passes.saturating_sub(1);
            if let Some(&bad) = mtp_weights
                .config
                .target_layer_ids
                .iter()
                .find(|&&id| id > total_visits)
            {
                return Err(unsupported(format!(
                    "inkling mtp: target_layer_id {bad} exceeds executed visits {total_visits} for passes={loop_passes}"
                )));
            }
            let draft_tokens = mantle_engine::inkling_mtp::resolve_mtp_draft_tokens(
                mtp_weights.config.block_size,
                options.mtp_steps,
            )
            .map_err(unsupported)?;
            Some(draft_tokens)
        } else {
            None
        };
        let extra_ring = instance
            .inkling_mtp
            .as_deref()
            .map_or(0, |m| m.config.block_size);

        let (free_before, total_vram) = cuda.mem_info()?;
        let budget = options.vram_budget.unwrap_or(free_before);
        let requested = instance.max_context;
        let requested_kv = planned_kv_bytes(&instance, options.kv_type, requested, loop_passes)?;
        let requested_footprint =
            planned_kv_footprint(&instance, options.kv_type, requested, loop_passes)?;
        let floor_context = options.fit_context.map_or(requested, |f| f.min(requested));
        let floor_kv = planned_kv_bytes(&instance, options.kv_type, floor_context, loop_passes)?;
        // Scratch does not depend on the context, so only the KV cache moves
        // when the context is fitted.
        let mtp_verify_scratch = match instance.inkling_mtp.as_deref() {
            Some(mtp_w) => {
                let vcfg = looped::LoopedVerifyConfig {
                    tap_visit_ids: &mtp_w.config.target_layer_ids,
                    tap_cap: mtp::MTP_TAP_CAP,
                    max_verify_batch: mtp_w.config.block_size,
                };
                looped::planned_looped_verify_scratch_bytes(&instance, loop_passes, vcfg)
                    + mtp::planned_mtp_scratch_bytes(&mtp_w.config)
            }
            None => 0,
        };
        let scratch_bytes = scratch_bytes(&dims_of(&instance)?)?
            .checked_add(if is_looped {
                looped::LoopedScratch::planned_bytes(&instance)
            } else {
                0
            })
            .and_then(|v| v.checked_add(mtp_verify_scratch))
            .ok_or_else(|| shape("residency", "scratch size overflows usize"))?;
        let (moe_on_device, shared_on_device, router_on_device) = plan_all_moe_residency(
            &instance,
            placement,
            options.kv_type,
            loop_passes,
            budget,
            scratch_bytes,
            options.fit_context.is_some(),
            options.vram_budget.is_some(),
            floor_context,
            requested,
        )?;
        let planned_matrices =
            planned_weight_bytes_with(&instance, false, &moe_on_device, &shared_on_device)?;
        let (aux_bytes, aux_tensors) = planned_aux_bytes_with(
            &instance,
            &moe_on_device,
            &shared_on_device,
            &router_on_device,
            loop_passes,
        )?;
        let planned_weights = planned_matrices
            .checked_add(aux_bytes)
            .ok_or_else(|| shape("residency", "resident size overflows usize"))?;
        let fixed = planned_weights
            .checked_add(scratch_bytes)
            .ok_or_else(|| shape("residency", "allocation size overflows usize"))?;
        // The embedding table goes on the device when it is free (tied to the
        // output projection) or when it fits beside the smallest
        // context the caller accepts. Otherwise one row per token is decoded on
        // the host.
        let embedding_extra = if embedding_gatherable(&instance.embeddings) {
            planned_weight_bytes_with(&instance, true, &moe_on_device, &shared_on_device)?
                .saturating_sub(planned_matrices)
        } else {
            usize::MAX
        };
        let embed_kv_reserve = if options.vram_budget.is_some() {
            if options.fit_context.is_some() {
                floor_kv.saturating_add(FIT_HEADROOM)
            } else {
                floor_kv
            }
        } else if options.fit_context.is_some() {
            planned_kv_footprint(&instance, options.kv_type, floor_context, loop_passes)?
                .saturating_add(FIT_HEADROOM)
                .saturating_add(AUTO_MOE_DRIVER_OVERHEAD)
        } else {
            planned_kv_footprint(&instance, options.kv_type, floor_context, loop_passes)?
        };
        let device_embedding = embedding_extra == 0
            || (embedding_extra != usize::MAX
                && fixed
                    .saturating_add(embedding_extra)
                    .saturating_add(embed_kv_reserve)
                    <= budget);
        let (planned_weights, fixed) = if device_embedding {
            (
                planned_weights.saturating_add(embedding_extra),
                fixed.saturating_add(embedding_extra),
            )
        } else {
            (planned_weights, fixed)
        };
        let matrices_after_embed =
            planned_matrices.saturating_add(if device_embedding { embedding_extra } else { 0 });
        let markov_w1_extra = match instance.inkling_mtp.as_deref() {
            Some(mtp_w) if embedding_gatherable(&mtp_w.markov.markov_w1) => {
                planned_weight_bytes_inner(
                    &instance,
                    device_embedding,
                    true,
                    &moe_on_device,
                    &shared_on_device,
                )?
                .saturating_sub(matrices_after_embed)
            }
            _ => usize::MAX,
        };
        let device_markov_w1 = markov_w1_extra == 0
            || (markov_w1_extra != usize::MAX
                && fixed
                    .saturating_add(markov_w1_extra)
                    .saturating_add(embed_kv_reserve)
                    <= budget);
        let (planned_weights, fixed) = if device_markov_w1 {
            (
                planned_weights.saturating_add(markov_w1_extra),
                fixed.saturating_add(markov_w1_extra),
            )
        } else {
            (planned_weights, fixed)
        };
        let refuse = |free: usize, weights: usize| DeviceError::InsufficientVram {
            needed: weights
                .saturating_add(requested_kv)
                .saturating_add(scratch_bytes),
            free,
            weights,
            kv: requested_kv,
            scratch: scratch_bytes,
            context: requested,
        };
        // The plan only refuses early and cheaply, before anything is
        // uploaded: the smallest context the caller accepts must fit.
        if fixed.saturating_add(floor_kv) > budget {
            return Err(refuse(budget, planned_weights));
        }
        let mut dims = dims_of(&instance)?;

        // Everything that does not depend on the context goes first, so the
        // KV cache is sized from the memory that is really left.
        let blas = Blas::new(&cuda)?;
        let mut cache: WeightCache = HashMap::new();
        let mut v_ones_cache: HashMap<usize, Rc<DeviceBuffer>> = HashMap::new();
        let output = upload_weight(&cuda, &instance.output, &mut cache)?;
        let resident_embedding = if device_embedding {
            Some(upload_weight(&cuda, &instance.embeddings, &mut cache)?)
        } else {
            None
        };
        let head_input = match &instance.head_input {
            HeadInput::Norm(norm) => DeviceHeadInput::Norm(upload_values(&cuda, norm)?),
            HeadInput::Streams(mixer) => {
                DeviceHeadInput::Streams(Box::new(upload_mixer(&cuda, mixer, &mut cache)?))
            }
        };

        let per_layer = match &instance.gemma4_per_layer {
            Some(pl) => Some(DevicePerLayerInputs {
                embeddings: pl.embeddings.clone(),
                projection: upload_weight(&cuda, &pl.projection, &mut cache)?,
                projection_norm: upload_values(&cuda, &pl.projection_norm)?,
                hidden_size: pl.hidden_size,
                layer_count: pl.layer_count,
                embedding_scale: pl.embedding_scale,
                projection_scale: pl.projection_scale,
                input_scale: pl.input_scale,
            }),
            None => None,
        };

        let mut layers = Vec::with_capacity(instance.layers.len());
        for (index, layer) in instance.layers.iter().enumerate() {
            layers.push(upload_layer(
                &cuda,
                &instance,
                index,
                layer,
                moe_on_device[index],
                router_on_device[index],
                shared_on_device[index],
                &mut cache,
                &mut v_ones_cache,
            )?);
        }

        let scratch = Scratch::new(&cuda, &dims)?;
        let step_meta = cuda.alloc_i32(2)?;
        let verify_cfg = instance
            .inkling_mtp
            .as_deref()
            .map(|mtp_w| looped::LoopedVerifyConfig {
                tap_visit_ids: &mtp_w.config.target_layer_ids,
                tap_cap: mtp::MTP_TAP_CAP,
                max_verify_batch: mtp_w.config.block_size,
            });
        let looped_static = if is_looped {
            Some(looped::DeviceLooped::build_static(
                &cuda,
                &instance,
                loop_passes,
                verify_cfg,
            )?)
        } else {
            None
        };
        let mtp_static = match (instance.inkling_mtp.as_deref(), mtp_draft_tokens) {
            (Some(mtp_w), Some(draft_tokens)) => Some(mtp::MtpStatic::build(
                &cuda,
                mtp_w,
                draft_tokens,
                device_markov_w1,
                &mut cache,
            )?),
            _ => None,
        };

        let actual_aux_bytes = actual_aux_bytes(
            &head_input,
            per_layer.as_ref(),
            looped_static
                .as_ref()
                .map_or(0, looped::LoopedStatic::aux_byte_len)
                + mtp_static.as_ref().map_or(0, mtp::MtpStatic::aux_byte_len),
            &layers,
            &v_ones_cache,
        );
        debug_assert_eq!(aux_bytes, actual_aux_bytes);
        let weight_tensors = cache.len() + aux_tensors;
        let weight_bytes = cache
            .values()
            .map(|buffers| {
                buffers.primary.byte_len()
                    + buffers.scales.as_ref().map_or(0, |b| b.byte_len())
                    + buffers.sub_scales.as_ref().map_or(0, |b| b.byte_len())
            })
            .sum::<usize>()
            + actual_aux_bytes;
        let actual_scratch_bytes = scratch.byte_len()
            + step_meta.byte_len()
            + looped_static
                .as_ref()
                .map_or(0, looped::LoopedStatic::scratch_byte_len)
            + mtp_static
                .as_ref()
                .map_or(0, mtp::MtpStatic::scratch_byte_len);
        debug_assert_eq!(scratch_bytes, actual_scratch_bytes);

        // The measured difference carries what the plan cannot see: the
        // cuBLAS handle and allocator granularity.
        let (free_now, _) = cuda.mem_info()?;
        let actual_resident_bytes = free_before.saturating_sub(free_now);
        // The budget caps the plan. The device is held to what it reports now.
        let planned_room = budget.saturating_sub(fixed);
        let planned_cost = |context: usize| {
            planned_kv_bytes(&instance, options.kv_type, context, loop_passes).ok()
        };
        let measured_cost = |context: usize| {
            planned_kv_footprint(&instance, options.kv_type, context, loop_passes).ok()
        };
        let mut requested_context = None;
        let context = if let Some(floor) = options.fit_context {
            // The budget caps the plan; the device is held to the allocator's
            // footprint of what it reports free now.
            let by_budget = largest_context_within(
                requested,
                planned_room.saturating_sub(FIT_HEADROOM),
                planned_cost,
            );
            let by_device = largest_context_within(
                requested,
                free_now.saturating_sub(FIT_HEADROOM),
                measured_cost,
            );
            let fitted = by_budget
                .zip(by_device)
                .map(|(budgeted, measured)| budgeted.min(measured))
                .filter(|&context| context >= floor.min(requested));
            let Some(context) = fitted else {
                return Err(refuse(
                    budget.min(actual_resident_bytes.saturating_add(free_now)),
                    planned_weights.max(actual_resident_bytes.saturating_sub(scratch_bytes)),
                ));
            };
            if context < requested {
                requested_context = Some(requested);
            }
            context
        } else {
            if requested_kv > planned_room || requested_footprint > free_now {
                return Err(refuse(
                    budget.min(actual_resident_bytes.saturating_add(free_now)),
                    planned_weights.max(actual_resident_bytes.saturating_sub(scratch_bytes)),
                ));
            }
            requested
        };
        instance.max_context = context;
        dims.max_context = context;
        let kv_bytes = planned_kv_bytes(&instance, options.kv_type, context, loop_passes)?;
        let total_needed = fixed
            .checked_add(kv_bytes)
            .ok_or_else(|| shape("residency", "allocation size overflows usize"))?;

        let (kv, looped_state) = match looped_static {
            Some(state) => {
                let state =
                    state.with_kv(&cuda, &instance, context, options.kv_type, extra_ring)?;
                (
                    (0..instance.layers.len()).map(|_| None).collect(),
                    Some(Box::new(state)),
                )
            }
            None => {
                let mut kv = Vec::with_capacity(instance.layers.len());
                for layer in &instance.layers {
                    kv.push(allocate_kv(
                        &cuda,
                        layer,
                        context,
                        options.kv_type,
                        false,
                        0,
                    )?);
                }
                (kv, None)
            }
        };
        let mtp_state = match mtp_static {
            Some(state) => Some(Box::new(state.with_kv(&cuda, context)?)),
            None => None,
        };
        let actual_kv_bytes: usize = match &looped_state {
            Some(state) => state.kv_byte_len(),
            None => kv.iter().flatten().map(DeviceKv::byte_len).sum(),
        } + mtp_state
            .as_deref()
            .map_or(0, mtp::DeviceInklingMtp::kv_byte_len);
        debug_assert_eq!(kv_bytes, actual_kv_bytes);
        debug_assert_eq!(total_needed, weight_bytes + kv_bytes + scratch_bytes);
        let (free_after, _) = cuda.mem_info()?;

        let config = &instance.config;
        let embedding = instance.embeddings.clone();
        let host_ple_row = per_layer
            .as_ref()
            .map_or_else(Vec::new, |pl| vec![0.0; pl.total_size()]);
        let mut device_expert_layers = 0usize;
        let mut host_expert_layers = 0usize;
        let mut host_weight_bytes = 0usize;
        for (index, layer) in instance.layers.iter().enumerate() {
            if layer.moe.is_some() {
                match &layers[index].ffn {
                    DeviceFfn::DeviceRouted(_) => device_expert_layers += 1,
                    DeviceFfn::HostRouted(host) => {
                        host_expert_layers += 1;
                        host_weight_bytes += host.block.weight_bytes();
                    }
                    DeviceFfn::Dense(_) => {}
                }
            }
        }
        Ok(Self {
            // A profile run replays no graphs: a captured FFN is one launch, so
            // its inner phases would be invisible in the table.
            graphs: GraphCache::new(
                options.graph_replay
                    && graphs_enabled
                    && !options.profile
                    && !mantle_engine::profile::enabled(),
            ),
            blas,
            cuda,
            layers,
            kv,
            scratch,
            step_meta,
            embedding,
            resident_embedding,
            per_layer,
            looped: looped_state,
            mtp: mtp_state,
            output,
            head_input,
            host_token_row: vec![0.0; dims.hidden],
            host_ple_row,
            unpadded_vocab_size: config.unpadded_vocab_size,
            dims,
            rms_epsilon: instance.rms_epsilon,
            embedding_multiplier: config.embedding_multiplier,
            mu_p_scale: instance.mu_p_scale,
            residual_scale: if config.residual_scale == 0.0 {
                1.0
            } else {
                config.residual_scale
            },
            lm_head_multiplier: config.lm_head_multiplier,
            final_logit_softcap: config.final_logit_softcap,
            attn_logit_softcap: config.attn_logit_softcap,
            int8_decode: options.int8_decode,
            kv_type: options.kv_type,
            pos: 0,
            checkpoints: Vec::new(),
            prefill_stats: PrefillStats::default(),
            untiled_prefill_attention: false,
            mma_terms: options.mma_terms,
            prefill_batch_rows_cap: 0,
            inject_batch_alloc_failure: false,
            arch: config.arch.clone(),
            reset_error: None,
            residency: ResidencyReport {
                weight_tensors,
                weight_bytes,
                context: dims.max_context,
                requested_context,
                kv_bytes,
                scratch_bytes,
                host_weight_bytes,
                device_expert_layers,
                host_expert_layers,
                total_needed,
                actual_resident_bytes,
                free_before,
                free_after,
                total_vram,
            },
        })
    }

    fn output_vocab_len(&self) -> usize {
        if self.unpadded_vocab_size > 0 && self.unpadded_vocab_size < self.dims.vocab {
            self.unpadded_vocab_size
        } else {
            self.dims.vocab
        }
    }

    /// Vocabulary size of the resident model (trimmed when `unpadded_vocab_size` is set).
    pub fn vocab_size(&self) -> usize {
        self.output_vocab_len()
    }

    /// Hidden width of the resident model.
    pub fn hidden_size(&self) -> usize {
        self.dims.hidden
    }

    /// Positions the KV cache was allocated for.
    pub fn max_context(&self) -> usize {
        self.dims.max_context
    }

    /// Current position; the number of tokens forwarded since the last reset.
    pub fn position(&self) -> usize {
        self.pos
    }

    /// The residency decision made at load.
    pub fn residency(&self) -> &ResidencyReport {
        &self.residency
    }

    /// Current device memory `(used_bytes, total_bytes)` from `cudaMemGetInfo`.
    pub fn vram_usage(&self) -> Result<(usize, usize), CudaError> {
        let (free, total) = self.cuda.mem_info()?;
        Ok((total.saturating_sub(free), total))
    }

    /// The architecture the engine detected for this container.
    pub fn arch(&self) -> &str {
        &self.arch
    }

    /// KV cache storage dtype selected at load.
    pub fn kv_type(&self) -> DeviceKvType {
        self.kv_type
    }

    /// Direct launches, graph launches and replay fallback reasons so far.
    pub fn graph_stats(&self) -> &GraphStats {
        &self.graphs.stats
    }

    /// Decoder layers the model runs.
    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// A handle to the per-operation table, when the model was loaded with
    /// [`DeviceOptions::profile`].
    pub fn profile_handle(&self) -> Option<crate::ProfileHandle> {
        self.cuda.profile_handle()
    }

    /// Clear the position and the recurrent states (short-conv and DeltaNet).
    /// KV rows are not zeroed: attention only reads positions that were written
    /// at or before the current one.
    pub fn reset(&mut self) -> Result<(), DeviceError> {
        self.pos = 0;
        self.checkpoints.clear();
        for layer in &mut self.layers {
            if let Some(conv) = &mut layer.short_conv {
                scale_f32_in_place(&self.cuda, &mut conv.state, 0.0)?;
            }
            if let Some(dn) = &mut layer.delta_net {
                scale_f32_in_place(&self.cuda, &mut dn.conv_state, 0.0)?;
                scale_f32_in_place(&self.cuda, &mut dn.recurrent_state, 0.0)?;
            }
            if let Some(ngram) = &mut layer.ngram_embed {
                ngram.reset(&self.cuda)?;
            }
        }
        if let Some(looped) = &mut self.looped {
            looped.reset(&self.cuda)?;
        }
        if let Some(mtp) = &mut self.mtp {
            mtp.reset(&self.cuda)?;
        }
        for cache in self.kv.iter_mut().flatten() {
            if let Some(tail) = &mut cache.qsa_tail {
                scale_f32_in_place(&self.cuda, tail, 0.0)?;
            }
        }
        Ok(())
    }

    fn has_non_kv_state(&self) -> bool {
        self.looped.is_some()
            || self.mtp.is_some()
            || self.layers.iter().any(|l| {
                l.short_conv.is_some()
                    || l.delta_net.is_some()
                    || l.ngram_embed.is_some()
                    || l.attention
                        .as_ref()
                        .is_some_and(|a| a.qsa_indexer.is_some())
            })
    }

    fn has_wrapped_cache(&self) -> bool {
        self.kv
            .iter()
            .flatten()
            .any(|c| c.ring && self.pos > c.cache_len)
            || self
                .looped
                .as_deref()
                .is_some_and(|l| l.kv_would_overflow_ring(&self.layers, self.pos))
    }

    /// True when the model holds recurrent, QSA, looped, MTP, or ring-KV state
    /// that needs a turn-boundary checkpoint to rewind across edits or thinking tags.
    pub fn needs_checkpoint(&self) -> bool {
        self.has_non_kv_state()
            || self.kv.iter().flatten().any(|c| c.ring)
            || self
                .looped
                .as_deref()
                .is_some_and(looped::DeviceLooped::has_ring_kv)
    }

    /// Snapshots mutable device recurrent, QSA-tail, looped, MTP, and ring-KV
    /// state into host RAM at the current position.
    pub fn checkpoint(&mut self) -> Result<(), DeviceError> {
        let mut short_conv = Vec::new();
        let mut delta_net = Vec::new();
        let mut ngram_embed = Vec::new();
        for (i, layer) in self.layers.iter().enumerate() {
            if let Some(conv) = &layer.short_conv {
                short_conv.push((i, conv.state.snapshot_bytes_async(&self.cuda)?));
            }
            if let Some(dn) = &layer.delta_net {
                delta_net.push((
                    i,
                    dn.conv_state.snapshot_bytes_async(&self.cuda)?,
                    dn.recurrent_state.snapshot_bytes_async(&self.cuda)?,
                ));
            }
            if let Some(ngram) = &layer.ngram_embed {
                ngram_embed.push((
                    i,
                    ngram.inner.history.clone(),
                    ngram.conv_state.snapshot_bytes_async(&self.cuda)?,
                ));
            }
        }
        let mut qsa_tail = Vec::new();
        let mut ring_kv = Vec::new();
        for (i, cache) in self.kv.iter().enumerate() {
            let Some(cache) = cache else { continue };
            if let Some(tail) = &cache.qsa_tail {
                qsa_tail.push((i, tail.snapshot_bytes_async(&self.cuda)?));
            }
            if cache.ring {
                ring_kv.push((
                    i,
                    DeviceKvSnapshot::capture_async(&cache.storage, &self.cuda)?,
                ));
            }
        }
        let looped = self
            .looped
            .as_deref()
            .map(|l| l.checkpoint_async(&self.cuda))
            .transpose()?;
        let mtp = self
            .mtp
            .as_deref()
            .map(|m| m.checkpoint_async(&self.cuda))
            .transpose()?;
        self.cuda.synchronize()?;

        let pos = self.pos;
        self.checkpoints.retain(|c| c.pos < pos);
        self.checkpoints.push(DeviceCheckpoint {
            pos,
            short_conv,
            delta_net,
            ngram_embed,
            qsa_tail,
            ring_kv,
            looped,
            mtp,
        });
        while self.checkpoints.len() > MAX_DEVICE_CHECKPOINTS {
            self.checkpoints.remove(0);
        }
        Ok(())
    }

    fn restore_checkpoint(&mut self, idx: usize) -> Result<usize, DeviceError> {
        let ckpt = &self.checkpoints[idx];
        for (i, state) in &ckpt.short_conv {
            if let Some(conv) = &mut self.layers[*i].short_conv {
                conv.state.upload_bytes_at(&self.cuda, 0, state)?;
            }
        }
        for (i, conv_state, rec_state) in &ckpt.delta_net {
            if let Some(dn) = &mut self.layers[*i].delta_net {
                dn.conv_state.upload_bytes_at(&self.cuda, 0, conv_state)?;
                dn.recurrent_state
                    .upload_bytes_at(&self.cuda, 0, rec_state)?;
            }
        }
        for (i, history, conv_state) in &ckpt.ngram_embed {
            if let Some(ngram) = &mut self.layers[*i].ngram_embed {
                ngram.inner.history.copy_from_slice(history);
                ngram
                    .conv_state
                    .upload_bytes_at(&self.cuda, 0, conv_state)?;
            }
        }
        for (i, tail) in &ckpt.qsa_tail {
            if let Some(cache) = &mut self.kv[*i]
                && let Some(dst) = &mut cache.qsa_tail
            {
                dst.upload_bytes_at(&self.cuda, 0, tail)?;
            }
        }
        for (i, snap) in &ckpt.ring_kv {
            if let Some(cache) = &mut self.kv[*i] {
                snap.restore_async(&mut cache.storage, &self.cuda)?;
            }
        }
        if let (Some(looped), Some(saved)) = (&mut self.looped, &ckpt.looped) {
            looped.restore_checkpoint_async(&self.cuda, saved)?;
        }
        if let (Some(mtp), Some(saved)) = (&mut self.mtp, &ckpt.mtp) {
            mtp.restore_checkpoint_async(&self.cuda, saved)?;
        }
        self.cuda.synchronize()?;

        let pos = ckpt.pos;
        self.pos = pos;
        self.checkpoints.truncate(idx + 1);
        Ok(pos)
    }

    /// Moves back to `pos` when the KV rows before it are still intact.
    ///
    /// Checkpoints past `pos` belong to the abandoned continuation. Keeping
    /// them would let a later rewind, once a ring cache has wrapped, restore
    /// ring KV from that continuation instead of the current one.
    fn rewind_kv_only(&mut self, pos: usize) {
        self.pos = pos;
        self.checkpoints.retain(|c| c.pos <= pos);
    }

    /// Rewinds to the highest valid state at or before `pos`, restoring a saved
    /// checkpoint when recurrent, QSA, looped, MTP, or wrapped ring-KV state
    /// prevents arbitrary-position rewind.
    pub fn rewind_to(&mut self, pos: usize) -> Option<usize> {
        if pos > self.pos {
            return None;
        }
        if !self.has_non_kv_state() && !self.has_wrapped_cache() {
            self.rewind_kv_only(pos);
            return Some(pos);
        }
        let idx = self.checkpoints.iter().rposition(|c| c.pos <= pos)?;
        match self.restore_checkpoint(idx) {
            Ok(restored) => Some(restored),
            Err(err) => {
                self.reset_error = Some(err);
                None
            }
        }
    }

    /// Move back to `pos`, keeping the KV rows before it; the rows after are
    /// overwritten as new positions arrive. Returns `true` when non-recurrent
    /// and unwrapped, or when an exact checkpoint exists at `pos`.
    pub fn rewind(&mut self, pos: usize) -> bool {
        if pos > self.pos {
            return false;
        }
        if !self.has_non_kv_state() && !self.has_wrapped_cache() {
            self.rewind_kv_only(pos);
            return true;
        }
        let Some(idx) = self.checkpoints.iter().rposition(|c| c.pos == pos) else {
            return false;
        };
        match self.restore_checkpoint(idx) {
            Ok(_) => true,
            Err(err) => {
                self.reset_error = Some(err);
                false
            }
        }
    }

    /// Run one token and return its logits.
    pub fn forward_token(&mut self, token: u32) -> Result<Vec<f32>, DeviceError> {
        let _stage = StageGuard::new(&self.cuda, Stage::Decode, 1);
        let start_pos = self.pos;
        self.run_token_step(token, false, None)?;
        self.inject_mtp_taps_if_active(start_pos, 1)?;
        self.scratch
            .logits
            .download(&self.cuda, &mut self.scratch.host_logits)?;
        Ok(self.scratch.host_logits[..self.output_vocab_len()].to_vec())
    }

    /// Run one token and return only the greedy token id, using the device
    /// argmax so the logits vector never crosses the bus.
    pub fn forward_token_argmax(&mut self, token: u32) -> Result<u32, DeviceError> {
        let _stage = StageGuard::new(&self.cuda, Stage::Decode, 1);
        let start_pos = self.pos;
        self.run_token_step(token, true, None)?;
        self.inject_mtp_taps_if_active(start_pos, 1)?;
        let mut index = [0i32; 1];
        self.scratch
            .argmax_idx
            .download_i32(&self.cuda, &mut index)?;
        Ok(index[0].max(0) as u32)
    }

    fn has_host_routed_layers(&self) -> bool {
        self.layers
            .iter()
            .any(|layer| matches!(layer.ffn, DeviceFfn::HostRouted(_)))
    }

    fn any_qsa_sparse(&self, pos: usize) -> bool {
        self.layers
            .iter()
            .any(|layer| layer_is_qsa_sparse(layer, pos))
    }

    fn any_kv_would_overflow_ring(&self, pos: usize) -> bool {
        if let Some(looped) = self.looped.as_deref() {
            return looped.kv_would_overflow_ring(&self.layers, pos);
        }
        self.layers
            .iter()
            .any(|layer| attention_would_overflow_ring(layer, &self.kv, pos))
    }

    fn can_graph_whole_token(&self, pos: usize) -> bool {
        self.graphs.token_enabled
            && self.cuda.profile_handle().is_none()
            && !mantle_engine::profile::enabled()
            && !self.has_host_routed_layers()
            && !self.any_qsa_sparse(pos)
            && !self.any_kv_would_overflow_ring(pos)
    }

    fn token_graph_key(
        &self,
        pos: usize,
        include_embed: bool,
        include_argmax: bool,
    ) -> TokenGraphKey {
        TokenGraphKey {
            mode: self.int8_decode,
            include_embed,
            include_argmax,
            mtp_taps: self
                .looped
                .as_deref()
                .is_some_and(looped::DeviceLooped::has_taps),
            chunk_counts: attention_chunk_counts(&self.layers, pos, self.cuda.sm_count()),
        }
    }

    fn run_token_step(
        &mut self,
        token: u32,
        include_argmax: bool,
        taps: Option<&mut Vec<Vec<f32>>>,
    ) -> Result<(), DeviceError> {
        if token as usize >= self.dims.vocab {
            return Err(DeviceError::TokenOutOfRange {
                token,
                vocab: self.dims.vocab,
            });
        }
        let pos = self.pos;
        if pos >= self.dims.max_context {
            return Err(DeviceError::ContextExceeded {
                pos,
                max: self.dims.max_context,
            });
        }

        if taps.is_none() && self.can_graph_whole_token(pos) {
            let include_embed = self.resident_embedding.is_some() && self.per_layer.is_none();
            let tok_i32 = i32::try_from(token)
                .map_err(|_| shape("step_meta", format!("token {token} exceeds i32")))?;
            let pos_i32 = i32::try_from(pos)
                .map_err(|_| shape("step_meta", format!("pos {pos} exceeds i32")))?;
            self.step_meta
                .upload_i32_async(&self.cuda, &[tok_i32, pos_i32])?;

            if !include_embed {
                self.embed_token(token)?;
                self.load_per_layer_inputs(token)?;
            }
            let is_stream = self.head_input.streams().is_some();
            if is_stream {
                prepare_ngram_rows(&self.cuda, &mut self.layers, token)?;
            }

            let key = self.token_graph_key(pos, include_embed, include_argmax);
            let output_vocab_len = self.output_vocab_len();
            let embedding_multiplier = if self.embedding_multiplier == 0.0 {
                1.0
            } else {
                self.embedding_multiplier
            };
            let DeviceModel {
                graphs,
                blas,
                cuda,
                layers,
                kv,
                scratch,
                step_meta,
                resident_embedding,
                per_layer,
                looped,
                output,
                head_input,
                dims,
                rms_epsilon,
                residual_scale,
                lm_head_multiplier,
                final_logit_softcap,
                attn_logit_softcap,
                int8_decode,
                mu_p_scale,
                ..
            } = self;

            graphs.run_token(cuda, key, |cuda| {
                if include_embed {
                    let table = resident_embedding
                        .as_ref()
                        .expect("include_embed requires resident_embedding");
                    gather_embedding_row_dev(
                        cuda,
                        table,
                        step_meta,
                        &mut scratch.x,
                        embedding_multiplier,
                        *mu_p_scale,
                    )?;
                }
                if let Some(looped) = looped.as_deref_mut() {
                    let output_norm = head_input.norm().ok_or_else(|| {
                        shape("output_norm", "looped model requires a single output norm")
                    })?;
                    looped::run_looped_core_layers(
                        cuda,
                        blas,
                        layers,
                        scratch,
                        output,
                        output_norm,
                        looped,
                        dims.hidden,
                        *rms_epsilon,
                        *lm_head_multiplier,
                        *final_logit_softcap,
                        *attn_logit_softcap,
                        *int8_decode,
                        pos,
                        Some(step_meta),
                        None,
                        None,
                    )?;
                } else {
                    run_decoder_layers_inner(
                        cuda,
                        blas,
                        layers,
                        kv,
                        scratch,
                        step_meta,
                        per_layer.as_ref(),
                        output,
                        head_input,
                        token,
                        pos,
                        0,
                        dims,
                        *rms_epsilon,
                        *residual_scale,
                        *lm_head_multiplier,
                        *final_logit_softcap,
                        *attn_logit_softcap,
                        *int8_decode,
                        Some(step_meta),
                        None,
                        is_stream,
                        None,
                    )?;
                }
                if include_argmax {
                    argmax_into_n(
                        cuda,
                        &scratch.logits,
                        output_vocab_len,
                        &mut scratch.argmax_idx,
                    )?;
                }
                Ok(())
            })?;

            self.pos += 1;
            if let Some(looped) = self.looped.as_deref_mut() {
                looped.finish_decode_step();
            }
            return Ok(());
        }

        self.run_core(token, taps)?;
        if include_argmax {
            argmax_into_n(
                &self.cuda,
                &self.scratch.logits,
                self.output_vocab_len(),
                &mut self.scratch.argmax_idx,
            )?;
        }
        Ok(())
    }

    /// Toggle MTP speculative decoding at runtime (no-op if not loaded with `mtp`).
    pub fn set_mtp_enabled(&mut self, enabled: bool) {
        if let Some(mtp) = self.mtp.as_deref_mut() {
            mtp.set_enabled(enabled);
        }
    }

    /// Draft tokens per speculative round when MTP is loaded, or `None`.
    pub fn mtp_draft_tokens(&self) -> Option<usize> {
        self.mtp.as_deref().map(mtp::DeviceInklingMtp::draft_tokens)
    }

    pub(super) fn inject_mtp_taps_if_active(
        &mut self,
        start_pos: usize,
        n: usize,
    ) -> Result<(), DeviceError> {
        let (Some(mtp), Some(looped)) = (self.mtp.as_deref_mut(), self.looped.as_deref()) else {
            return Ok(());
        };
        if !mtp.is_enabled() || n == 0 {
            return Ok(());
        }
        let Some((taps_buf, tap_cap, tap_rows)) = looped.taps_buf() else {
            return Ok(());
        };
        if tap_rows < n {
            return Err(shape(
                "mtp inject",
                format!("target captured {tap_rows} tap rows, need {n}"),
            ));
        }
        mtp.inject_from_taps(
            &self.cuda,
            &self.blas,
            self.mma_terms,
            taps_buf,
            tap_cap,
            start_pos,
            n,
        )
    }

    /// `forward_token` plus the residual stream after the embedding and after
    /// every decoder layer.
    ///
    /// The tap reads are blocking downloads, one per layer, so this is a
    /// diagnostic path only.
    pub fn forward_token_with_taps(
        &mut self,
        token: u32,
    ) -> Result<(Vec<f32>, Vec<Vec<f32>>), DeviceError> {
        let _stage = StageGuard::new(&self.cuda, Stage::Decode, 1);
        let mut taps = Vec::new();
        self.run_core(token, Some(&mut taps))?;
        self.scratch
            .logits
            .download(&self.cuda, &mut self.scratch.host_logits)?;
        Ok((
            self.scratch.host_logits[..self.output_vocab_len()].to_vec(),
            taps,
        ))
    }

    /// Copies rows `[0, rows)` of `layer`'s f16 K/V cache to the host.
    ///
    /// Diagnostic only; used by tests to inspect the device KV cache.
    /// Returns [`DeviceError::Unsupported`] when the cache uses Q8 storage.
    pub fn kv_snapshot(
        &self,
        layer: usize,
        rows: usize,
    ) -> Result<(Vec<u16>, Vec<u16>), DeviceError> {
        let cache = self
            .kv
            .get(layer)
            .and_then(Option::as_ref)
            .ok_or_else(|| shape("kv snapshot", format!("layer {layer} has no KV cache")))?;
        let DeviceKvStorage::F16 {
            k: cache_k,
            v: cache_v,
        } = &cache.storage
        else {
            return Err(unsupported(format!(
                "layer {layer}: f16 KV snapshot is not available for Q8 KV cache"
            )));
        };
        if rows > cache.cache_len {
            return Err(shape(
                "kv snapshot",
                format!("{rows} rows requested, cache holds {}", cache.cache_len),
            ));
        }
        let mut k = vec![0u16; cache_k.len()];
        let mut v = vec![0u16; cache_v.len()];
        cache_k.download_u16(&self.cuda, &mut k)?;
        cache_v.download_u16(&self.cuda, &mut v)?;
        let end = rows * cache.kv_stride;
        k.truncate(end);
        v.truncate(end);
        Ok((k, v))
    }

    /// Produce one embedding row on the host and queue it into `scratch.x`.
    fn load_embedding_row(&mut self, token: u32) -> Result<(), DeviceError> {
        let _span = span!(
            &self.cuda,
            Op::Embed,
            Cost::traffic(0),
            "embed [1x{}]",
            self.dims.hidden
        );
        let mut row = std::mem::take(&mut self.host_token_row);
        // Queued on the stream; the next synchronisation is the sampling
        // boundary, by which point the copy has executed.
        let result = host_embedding_row(&self.embedding, token, &mut row).and_then(|()| {
            self.scratch
                .x
                .upload_f32_at(&self.cuda, 0, &row)
                .map_err(DeviceError::from)
        });
        self.host_token_row = row;
        result
    }

    /// Compute Gemma 4 per-layer inputs: project the scaled embedding into the
    /// per-layer input space, add the per-layer token embedding, and scale.
    ///
    /// The per-layer embedding table stays on the host and is decoded one row
    /// per token, so its `[vocab, layers * hidden]` bytes never become device
    /// resident.
    fn load_per_layer_inputs(&mut self, token: u32) -> Result<(), DeviceError> {
        let Some(per_layer) = &self.per_layer else {
            return Ok(());
        };
        let total = per_layer.total_size();
        let width = per_layer.hidden_size;
        let rows = per_layer.layer_count;
        let projection = &per_layer.projection;
        let projection_norm = &per_layer.projection_norm;
        let embedding = &per_layer.embeddings;
        let _span = span!(
            &self.cuda,
            Op::PerLayerInputs,
            cost::matvec(projection).plus(Cost::traffic(total * 4 * 4)),
            "per_layer_inputs [1 row]"
        );
        let (embedding_scale, projection_scale, input_scale) = (
            per_layer.embedding_scale,
            per_layer.projection_scale,
            per_layer.input_scale,
        );
        let (Some(ple_proj), Some(ple_input), Some(ple_tok)) = (
            &mut self.scratch.ple_proj,
            &mut self.scratch.ple_input,
            &mut self.scratch.ple_tok,
        ) else {
            return Ok(());
        };
        projection.matvec(
            &self.cuda,
            &self.blas,
            ple_proj,
            &self.scratch.x,
            &mut self.scratch.bf16_act,
        )?;
        let mut row = std::mem::take(&mut self.host_ple_row);
        let result = host_embedding_row(embedding, token, &mut row).and_then(|()| {
            if embedding_scale != 1.0 {
                for value in &mut row {
                    *value *= embedding_scale;
                }
            }
            ple_tok.upload_f32_at(&self.cuda, 0, &row)?;
            if projection_scale != 1.0 {
                scale_f32_in_place_n(&self.cuda, ple_proj, projection_scale, total)?;
            }
            rmsnorm_rows(
                &self.cuda,
                ple_input,
                ple_proj,
                projection_norm,
                self.rms_epsilon,
                width,
                rows,
            )?;
            add_vectors_n(&self.cuda, ple_input, ple_tok, total)?;
            if input_scale != 1.0 {
                scale_f32_in_place_n(&self.cuda, ple_input, input_scale, total)?;
            }
            Ok(())
        });
        self.host_ple_row = row;
        result
    }

    fn run_core(
        &mut self,
        token: u32,
        taps: Option<&mut Vec<Vec<f32>>>,
    ) -> Result<(), DeviceError> {
        if token as usize >= self.dims.vocab {
            return Err(DeviceError::TokenOutOfRange {
                token,
                vocab: self.dims.vocab,
            });
        }
        let pos = self.pos;
        if pos >= self.dims.max_context {
            return Err(DeviceError::ContextExceeded {
                pos,
                max: self.dims.max_context,
            });
        }

        self.embed_token(token)?;
        if self.looped.is_some() {
            return self.run_looped_core(taps);
        }
        self.load_per_layer_inputs(token)?;
        self.run_decoder_layers(token, 0, taps)
    }

    /// Loads `token`'s scaled embedding into the residual stream.
    fn embed_token(&mut self, token: u32) -> Result<(), DeviceError> {
        // `0` and `1` both mean "unscaled" for the embedding multiplier.
        let embedding_multiplier = if self.embedding_multiplier == 0.0 {
            1.0
        } else {
            self.embedding_multiplier
        };
        if let Some(table) = &self.resident_embedding {
            let _span = span!(
                &self.cuda,
                Op::Embed,
                cost::embed_gather(table),
                "embed [1x{}]",
                self.dims.hidden
            );
            return gather_embedding_row(
                &self.cuda,
                table,
                token as usize,
                &mut self.scratch.x,
                embedding_multiplier,
                self.mu_p_scale,
            );
        }
        self.load_embedding_row(token)?;
        if embedding_multiplier != 1.0 {
            scale_f32_in_place(&self.cuda, &mut self.scratch.x, embedding_multiplier)?;
        }
        if self.mu_p_scale != 1.0 {
            scale_f32_in_place(&self.cuda, &mut self.scratch.x, self.mu_p_scale)?;
        }
        Ok(())
    }

    /// Layers `first..` over the residual in `scratch.x` at the current
    /// position, then the output head, then the position advance. `first > 0`
    /// resumes a token whose earlier layers ran elsewhere.
    fn run_decoder_layers(
        &mut self,
        token: u32,
        first: usize,
        taps: Option<&mut Vec<Vec<f32>>>,
    ) -> Result<(), DeviceError> {
        let pos = self.pos;

        let DeviceModel {
            graphs,
            blas,
            cuda,
            layers,
            kv,
            scratch,
            step_meta,
            embedding: _,
            resident_embedding: _,
            head_input,
            host_token_row: _,
            per_layer,
            output,
            dims,
            rms_epsilon,
            residual_scale,
            lm_head_multiplier,
            final_logit_softcap,
            attn_logit_softcap,
            int8_decode,
            pos: model_pos,
            ..
        } = self;

        run_decoder_layers_inner(
            cuda,
            blas,
            layers,
            kv,
            scratch,
            step_meta,
            per_layer.as_ref(),
            output,
            head_input,
            token,
            pos,
            first,
            dims,
            *rms_epsilon,
            *residual_scale,
            *lm_head_multiplier,
            *final_logit_softcap,
            *attn_logit_softcap,
            *int8_decode,
            None,
            Some(graphs),
            false,
            taps,
        )?;
        *model_pos += 1;
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn run_decoder_layers_inner(
    cuda: &Cuda,
    blas: &Blas,
    layers: &mut [DeviceLayer],
    kv: &mut [Option<DeviceKv>],
    scratch: &mut Scratch,
    step_meta: &DeviceBuffer,
    per_layer: Option<&DevicePerLayerInputs>,
    output: &Resident,
    head_input: &DeviceHeadInput,
    token: u32,
    pos: usize,
    first: usize,
    dims: &Dims,
    rms_epsilon: f32,
    residual_scale: f32,
    lm_head_multiplier: f32,
    final_logit_softcap: f32,
    attn_logit_softcap: f32,
    int8_decode: Int8Decode,
    dev_meta: Option<&DeviceBuffer>,
    mut graphs: Option<&mut GraphCache>,
    prepared_ngram: bool,
    mut taps: Option<&mut Vec<Vec<f32>>>,
) -> Result<(), DeviceError> {
    if let Some(head_mixer) = head_input.streams() {
        return run_stream_decoder_layers_inner(
            cuda,
            blas,
            layers,
            kv,
            scratch,
            step_meta,
            head_mixer,
            output,
            token,
            pos,
            dims.hidden,
            dims.vocab,
            rms_epsilon,
            lm_head_multiplier,
            final_logit_softcap,
            attn_logit_softcap,
            int8_decode,
            dev_meta,
            graphs,
            prepared_ngram,
            taps,
        );
    }
    let output_norm = head_input
        .norm()
        .ok_or_else(|| shape("output_norm", "missing output norm"))?;

    if let Some(taps) = taps.as_deref_mut() {
        let mut row = vec![0.0; dims.hidden];
        scratch.x.download(cuda, &mut row)?;
        taps.push(row);
    }

    let _token = PhaseScope::new(cuda, Phase::Token);
    let _decode = nvtx_range!("decode token");

    // The norm that opens a layer is fused into the previous layer's
    // residual add when that layer is not a Gemma 4 block; `attn_norm_done`
    // carries that, and `ready` the width a norm already quantized.
    let mut attn_norm_done = false;
    let mut ready: Option<usize> = None;
    for index in first..layers.len() {
        let (head, tail) = layers.split_at_mut(index + 1);
        let layer = &mut head[index];
        let next = tail.first();
        nvtx::set_layer(index);
        let _layer = nvtx_range!("L{index} layer [1 row]");
        let (attn_norm, _) = layer.single_norms()?;
        if !attn_norm_done {
            let _p = PhaseScope::new(cuda, Phase::AttnNorm);
            ready = attn_quantised_width(layer, int8_decode);
            let _n = span!(
                cuda,
                Op::RmsNorm,
                cost::norm(dims.hidden, ready),
                "L{index} attn_norm [1x{}]",
                dims.hidden
            );
            ResidualRmsNorm {
                x: &mut scratch.x,
                branch: None,
                post_weight: None,
                scale: 1.0,
                norm_weight: attn_norm,
                out: &mut scratch.norm,
                quant: ready.map(|cols| QuantTarget {
                    xq: &mut scratch.x_quant,
                    xs: &mut scratch.x_scale,
                    cols,
                }),
                eps: rms_epsilon,
                n: dims.hidden,
                round_x: false,
                round_norm: false,
            }
            .run(cuda)?;
        }
        attn_norm_done = false;
        let attn_ready = ready.take();

        let _p = PhaseScope::new(cuda, Phase::Attention);
        let _n = nvtx_range!("L{index} attn_block [1x{}]", dims.hidden);
        if let Some(conv) = &mut layer.short_conv {
            let _r = span!(
                cuda,
                Op::Recurrent,
                Cost::traffic(0),
                "L{index} shortconv [1 row]"
            );
            run_shortconv(cuda, blas, scratch, conv, int8_decode, attn_ready)?;
        } else if let Some(dn) = &mut layer.delta_net {
            let _r = span!(
                cuda,
                Op::Recurrent,
                Cost::traffic(0),
                "L{index} delta_net [1 row]"
            );
            run_delta_net_graphed(
                cuda,
                blas,
                scratch,
                dn,
                rms_epsilon,
                int8_decode,
                attn_ready,
                graphs.as_deref_mut(),
            )?;
        } else {
            let attention = layer
                .attention
                .as_ref()
                .ok_or_else(|| unsupported(format!("layer {index}: no attention block")))?;
            let cache = kv[attention.kv_source]
                .as_mut()
                .ok_or_else(|| unsupported(format!("layer {index}: no KV cache")))?;
            run_attention(
                cuda,
                blas,
                scratch,
                attention,
                cache,
                pos,
                dev_meta,
                rms_epsilon,
                attn_logit_softcap,
                attention.head_count,
                int8_decode,
                attn_ready,
            )?;
        }
        // The short-conv block has no phase of its own: it stands in for the
        // attention block and is timed as one.
        drop(_n);
        drop(_p);

        // Attention residual (with the sandwich post-norm when the layer
        // has one) and the FFN norm, in one launch.
        let _p = PhaseScope::new(cuda, Phase::PostAttnResidual);
        ready = ffn_quantised_width(layer, int8_decode);
        let _n = span!(
            cuda,
            Op::ResidualNorm,
            cost::residual_norm(dims.hidden, layer.post_attn_norm.is_some(), ready),
            "L{index} attn_residual_ffn_norm [1x{}]",
            dims.hidden
        );
        let (_, ffn_norm) = layer.single_norms()?;
        ResidualRmsNorm {
            x: &mut scratch.x,
            branch: Some(&scratch.proj),
            post_weight: layer.post_attn_norm.as_ref(),
            scale: residual_scale,
            norm_weight: ffn_norm,
            out: &mut scratch.norm,
            quant: ready.map(|cols| QuantTarget {
                xq: &mut scratch.x_quant,
                xs: &mut scratch.x_scale,
                cols,
            }),
            eps: rms_epsilon,
            n: dims.hidden,
            round_x: layer.gemma4_round,
            round_norm: layer.gemma4_round,
        }
        .run(cuda)?;
        drop(_n);
        drop(_p);
        let ffn_ready = ready.take();

        if layer.gemma4_round {
            let _p = PhaseScope::new(cuda, Phase::Ffn);
            let _n = nvtx_range!("L{index} ffn_block [1x{}]", dims.hidden);
            run_gemma4_ffn_block(
                cuda,
                blas,
                scratch,
                layer,
                per_layer,
                index,
                dims,
                rms_epsilon,
                int8_decode,
                ffn_ready,
                graphs.as_deref_mut(),
            )?;
            drop(_n);
            drop(_p);
        } else {
            let _p = PhaseScope::new(cuda, Phase::Ffn);
            let _n = nvtx_range!("L{index} ffn_block [1x{}]", dims.hidden);
            let mut ran_routed = false;
            match &mut layer.ffn {
                DeviceFfn::HostRouted(routed) => {
                    let _r = span!(
                        cuda,
                        Op::RoutedFfn,
                        Cost::traffic(0),
                        "L{index} routed_ffn [1 row]"
                    );
                    routed.run_with_shared(
                        cuda,
                        blas,
                        int8_decode,
                        &scratch.norm,
                        &mut scratch.proj,
                    )?;
                    ran_routed = true;
                }
                DeviceFfn::DeviceRouted(routed) => {
                    let _r = span!(
                        cuda,
                        Op::RoutedFfn,
                        Cost::traffic(0),
                        "L{index} routed_ffn [1 row]"
                    );
                    let pre_quant = ffn_ready.map(|cols| {
                        debug_assert_eq!(cols, dims.hidden);
                        (&scratch.x_quant, &scratch.x_scale)
                    });
                    routed.run_graphed(
                        cuda,
                        blas,
                        int8_decode,
                        index,
                        &scratch.norm,
                        &mut scratch.proj,
                        pre_quant,
                        graphs.as_deref_mut(),
                    )?;
                    ran_routed = true;
                }
                DeviceFfn::Dense(_) => {}
            }
            if !ran_routed {
                run_ffn(
                    cuda,
                    blas,
                    scratch,
                    layer,
                    dims.hidden,
                    int8_decode,
                    ffn_ready,
                    graphs.as_deref_mut(),
                )?;
            }
            drop(_n);
            drop(_p);

            // The FFN residual and the norm that follows it (the next
            // layer's attention norm, or the output norm after the last
            // layer) share a launch. A tap wants the residual stream
            // between them, so a tapped run keeps them apart.
            let _p = PhaseScope::new(cuda, Phase::PostFfnResidual);
            let (norm_weight, norm_label) = match next {
                Some(next) => (next.single_norms()?.0, "attn_norm"),
                None => (output_norm, "output_norm"),
            };
            if taps.is_none() {
                ready = match next {
                    Some(next) => attn_quantised_width(next, int8_decode),
                    None => lm_head_quantised_width(output, int8_decode),
                };
                let _n = span!(
                    cuda,
                    Op::ResidualNorm,
                    cost::residual_norm(dims.hidden, layer.post_ffn_norm.is_some(), ready),
                    "L{index} ffn_residual_{norm_label} [1x{}]",
                    dims.hidden
                );
                ResidualRmsNorm {
                    x: &mut scratch.x,
                    branch: Some(&scratch.proj),
                    post_weight: layer.post_ffn_norm.as_ref(),
                    scale: residual_scale,
                    norm_weight,
                    out: &mut scratch.norm,
                    quant: ready.map(|cols| QuantTarget {
                        xq: &mut scratch.x_quant,
                        xs: &mut scratch.x_scale,
                        cols,
                    }),
                    eps: rms_epsilon,
                    n: dims.hidden,
                    round_x: false,
                    round_norm: false,
                }
                .run(cuda)?;
                attn_norm_done = true;
            } else {
                let _n = span!(
                    cuda,
                    Op::Residual,
                    cost::residual(dims.hidden, layer.post_ffn_norm.is_some()),
                    "L{index} ffn_residual [1x{}]",
                    dims.hidden
                );
                if let Some(post) = &layer.post_ffn_norm {
                    rmsnorm(cuda, &mut scratch.norm, &scratch.proj, post, rms_epsilon)?;
                    residual(cuda, &mut scratch.x, &mut scratch.norm, residual_scale)?;
                } else {
                    residual(cuda, &mut scratch.x, &mut scratch.proj, residual_scale)?;
                }
            }
            drop(_p);
        }

        if let Some(taps) = taps.as_deref_mut() {
            let mut row = vec![0.0; dims.hidden];
            scratch.x.download(cuda, &mut row)?;
            taps.push(row);
        }
    }

    // After a fused last layer the output norm is already in `norm`.
    let lm_ready = if attn_norm_done {
        ready.take()
    } else {
        let _p = PhaseScope::new(cuda, Phase::OutputNorm);
        let lm_ready = lm_head_quantised_width(output, int8_decode);
        let _n = span!(
            cuda,
            Op::RmsNorm,
            cost::norm(dims.hidden, lm_ready),
            "output_norm [1x{}]",
            dims.hidden
        );
        ResidualRmsNorm {
            x: &mut scratch.x,
            branch: None,
            post_weight: None,
            scale: 1.0,
            norm_weight: output_norm,
            out: &mut scratch.norm,
            quant: lm_ready.map(|cols| QuantTarget {
                xq: &mut scratch.x_quant,
                xs: &mut scratch.x_scale,
                cols,
            }),
            eps: rms_epsilon,
            n: dims.hidden,
            round_x: false,
            round_norm: false,
        }
        .run(cuda)?;
        lm_ready
    };

    let _p = PhaseScope::new(cuda, Phase::LmHead);
    let _n = span!(
        cuda,
        Op::LmHead,
        cost::matvec(output),
        "lm_head [1x{}->{}]",
        dims.hidden,
        dims.vocab
    );
    matvec_selected_ready(
        cuda,
        blas,
        int8_decode,
        output,
        &mut scratch.logits,
        &scratch.norm,
        &mut scratch.bf16_act,
        &mut scratch.x_quant,
        &mut scratch.x_scale,
        lm_ready,
    )?;
    let scale = branch_scale(lm_head_multiplier);
    if scale != 1.0 {
        scale_f32_in_place(cuda, &mut scratch.logits, scale)?;
    }
    if final_logit_softcap > 0.0 {
        logit_softcap(cuda, &mut scratch.logits, final_logit_softcap)?;
    }
    drop(_n);
    drop(_p);

    Ok(())
}

/// Fills `row` with the embedding of `token`, widening BF16 and dequantizing
/// quantized tables.
fn host_embedding_row(
    embedding: &Weight,
    token: u32,
    row: &mut Vec<f32>,
) -> Result<(), DeviceError> {
    let rows = embedding.rows();
    if token as usize >= rows {
        return Err(DeviceError::TokenOutOfRange { token, vocab: rows });
    }
    row.clear();
    row.resize(embedding.cols(), 0.0);
    match embedding {
        Weight::Dense { mat, .. } => copy_dense_row(mat, token as usize, row),
        quantized => {
            let view = quant_view(quantized)?;
            dequantize_row(row, &view, token as usize)
                .map_err(|message| quant_error(quantized.name(), message))
        }
    }
}

/// `0` and `1` both mean "unscaled", as the engine's multipliers do.
fn branch_scale(value: f32) -> f32 {
    if value == 0.0 { 1.0 } else { value }
}

fn residual(
    cuda: &Cuda,
    x: &mut DeviceBuffer,
    branch: &mut DeviceBuffer,
    scale: f32,
) -> Result<(), DeviceError> {
    if scale != 1.0 {
        scale_f32_in_place(cuda, branch, scale)?;
    }
    add_vectors(cuda, x, branch)?;
    Ok(())
}

/// Converts the first `weight.cols` f32 activation elements into the shared
/// BF16 scratch the GEMM reads.
fn convert_activation(
    cuda: &Cuda,
    bf16: &mut DeviceBuffer,
    x: &DeviceBuffer,
    weight: &Resident,
) -> Result<(), DeviceError> {
    if weight.cols > x.len() {
        return Err(shape(
            &weight.name,
            format!(
                "input has {} elements, weight has {} columns",
                x.len(),
                weight.cols
            ),
        ));
    }
    if weight.cols > bf16.len() {
        return Err(shape(
            &weight.name,
            format!(
                "activation scratch is {} elements, weight has {} columns",
                bf16.len(),
                weight.cols
            ),
        ));
    }
    convert_f32_to_bf16_n(cuda, bf16, x, weight.cols)?;
    Ok(())
}

/// `out = W * x` on whichever cached-int8 kernel the model selected.
///
/// [`Int8Decode::Fast`] quantizes `x` into the scratch block buffers first; a
/// matrix that is not a cached-int8 resident takes its usual path regardless,
/// so a k4/q4/bf16 model is unaffected by the option.
#[allow(clippy::too_many_arguments)]
fn matvec_selected(
    cuda: &Cuda,
    blas: &Blas,
    mode: Int8Decode,
    weight: &Resident,
    out: &mut DeviceBuffer,
    x: &DeviceBuffer,
    bf16: &mut DeviceBuffer,
    x_quant: &mut DeviceBuffer,
    x_scale: &mut DeviceBuffer,
) -> Result<(), DeviceError> {
    matvec_selected_ready(
        cuda, blas, mode, weight, out, x, bf16, x_quant, x_scale, None,
    )
}

/// Width of the activation a quantised decode matvec on `weight` quantizes, or
/// `None` when the matvec reads f32 activations or its blocks do not tile the
/// row as a norm kernel would write them.
fn quantised_width(weight: &Resident) -> Option<usize> {
    let bpr = weight
        .cached_int8()
        .map(|(_, _, bpr)| bpr)
        .or_else(|| weight.raw_k4().map(|(_, _, _, bpr)| bpr))
        .or_else(|| weight.raw_table().map(|(_, _, bpr, _)| bpr))?;
    (bpr == weight.cols.div_ceil(32)).then_some(weight.cols)
}

/// Width a norm should quantize for the attention block of `layer`, when the
/// block's first matvec reads quantized activations. The DeltaNet block
/// quantizes inside its own helper.
/// Width a norm should quantize for the attention or recurrent block of `layer`.
fn attn_quantised_width(layer: &DeviceLayer, mode: Int8Decode) -> Option<usize> {
    if mode != Int8Decode::Fast {
        return None;
    }
    if let Some(conv) = &layer.short_conv {
        return quantised_width(&conv.in_proj);
    }
    if let Some(dn) = &layer.delta_net {
        return quantised_width(&dn.qkv_proj);
    }
    quantised_width(&layer.attention.as_ref()?.wq)
}

/// Width a norm should quantize for the FFN of `layer`. Native NVFP4/MXFP8
/// routed FFNs read `f32`; dense and table-quantized (`nq4`/`tq`) routed FFNs
/// read `int8` blocks.
fn ffn_quantised_width(layer: &DeviceLayer, mode: Int8Decode) -> Option<usize> {
    if mode != Int8Decode::Fast {
        return None;
    }
    match &layer.ffn {
        DeviceFfn::Dense(dense) => quantised_width(&dense.up),
        DeviceFfn::DeviceRouted(routed) => match routed.as_ref() {
            DeviceRoutedFfn::Table(table) => Some(table.experts.hidden()),
            DeviceRoutedFfn::Native(_) => None,
        },
        DeviceFfn::HostRouted(_) => None,
    }
}

/// Width the output norm should quantize for the vocabulary projection.
fn lm_head_quantised_width(output: &Resident, mode: Int8Decode) -> Option<usize> {
    (mode == Int8Decode::Fast)
        .then(|| quantised_width(output))
        .flatten()
}

/// Quantizes `x` for a decode matvec, unless `ready` says a fused kernel already
/// left the blocks of a `cols`-wide activation in `x_quant` and `x_scale`.
fn quantise_x(
    cuda: &Cuda,
    ready: Option<usize>,
    x_quant: &mut DeviceBuffer,
    x_scale: &mut DeviceBuffer,
    x: &DeviceBuffer,
    cols: usize,
    blocks_per_row: usize,
) -> Result<(), CudaError> {
    if ready == Some(cols) && blocks_per_row == cols.div_ceil(32) {
        return Ok(());
    }
    quant_decode_quantize_x(cuda, x_quant, x_scale, x, cols, blocks_per_row)
}

/// [`matvec_selected`] where `ready` is the width of an activation already
/// quantized into `x_quant` and `x_scale`.
#[allow(clippy::too_many_arguments)]
fn matvec_selected_ready(
    cuda: &Cuda,
    blas: &Blas,
    mode: Int8Decode,
    weight: &Resident,
    out: &mut DeviceBuffer,
    x: &DeviceBuffer,
    bf16: &mut DeviceBuffer,
    x_quant: &mut DeviceBuffer,
    x_scale: &mut DeviceBuffer,
    ready: Option<usize>,
) -> Result<(), DeviceError> {
    mantle_engine::profile::mark(Phase::Matvec);
    if mode == Int8Decode::Fast {
        if let Some((q, scales, blocks_per_row)) = weight.cached_int8() {
            quantise_x(
                cuda,
                ready,
                x_quant,
                x_scale,
                x,
                weight.cols,
                blocks_per_row,
            )?;
            quant_decode_dp4a(
                cuda,
                q,
                scales,
                x_quant,
                x_scale,
                out,
                weight.rows,
                blocks_per_row,
                weight.cols,
            )?;
            return Ok(());
        }
        if let Some((q, super_scales, sub_scales, blocks_per_row)) = weight.raw_k4() {
            quantise_x(
                cuda,
                ready,
                x_quant,
                x_scale,
                x,
                weight.cols,
                blocks_per_row,
            )?;
            quant_decode_k4_dp4a(
                cuda,
                q,
                super_scales,
                sub_scales,
                x_quant,
                x_scale,
                out,
                weight.rows,
                blocks_per_row,
                weight.cols,
            )?;
            return Ok(());
        }
        if let Some((q, scales, blocks_per_row, format)) = weight.raw_table() {
            quantise_x(
                cuda,
                ready,
                x_quant,
                x_scale,
                x,
                weight.cols,
                blocks_per_row,
            )?;
            quant_decode_table_dp4a_multi(
                cuda,
                &mut [QuantTableSegment {
                    q,
                    scales,
                    format,
                    y: out,
                    rows: weight.rows,
                }],
                x_quant,
                x_scale,
                weight.cols,
                blocks_per_row,
            )?;
            return Ok(());
        }
    }
    weight.matvec(cuda, blas, out, x, bf16)
}

/// Checks whether `pairs` (`2..=6`) can run as one fused DP4A multi-segment
/// launch, returning `(cols, blocks_per_row)`.
fn dp4a_group_spec(
    mode: Int8Decode,
    pairs: &[(&Resident, &mut DeviceBuffer)],
) -> Option<(usize, usize)> {
    if mode != Int8Decode::Fast || pairs.len() < 2 || pairs.len() > 6 {
        return None;
    }
    let cols = pairs[0].0.cols;
    let tag = pairs[0].0.layout.tag();
    let bpr = pairs[0].0.layout.blocks_per_row()?;
    let supported = pairs[0].0.cached_int8().is_some()
        || pairs[0].0.raw_k4().is_some()
        || pairs[0].0.raw_table().is_some();
    if !supported
        || !pairs.iter().all(|(w, _)| {
            w.cols == cols && w.layout.tag() == tag && w.layout.blocks_per_row() == Some(bpr)
        })
    {
        return None;
    }
    Some((cols, bpr))
}

/// Dispatches 2..=6 compatible cached-int8, raw-K4, or raw level-table matrices
/// sharing an already-quantized `(x_quant, x_scale)` activation in one launch.
fn try_dp4a_group_with(
    cuda: &Cuda,
    mode: Int8Decode,
    pairs: &mut [(&Resident, &mut DeviceBuffer)],
    x_quant: &DeviceBuffer,
    x_scale: &DeviceBuffer,
) -> Result<bool, DeviceError> {
    let Some((cols, bpr)) = dp4a_group_spec(mode, pairs) else {
        return Ok(false);
    };
    mantle_engine::profile::mark(Phase::MatvecGroup);
    if pairs[0].0.cached_int8().is_some() {
        let mut segments = Vec::with_capacity(pairs.len());
        for (w, y) in pairs.iter_mut() {
            let (q, scales, _) = w.cached_int8().expect("checked above");
            segments.push(QuantSegment {
                q,
                scales,
                y,
                rows: w.rows,
            });
        }
        quant_decode_dp4a_multi(cuda, &mut segments, x_quant, x_scale, cols, bpr)?;
    } else if pairs[0].0.raw_k4().is_some() {
        let mut segments = Vec::with_capacity(pairs.len());
        for (w, y) in pairs.iter_mut() {
            let (q, super_scales, sub_scales, _) = w.raw_k4().expect("checked above");
            segments.push(QuantK4Segment {
                q,
                super_scales,
                sub_scales,
                y,
                rows: w.rows,
            });
        }
        quant_decode_k4_dp4a_multi(cuda, &mut segments, x_quant, x_scale, cols, bpr)?;
    } else {
        let mut segments = Vec::with_capacity(pairs.len());
        for (w, y) in pairs.iter_mut() {
            let (q, scales, _, format) = w.raw_table().expect("checked above");
            segments.push(QuantTableSegment {
                q,
                scales,
                format,
                y,
                rows: w.rows,
            });
        }
        quant_decode_table_dp4a_multi(cuda, &mut segments, x_quant, x_scale, cols, bpr)?;
    }
    Ok(true)
}

/// Fuses 2..=6 cached-int8, raw-K4, or raw level-table matrices sharing one
/// activation into a single DP4A launch.
fn try_dp4a_group(
    cuda: &Cuda,
    mode: Int8Decode,
    pairs: &mut [(&Resident, &mut DeviceBuffer)],
    x: &DeviceBuffer,
    x_quant: &mut DeviceBuffer,
    x_scale: &mut DeviceBuffer,
    ready: Option<usize>,
) -> Result<bool, DeviceError> {
    let Some((cols, bpr)) = dp4a_group_spec(mode, pairs) else {
        return Ok(false);
    };
    quantise_x(cuda, ready, x_quant, x_scale, x, cols, bpr)?;
    try_dp4a_group_with(cuda, mode, pairs, x_quant, x_scale)
}

/// The feed-forward half of one layer: up, gate, gated activation, down.
///
/// A Gemma 4 block rounds both projections to BF16 before the activation, the
/// activation product, and the down projection, as the reference's
/// `roundedDenseFFN` does.
#[allow(clippy::too_many_arguments)]
fn run_ffn(
    cuda: &Cuda,
    blas: &Blas,
    scratch: &mut Scratch,
    layer: &DeviceLayer,
    hidden: usize,
    mode: Int8Decode,
    ready: Option<usize>,
    graphs: Option<&mut GraphCache>,
) -> Result<(), DeviceError> {
    if let Some(graphs) = graphs
        && let Some(key) = ffn_graph_key(layer, scratch, hidden, mode, ready)
    {
        return graphs.run(cuda, key, |cuda| {
            run_ffn(cuda, blas, scratch, layer, hidden, mode, ready, None)
        });
    }

    let ffn = layer
        .ffn
        .dense()
        .ok_or_else(|| shape("ffn", "a host-routed layer has no device FFN"))?;
    let up = &ffn.up;
    let gate = &ffn.gate;
    let width = ffn.width;
    let _p = PhaseScope::new(cuda, Phase::GateUp);
    let _n = span!(
        cuda,
        Op::GateUp,
        cost::matvec(up).plus(cost::matvec(gate)),
        "L{} gate_up [1x{hidden}->{width}]",
        nvtx::layer()
    );
    let fused = up
        .cached_int8()
        .zip(gate.cached_int8())
        .filter(|((_, _, up_bpr), (_, _, gate_bpr))| up.cols == gate.cols && up_bpr == gate_bpr);

    if let Some(((up_q, up_scales, bpr), (gate_q, gate_scales, _))) = fused {
        let mut segments = [
            QuantSegment {
                q: up_q,
                scales: up_scales,
                y: &mut scratch.ffn_up,
                rows: up.rows,
            },
            QuantSegment {
                q: gate_q,
                scales: gate_scales,
                y: &mut scratch.ffn_gate,
                rows: gate.rows,
            },
        ];
        if mode == Int8Decode::Fast {
            quantise_x(
                cuda,
                ready,
                &mut scratch.x_quant,
                &mut scratch.x_scale,
                &scratch.norm,
                up.cols,
                bpr,
            )?;
            mantle_engine::profile::mark(Phase::MatvecGroup);
            quant_decode_dp4a_multi(
                cuda,
                &mut segments,
                &scratch.x_quant,
                &scratch.x_scale,
                up.cols,
                bpr,
            )?;
        } else {
            quant_matvec_int8_blocks_multi(
                cuda,
                &mut segments,
                &scratch.norm,
                None,
                QuantActivation::None,
                up.cols,
                bpr,
            )?;
        }
    } else if try_dp4a_group(
        cuda,
        mode,
        &mut [(up, &mut scratch.ffn_up), (gate, &mut scratch.ffn_gate)],
        &scratch.norm,
        &mut scratch.x_quant,
        &mut scratch.x_scale,
        ready,
    )? {
        // Fused raw-K4 up|gate launch already wrote both outputs.
    } else {
        matvec_selected_ready(
            cuda,
            blas,
            mode,
            up,
            &mut scratch.ffn_up,
            &scratch.norm,
            &mut scratch.bf16_act,
            &mut scratch.x_quant,
            &mut scratch.x_scale,
            ready,
        )?;
        matvec_selected_ready(
            cuda,
            blas,
            mode,
            gate,
            &mut scratch.ffn_gate,
            &scratch.norm,
            &mut scratch.bf16_act,
            &mut scratch.x_quant,
            &mut scratch.x_scale,
            ready,
        )?;
    }

    if layer.gemma4_round {
        round_bf16_n(cuda, &mut scratch.ffn_up, width)?;
        round_bf16_n(cuda, &mut scratch.ffn_gate, width)?;
    }
    drop(_n);
    drop(_p);

    // The down projection quantizes the activation it reads, so the quantise
    // rides in the activation kernel. A Gemma 4 block rounds in between and
    // keeps the separate steps.
    let fused_quant = (mode == Int8Decode::Fast
        && !layer.gemma4_round
        && quantised_width(&ffn.down) == Some(width))
    .then_some(width);
    let _p = PhaseScope::new(cuda, Phase::FfnAct);
    let _n = span!(
        cuda,
        if fused_quant.is_some() {
            Op::ActivationQuant
        } else {
            Op::Activation
        },
        cost::elementwise(width, 3).plus(if fused_quant.is_some() {
            Cost::quantize_activations(1, width)
        } else {
            Cost::traffic(0)
        }),
        "L{} ffn_act [{width}]",
        nvtx::layer()
    );
    if fused_quant.is_some() {
        act_mul_quantize(
            cuda,
            match layer.ffn_activation {
                FfnActivation::Silu => GatedActivation::Silu,
                FfnActivation::Gelu => GatedActivation::Gelu,
            },
            &mut scratch.ffn_act,
            &scratch.ffn_gate,
            &scratch.ffn_up,
            QuantTarget {
                xq: &mut scratch.act_quant,
                xs: &mut scratch.act_scale,
                cols: width,
            },
            width,
        )?;
    } else {
        apply_activation_mul(
            cuda,
            layer.ffn_activation,
            &mut scratch.ffn_act,
            &scratch.ffn_gate,
            &scratch.ffn_up,
            width,
        )?;
        if layer.gemma4_round {
            round_bf16_n(cuda, &mut scratch.ffn_act, width)?;
        }
    }
    drop(_n);
    drop(_p);

    let _p = PhaseScope::new(cuda, Phase::Down);
    let _n = span!(
        cuda,
        Op::Down,
        cost::matvec(&ffn.down),
        "L{} down [1x{width}->{hidden}]",
        nvtx::layer()
    );
    matvec_selected_ready(
        cuda,
        blas,
        mode,
        &ffn.down,
        &mut scratch.proj,
        &scratch.ffn_act,
        &mut scratch.bf16_act,
        &mut scratch.act_quant,
        &mut scratch.act_scale,
        fused_quant,
    )?;
    if layer.gemma4_round {
        round_bf16_n(cuda, &mut scratch.proj, hidden)?;
    }
    drop(_n);
    drop(_p);
    Ok(())
}

/// Gemma 4 dense (non-MoE) FFN block: the rounded dense FFN, its residual,
/// the per-layer input residual, and the layer scale.
///
/// Every step rounds to BF16 where the reference does, and the residual uses
/// the reference's unit scale rather than `residual_scale`.
#[allow(clippy::too_many_arguments)]
fn run_gemma4_ffn_block(
    cuda: &Cuda,
    blas: &Blas,
    scratch: &mut Scratch,
    layer: &DeviceLayer,
    per_layer: Option<&DevicePerLayerInputs>,
    index: usize,
    dims: &Dims,
    eps: f32,
    mode: Int8Decode,
    ready: Option<usize>,
    graphs: Option<&mut GraphCache>,
) -> Result<(), DeviceError> {
    let hidden = dims.hidden;
    run_ffn(cuda, blas, scratch, layer, hidden, mode, ready, graphs)?;

    // Round the branch output, then its post-FFN norm when the layer has one,
    // and round the update as the reference does.
    let span = span!(
        cuda,
        Op::Residual,
        cost::residual(hidden, layer.post_ffn_norm.is_some()),
        "L{index} ffn_residual [1x{hidden}]"
    );
    if let Some(post) = &layer.post_ffn_norm {
        rmsnorm(cuda, &mut scratch.norm, &scratch.proj, post, eps)?;
        round_bf16_n(cuda, &mut scratch.norm, hidden)?;
        residual(cuda, &mut scratch.x, &mut scratch.norm, 1.0)?;
    } else {
        residual(cuda, &mut scratch.x, &mut scratch.proj, 1.0)?;
    }
    round_bf16_n(cuda, &mut scratch.x, hidden)?;
    drop(span);

    // Per-layer input residual: gate the rounded residual stream, multiply by
    // this layer's per-layer input, project back, norm, add, round.
    if let (Some(ple), Some(per_layer), Some(ple_input), Some(slice)) = (
        &layer.ple,
        per_layer,
        &scratch.ple_input,
        &mut scratch.ple_slice,
    ) {
        let width = per_layer.hidden_size;
        let start = index * width;
        let _ple_span = span!(
            cuda,
            Op::PerLayerInputs,
            cost::matvec(&ple.input_gate).plus(cost::matvec(&ple.projection)),
            "L{index} per_layer_input [1x{width}]"
        );
        scratch
            .x
            .copy_device_range(cuda, &scratch.norm2, 0, &scratch.x, 0, hidden)?;
        round_bf16_n(cuda, &mut scratch.norm2, hidden)?;
        matvec_selected(
            cuda,
            blas,
            mode,
            &ple.input_gate,
            &mut scratch.ffn_gate,
            &scratch.norm2,
            &mut scratch.bf16_act,
            &mut scratch.x_quant,
            &mut scratch.x_scale,
        )?;
        round_bf16_n(cuda, &mut scratch.ffn_gate, width)?;
        ple_input.copy_device_range(cuda, slice, 0, ple_input, start, width)?;
        apply_activation_mul(
            cuda,
            layer.ffn_activation,
            &mut scratch.ffn_act,
            &scratch.ffn_gate,
            slice,
            width,
        )?;
        round_bf16_n(cuda, &mut scratch.ffn_act, width)?;
        matvec_selected(
            cuda,
            blas,
            mode,
            &ple.projection,
            &mut scratch.proj,
            &scratch.ffn_act,
            &mut scratch.bf16_act,
            &mut scratch.x_quant,
            &mut scratch.x_scale,
        )?;
        round_bf16_n(cuda, &mut scratch.proj, hidden)?;
        rmsnorm(cuda, &mut scratch.norm, &scratch.proj, &ple.post_norm, eps)?;
        round_bf16_n(cuda, &mut scratch.norm, hidden)?;
        residual(cuda, &mut scratch.x, &mut scratch.norm, 1.0)?;
        round_bf16_n(cuda, &mut scratch.x, hidden)?;
    }

    if layer.layer_scale != 0.0 && layer.layer_scale != 1.0 {
        scale_f32_in_place_n(cuda, &mut scratch.x, layer.layer_scale, hidden)?;
        round_bf16_n(cuda, &mut scratch.x, hidden)?;
    }
    Ok(())
}

/// The short-conv block: `out_proj(c * conv(b * xg))`, with the conv state
/// carried on the layer. The kernel order matches `engine::forward::short_conv`.
fn run_shortconv(
    cuda: &Cuda,
    blas: &Blas,
    scratch: &mut Scratch,
    conv: &mut DeviceShortConv,
    mode: Int8Decode,
    ready: Option<usize>,
) -> Result<(), DeviceError> {
    matvec_selected_ready(
        cuda,
        blas,
        mode,
        &conv.in_proj,
        &mut scratch.sc_proj,
        &scratch.norm,
        &mut scratch.bf16_act,
        &mut scratch.x_quant,
        &mut scratch.x_scale,
        ready,
    )?;
    let embd = conv.embd;
    let klen = conv.klen;
    if conv.exact {
        shortconv_depthwise_exact(
            cuda,
            &scratch.sc_proj,
            &conv.kernel,
            &mut conv.state,
            &mut scratch.sc_conv,
            embd,
            klen,
        )?;
    } else {
        shortconv_depthwise(
            cuda,
            &scratch.sc_proj,
            &conv.kernel,
            &mut conv.state,
            &mut scratch.sc_conv,
            embd,
            klen,
        )?;
    }
    matvec_selected(
        cuda,
        blas,
        mode,
        &conv.out_proj,
        &mut scratch.proj,
        &scratch.sc_conv,
        &mut scratch.bf16_act,
        &mut scratch.x_quant,
        &mut scratch.x_scale,
    )?;
    Ok(())
}

/// Gated DeltaNet linear-attention block for one token step, mirroring
/// `engine::forward::delta_net`.
#[allow(clippy::too_many_arguments)]
fn run_delta_net_graphed(
    cuda: &Cuda,
    blas: &Blas,
    scratch: &mut Scratch,
    dn: &mut DeviceDeltaNet,
    eps: f32,
    mode: Int8Decode,
    ready: Option<usize>,
    graphs: Option<&mut GraphCache>,
) -> Result<(), DeviceError> {
    let Some(graphs) = graphs else {
        return run_delta_net(cuda, blas, scratch, dn, eps, mode, ready);
    };
    let delta = scratch
        .delta
        .as_ref()
        .ok_or_else(|| unsupported("missing DeltaNet scratch buffers"))?;
    let key = DeltaNetGraphKey {
        recurrent_state: dn.recurrent_state.address(),
        conv_state: dn.conv_state.address(),
        norm: scratch.norm.address(),
        proj: scratch.proj.address(),
        x_quant: scratch.x_quant.address(),
        x_scale: scratch.x_scale.address(),
        bf16_act: scratch.bf16_act.address(),
        qkv: delta.qkv.address(),
        a: delta.a.address(),
        b: delta.b.address(),
        z: delta.z.address(),
        conv: delta.conv.address(),
        out: delta.out.address(),
        v: delta.v.address(),
        mode,
        ready,
    };
    graphs.run_delta_net(cuda, key, |cuda| {
        run_delta_net(cuda, blas, scratch, dn, eps, mode, ready)
    })
}

fn run_delta_net(
    cuda: &Cuda,
    blas: &Blas,
    scratch: &mut Scratch,
    dn: &mut DeviceDeltaNet,
    eps: f32,
    mode: Int8Decode,
    ready: Option<usize>,
) -> Result<(), DeviceError> {
    let Scratch {
        norm,
        proj,
        bf16_act,
        x_quant,
        x_scale,
        delta,
        ..
    } = scratch;
    let delta = delta
        .as_mut()
        .ok_or_else(|| unsupported("missing DeltaNet scratch buffers"))?;

    let mut qkv_z_ready = ready;
    if !try_dp4a_group(
        cuda,
        mode,
        &mut [
            (&dn.qkv_proj, &mut delta.qkv),
            (&dn.a_proj, &mut delta.a),
            (&dn.b_proj, &mut delta.b),
            (&dn.z_proj, &mut delta.z),
        ],
        norm,
        x_quant,
        x_scale,
        qkv_z_ready,
    )? {
        if try_dp4a_group(
            cuda,
            mode,
            &mut [(&dn.qkv_proj, &mut delta.qkv), (&dn.z_proj, &mut delta.z)],
            norm,
            x_quant,
            x_scale,
            qkv_z_ready,
        )? {
            if let (Some((wa, ra, ca)), Some((wb, rb, cb))) =
                (dn.a_proj.bf16_matrix(), dn.b_proj.bf16_matrix())
                && ca == cb
            {
                small_bf16_matvec2_f32(cuda, wa, &mut delta.a, ra, wb, &mut delta.b, rb, norm, ca)?;
            } else {
                matvec_selected(
                    cuda,
                    blas,
                    mode,
                    &dn.a_proj,
                    &mut delta.a,
                    norm,
                    bf16_act,
                    x_quant,
                    x_scale,
                )?;
                matvec_selected(
                    cuda,
                    blas,
                    mode,
                    &dn.b_proj,
                    &mut delta.b,
                    norm,
                    bf16_act,
                    x_quant,
                    x_scale,
                )?;
            }
        } else {
            matvec_selected_ready(
                cuda,
                blas,
                mode,
                &dn.qkv_proj,
                &mut delta.qkv,
                norm,
                bf16_act,
                x_quant,
                x_scale,
                qkv_z_ready,
            )?;
            if mode == Int8Decode::Fast && quantised_width(&dn.qkv_proj) == Some(dn.qkv_proj.cols) {
                qkv_z_ready = Some(dn.qkv_proj.cols);
            }
            matvec_selected_ready(
                cuda,
                blas,
                mode,
                &dn.a_proj,
                &mut delta.a,
                norm,
                bf16_act,
                x_quant,
                x_scale,
                qkv_z_ready,
            )?;
            matvec_selected_ready(
                cuda,
                blas,
                mode,
                &dn.b_proj,
                &mut delta.b,
                norm,
                bf16_act,
                x_quant,
                x_scale,
                qkv_z_ready,
            )?;
            matvec_selected_ready(
                cuda,
                blas,
                mode,
                &dn.z_proj,
                &mut delta.z,
                norm,
                bf16_act,
                x_quant,
                x_scale,
                qkv_z_ready,
            )?;
        }
    }

    deltanet_conv_silu_batch(
        cuda,
        &delta.qkv,
        &dn.conv_kernel,
        &mut dn.conv_state,
        &mut delta.conv,
        1,
        dn.conv_dim,
        dn.conv_klen,
    )?;

    let scale = (1.0f64 / (dn.head_key_dim as f64).sqrt()) as f32;
    let group_size = if dn.num_key_heads > 0 && dn.num_value_heads > dn.num_key_heads {
        dn.num_value_heads / dn.num_key_heads
    } else {
        1
    };
    let o_ready = (mode == Int8Decode::Fast
        && (dn.num_value_heads == 1 || dn.head_value_dim.is_multiple_of(32))
        && dn.num_value_heads * dn.head_value_dim == dn.out_proj.cols
        && quantised_width(&dn.out_proj) == Some(dn.out_proj.cols))
    .then_some(dn.out_proj.cols);

    deltanet_prefill_batch(
        cuda,
        &mut dn.recurrent_state,
        &delta.conv,
        &dn.a_log,
        &delta.a,
        &delta.b,
        &dn.dt_bias,
        &mut delta.out,
        scale,
        1,
        dn.head_key_dim,
        dn.head_value_dim,
        dn.num_value_heads,
        dn.num_key_heads,
        group_size,
    )?;

    // Write the normed, gated output into `delta.v` (dead after
    // `deltanet_recurrent`) so `out` and `y` remain distinct for `__restrict__`.
    rmsnorm_gated_heads_quant(
        cuda,
        &mut delta.v,
        &delta.out,
        &delta.z,
        &dn.norm,
        eps,
        dn.head_value_dim,
        dn.num_value_heads,
        true,
        dn.output_gate == GateActivation::Sigmoid,
        o_ready.map(|cols| QuantTarget {
            xq: x_quant,
            xs: x_scale,
            cols,
        }),
    )?;

    matvec_selected_ready(
        cuda,
        blas,
        mode,
        &dn.out_proj,
        proj,
        &delta.v,
        bf16_act,
        x_quant,
        x_scale,
        o_ready,
    )?;
    Ok(())
}

/// Whether the depthwise stage must use the host's non-contracting arithmetic.
/// The fast path requires both projections to be quantized; a dense projection
/// falls back to non-contracting host-equivalent arithmetic.
fn shortconv_is_exact(conv: &mantle_engine::runtime::ShortConvLayer) -> bool {
    let quantized = |weight: &Weight| {
        matches!(
            weight,
            Weight::Quant { .. } | Weight::Packed4 { .. } | Weight::QuantRaw { .. }
        )
    };
    !(quantized(&conv.in_proj) && quantized(&conv.out_proj))
}

/// Times one phase group in device time, into the engine's shared counters.
///
/// Every device call is asynchronous, so a scope that wrapped only the launches
/// would measure the enqueue rather than the kernels. This syncs at both ends
/// instead: a `MANTLE_PROFILE=1` run reports kernel time, and a production run
/// pays one branch and no sync at all.
///
/// The table is the one `mantle_engine::profile::dump` prints, so device and CPU
/// phases read the same way.
struct PhaseScope<'a> {
    cuda: &'a Cuda,
    guard: Option<mantle_engine::profile::Guard>,
}

impl<'a> PhaseScope<'a> {
    fn new(cuda: &'a Cuda, phase: Phase) -> Self {
        let guard = if mantle_engine::profile::enabled() {
            // A sync failure surfaces on the next device call, which cannot
            // swallow it; a diagnostic scope must not invent an error path.
            let _ = cuda.synchronize();
            mantle_engine::profile::scope(phase)
        } else {
            None
        };
        Self { cuda, guard }
    }
}

impl Drop for PhaseScope<'_> {
    fn drop(&mut self) {
        if let Some(guard) = self.guard.take() {
            let _ = self.cuda.synchronize();
            drop(guard);
        }
    }
}

fn attention_would_overflow_ring(layer: &DeviceLayer, kv: &[Option<DeviceKv>], pos: usize) -> bool {
    let Some(attn) = &layer.attention else {
        return false;
    };
    if attn.window > 0 {
        return false;
    }
    kv.get(attn.kv_source)
        .and_then(Option::as_ref)
        .is_some_and(|cache| cache.ring && pos >= cache.cache_len)
}

fn attention_chunk_counts(layers: &[DeviceLayer], pos: usize, sm_count: usize) -> Vec<u8> {
    let mut counts = Vec::new();
    for layer in layers {
        let Some(attn) = &layer.attention else {
            continue;
        };
        let positions = if attn.window > 0 {
            (pos + 1).min(attn.window)
        } else {
            pos + 1
        };
        let warps = decode_head_warps(attn.head_count, attn.kv_heads, attn.head_dim);
        let chunks = decode_chunks(positions, warps, sm_count);
        counts.push(chunks.min(u8::MAX as usize) as u8);
    }
    counts
}

#[allow(clippy::too_many_arguments)]
fn attend_kv_storage_mixed_opts(
    cuda: &Cuda,
    q: &DeviceBuffer,
    q_offset: usize,
    out: &mut DeviceBuffer,
    out_offset: usize,
    splits: &mut AttentionSplits,
    storage: &DeviceKvStorage,
    pos: usize,
    start: usize,
    dev_step: Option<(&DeviceBuffer, usize, usize)>,
    selected_pos: Option<&DeviceBuffer>,
    kv_stride: usize,
    head_dim: usize,
    n_head: usize,
    kv_heads: usize,
    cache_len: usize,
    ring: bool,
    scale: f32,
    softcap: f32,
    epilogue: Option<AttentionOutEpilogue<'_>>,
) -> Result<(), DeviceError> {
    let (kf16, vf16, kq8, vq8, ksc, vsc, use_q8, bpr) = match storage {
        DeviceKvStorage::F16 { k, v } => (Some(k), Some(v), None, None, None, None, false, 0),
        DeviceKvStorage::Q8 {
            k,
            k_scales,
            v,
            v_scales,
            blocks_per_row,
        } => (
            None,
            None,
            Some(k),
            Some(v),
            Some(k_scales),
            Some(v_scales),
            true,
            *blocks_per_row,
        ),
    };
    if let Some(sel) = selected_pos {
        attention_decode_mixed_selected(
            cuda,
            q,
            q_offset,
            out,
            out_offset,
            splits,
            kf16,
            vf16,
            kq8,
            vq8,
            ksc,
            vsc,
            use_q8,
            use_q8,
            sel,
            pos + 1,
            kv_stride,
            head_dim,
            n_head,
            kv_heads,
            cache_len,
            bpr,
            scale,
            softcap,
            epilogue,
        )?;
    } else {
        let pos_start = dev_step.is_none().then_some((pos, start));
        attention_decode_mixed_biased_epilogue(
            cuda,
            q,
            out,
            splits,
            kf16,
            vf16,
            kq8,
            vq8,
            ksc,
            vsc,
            use_q8,
            use_q8,
            pos_start,
            dev_step,
            kv_stride,
            head_dim,
            n_head,
            kv_heads,
            cache_len,
            bpr,
            ring,
            scale,
            softcap,
            crate::AttentionBiasInputs::default(),
            epilogue.unwrap_or_default(),
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn attend_kv_storage(
    cuda: &Cuda,
    q: &DeviceBuffer,
    out: &mut DeviceBuffer,
    splits: &mut AttentionSplits,
    storage: &DeviceKvStorage,
    pos: usize,
    start: usize,
    dev_step: Option<(&DeviceBuffer, usize, usize)>,
    kv_stride: usize,
    head_dim: usize,
    n_head: usize,
    kv_heads: usize,
    cache_len: usize,
    ring: bool,
    scale: f32,
    softcap: f32,
) -> Result<(), DeviceError> {
    match storage {
        DeviceKvStorage::F16 { k, v } => {
            if let Some((step_meta, window, n_chunks)) = dev_step {
                attention_inner_f16_cache_dev(
                    cuda, q, k, v, out, splits, step_meta, window, n_chunks, kv_stride, head_dim,
                    n_head, kv_heads, cache_len, ring, scale, softcap,
                )?;
            } else {
                attention_inner_f16_cache(
                    cuda, q, k, v, out, splits, pos, start, kv_stride, head_dim, n_head, kv_heads,
                    cache_len, ring, scale, softcap,
                )?;
            }
        }
        DeviceKvStorage::Q8 {
            k,
            k_scales,
            v,
            v_scales,
            blocks_per_row,
        } => {
            if let Some((step_meta, window, n_chunks)) = dev_step {
                attention_inner_mixed_cache_dev(
                    cuda,
                    q,
                    out,
                    splits,
                    None,
                    None,
                    Some(k),
                    Some(v),
                    Some(k_scales),
                    Some(v_scales),
                    true,
                    true,
                    step_meta,
                    window,
                    n_chunks,
                    kv_stride,
                    head_dim,
                    n_head,
                    kv_heads,
                    cache_len,
                    *blocks_per_row,
                    ring,
                    scale,
                    softcap,
                )?;
            } else {
                attention_inner_mixed_cache(
                    cuda,
                    q,
                    out,
                    splits,
                    None,
                    None,
                    Some(k),
                    Some(v),
                    Some(k_scales),
                    Some(v_scales),
                    true,
                    true,
                    pos,
                    start,
                    kv_stride,
                    head_dim,
                    n_head,
                    kv_heads,
                    cache_len,
                    *blocks_per_row,
                    ring,
                    scale,
                    softcap,
                )?;
            }
        }
    }
    Ok(())
}

struct SparseQsaArgs<'a> {
    q_attn: &'a DeviceBuffer,
    q_attn_offset: usize,
    qsa_q: Option<(&'a DeviceBuffer, usize)>,
    attn_out: &'a mut DeviceBuffer,
    attn_out_offset: usize,
    attn_splits: &'a mut AttentionSplits,
    qsa: &'a DeviceQsaIndexer,
    qs: &'a mut QsaScratch,
    cache: &'a DeviceKv,
    attention: &'a DeviceAttention,
    pos: usize,
    n_head: usize,
    softcap: f32,
    epilogue: Option<AttentionOutEpilogue<'a>>,
}

fn attend_sparse_qsa_row(cuda: &Cuda, args: SparseQsaArgs<'_>) -> Result<(), DeviceError> {
    let SparseQsaArgs {
        q_attn,
        q_attn_offset,
        qsa_q,
        attn_out,
        attn_out_offset,
        attn_splits,
        qsa,
        qs,
        cache,
        attention,
        pos,
        n_head,
        softcap,
        epilogue,
    } = args;
    if cache.ring || pos >= cache.cache_len {
        return Err(unsupported(format!(
            "QSA sparse selection past KV cache length {} at pos {pos}",
            cache.cache_len
        )));
    }
    let keep = qsa.budget / qsa.compress_ratio;
    let complete = (pos + 1) / qsa.compress_ratio;
    let blocks = cache
        .qsa_blocks
        .as_ref()
        .ok_or_else(|| shape("qsa", "missing qsa_blocks buffer"))?;
    let (qsa_q_buf, qsa_q_off) = qsa_q.unwrap_or((&qs.q_normed, 0));
    qsa_score_blocks_u64_at(
        cuda,
        &mut qs.keys,
        qsa_q_buf,
        qsa_q_off,
        blocks,
        qsa.heads,
        qsa.head_dim,
        complete,
    )?;
    let selected_len = qsa_select_positions(
        cuda,
        &mut qs.topk_temp,
        &qs.keys,
        &mut qs.topk_keys,
        &mut qs.kept_unsorted,
        &mut qs.kept_sorted,
        &mut qs.selected_pos,
        complete,
        keep,
        qsa.compress_ratio,
        pos,
    )?;
    if selected_len == 0 || selected_len > cache.cache_len {
        return Err(shape(
            "qsa",
            format!(
                "selected_len {selected_len} outside 1..={}",
                cache.cache_len
            ),
        ));
    }
    attend_kv_storage_mixed_opts(
        cuda,
        q_attn,
        q_attn_offset,
        attn_out,
        attn_out_offset,
        attn_splits,
        &cache.storage,
        selected_len - 1,
        0,
        None,
        Some(&qs.selected_pos),
        attention.kv_stride,
        attention.head_dim,
        n_head,
        attention.kv_heads,
        cache.cache_len,
        false,
        attention.scale,
        softcap,
        epilogue,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_qsa_attention(
    cuda: &Cuda,
    blas: &Blas,
    mode: Int8Decode,
    scratch: &mut Scratch,
    attention: &DeviceAttention,
    qsa: &DeviceQsaIndexer,
    cache: &mut DeviceKv,
    pos: usize,
    start: usize,
    dev_step: Option<(&DeviceBuffer, usize, usize)>,
    eps: f32,
    softcap: f32,
    n_head: usize,
    ready: Option<usize>,
    fuse_epilogue: bool,
    has_gate: bool,
    gate_per_head: bool,
    wants_o_ready: bool,
) -> Result<bool, DeviceError> {
    let Scratch {
        norm,
        q_normed,
        attn_out,
        attn_splits,
        bf16_act,
        gate,
        x_quant,
        x_scale,
        qsa: qsa_scratch,
        ..
    } = scratch;
    let qs = qsa_scratch
        .as_mut()
        .ok_or_else(|| shape("qsa", "missing QsaScratch"))?;
    let heads = qsa.heads;
    let head_dim = qsa.head_dim;
    let complete = (pos + 1) / qsa.compress_ratio;
    let keep = qsa.budget / qsa.compress_ratio;
    let non_sparse = complete <= keep;
    let dev_meta = dev_step.map(|(meta, _, _)| meta);
    let rope_half = if qsa.apply_rope {
        attention.rope_half
    } else {
        0
    };

    if non_sparse {
        // Skip QSA completely if the ring/cache capacity can never exceed `budget`.
        if cache.cache_len > qsa.budget {
            let (Some(tail), Some(blocks)) = (&mut cache.qsa_tail, &mut cache.qsa_blocks) else {
                return Err(shape("qsa", "missing qsa_tail or qsa_blocks buffer"));
            };
            let max_blocks = blocks.len() / head_dim;
            let tail_heads = if let Some((w, rows, cols)) = qsa.qk_proj.bf16_matrix()
                && rows >= (heads + 1) * head_dim
            {
                small_bf16_matvec_f32_slice(
                    cuda,
                    w,
                    heads * head_dim,
                    norm,
                    &mut qs.qk,
                    head_dim,
                    cols,
                )?;
                0
            } else {
                matvec_selected_ready(
                    cuda,
                    blas,
                    mode,
                    &qsa.qk_proj,
                    &mut qs.qk,
                    norm,
                    bf16_act,
                    x_quant,
                    x_scale,
                    ready,
                )?;
                heads
            };
            qsa_step_tail_compress(
                cuda,
                tail,
                blocks,
                &qs.qk,
                &qsa.k_norm,
                (rope_half > 0).then_some(&*attention.rope_inv_freq),
                pos,
                dev_meta,
                tail_heads,
                head_dim,
                qsa.compress_ratio,
                rope_half,
                attention.rope_scale,
                eps,
                max_blocks,
            )?;
        }

        if fuse_epilogue {
            let epi = AttentionOutEpilogue {
                gate: has_gate.then_some(&*gate),
                per_head: gate_per_head,
                xq: wants_o_ready.then_some(&mut *x_quant),
                xs: wants_o_ready.then_some(&mut *x_scale),
            };
            attend_kv_storage_mixed_opts(
                cuda,
                q_normed,
                0,
                attn_out,
                0,
                attn_splits,
                &cache.storage,
                pos,
                start,
                dev_step,
                None,
                attention.kv_stride,
                attention.head_dim,
                n_head,
                attention.kv_heads,
                cache.cache_len,
                cache.ring,
                attention.scale,
                softcap,
                Some(epi),
            )?;
            return Ok(true);
        }
        attend_kv_storage(
            cuda,
            q_normed,
            attn_out,
            attn_splits,
            &cache.storage,
            pos,
            start,
            dev_step,
            attention.kv_stride,
            attention.head_dim,
            n_head,
            attention.kv_heads,
            cache.cache_len,
            cache.ring,
            attention.scale,
            softcap,
        )?;
        return Ok(false);
    }

    matvec_selected_ready(
        cuda,
        blas,
        mode,
        &qsa.qk_proj,
        &mut qs.qk,
        norm,
        bf16_act,
        x_quant,
        x_scale,
        ready,
    )?;
    let q_prep = QkPrep {
        q: QkSide {
            input: &qs.qk,
            output: &mut qs.q_normed,
            bias: None,
            norm_weight: Some(&qsa.q_norm),
            heads,
        },
        k: None,
        head_dim,
        rope_half,
        inv_freq: &attention.rope_inv_freq,
        pos,
        rope_scale: attention.rope_scale,
        eps,
    };
    if let Some(meta) = dev_meta {
        q_prep.run_with_dev_pos(cuda, meta)?;
    } else {
        q_prep.run(cuda)?;
    }

    let (Some(tail), Some(blocks)) = (&mut cache.qsa_tail, &mut cache.qsa_blocks) else {
        return Err(shape("qsa", "missing qsa_tail or qsa_blocks buffer"));
    };
    let max_blocks = blocks.len() / head_dim;
    qsa_step_tail_compress(
        cuda,
        tail,
        blocks,
        &qs.qk,
        &qsa.k_norm,
        (rope_half > 0).then_some(&*attention.rope_inv_freq),
        pos,
        dev_meta,
        heads,
        head_dim,
        qsa.compress_ratio,
        rope_half,
        attention.rope_scale,
        eps,
        max_blocks,
    )?;

    let epilogue = fuse_epilogue.then(|| AttentionOutEpilogue {
        gate: has_gate.then_some(&*gate),
        per_head: gate_per_head,
        xq: wants_o_ready.then_some(&mut *x_quant),
        xs: wants_o_ready.then_some(&mut *x_scale),
    });
    attend_sparse_qsa_row(
        cuda,
        SparseQsaArgs {
            q_attn: q_normed,
            q_attn_offset: 0,
            qsa_q: None,
            attn_out,
            attn_out_offset: 0,
            attn_splits,
            qsa,
            qs,
            cache,
            attention,
            pos,
            n_head,
            softcap,
            epilogue,
        },
    )?;
    Ok(fuse_epilogue)
}

/// The attention half of one layer, in fast-path order:
/// Q|gate|K|V projections, biases, per-head Q/K/V norms, RoPE, KV store,
/// attention, output gate, output projection.
///
/// A shared-KV consumer layer (`owns_kv == false`) projects only Q, rotates
/// only Q, stores nothing, and attends over the source layer's cache, which is
/// what the reference's `attn_params` selects.
#[allow(clippy::too_many_arguments)]
fn run_attention(
    cuda: &Cuda,
    blas: &Blas,
    scratch: &mut Scratch,
    attention: &DeviceAttention,
    cache: &mut DeviceKv,
    pos: usize,
    dev_meta: Option<&DeviceBuffer>,
    eps: f32,
    softcap: f32,
    n_head: usize,
    mode: Int8Decode,
    ready: Option<usize>,
) -> Result<(), DeviceError> {
    let q_dim = attention.q_dim;
    let kv_stride = attention.kv_stride;
    let kv_heads = attention.kv_heads;
    let owns_kv = attention.owns_kv;
    let _p = PhaseScope::new(cuda, Phase::QkvProj);
    let _n = span!(
        cuda,
        Op::QkvProj,
        cost::matvec(&attention.wq)
            .plus(
                attention
                    .gate
                    .as_ref()
                    .map_or(Cost::traffic(0), cost::matvec)
            )
            .plus(attention.wk.as_ref().map_or(Cost::traffic(0), cost::matvec))
            .plus(attention.wv.as_ref().map_or(Cost::traffic(0), cost::matvec)),
        "L{} qkv_proj [1x{}->{q_dim}+{kv_stride}+{kv_stride}]",
        nvtx::layer(),
        attention.wq.cols
    );

    // Fuse Wq|gate|Wk|Wv when every projection is cached int8 with a
    // common width. The fused kernel is bit-identical to four launches.
    let gate_cached = attention.gate.as_ref().and_then(Resident::cached_int8);
    let compatible = |blocks_per_row: usize| {
        attention
            .wk
            .as_ref()
            .and_then(Resident::cached_int8)
            .is_some_and(|(_, _, b)| b == blocks_per_row)
            && attention
                .wv
                .as_ref()
                .and_then(Resident::cached_int8)
                .is_some_and(|(_, _, b)| b == blocks_per_row)
            && match &attention.gate {
                Some(_) => gate_cached.is_some_and(|(_, _, b)| b == blocks_per_row),
                None => true,
            }
            && attention
                .wk
                .as_ref()
                .is_some_and(|wk| wk.cols == attention.wq.cols)
            && attention
                .wv
                .as_ref()
                .is_some_and(|wv| wv.cols == attention.wq.cols)
            && attention
                .gate
                .as_ref()
                .is_none_or(|gate| gate.cols == attention.wq.cols)
    };
    let fused = match (
        attention.wq.cached_int8(),
        attention.wk.as_ref().and_then(Resident::cached_int8),
        attention.wv.as_ref().and_then(Resident::cached_int8),
    ) {
        (Some(q), Some(k), Some(v)) if compatible(q.2) => Some((q, k, v)),
        _ => None,
    };

    let mut did_split_q_gate = false;
    if let Some(((q_w, q_scales, bpr), (k_w, k_scales, _), (v_w, v_scales, _))) = fused {
        let Scratch {
            q,
            q_fused,
            gate,
            k,
            v,
            norm,
            x_quant,
            x_scale,
            ..
        } = scratch;
        let fused_dp4a = mode == Int8Decode::Fast && attention.fused_q_gate;
        let q_target = if attention.fused_q_gate && !fused_dp4a {
            q_fused
                .as_mut()
                .ok_or_else(|| unsupported("missing q_fused scratch"))?
        } else {
            q
        };
        let mut segments = Vec::with_capacity(4);
        segments.push(QuantSegment {
            q: q_w,
            scales: q_scales,
            y: q_target,
            rows: attention.wq.rows,
        });
        let split = if fused_dp4a {
            Some((gate, attention.head_dim))
        } else {
            if let (Some(attn_gate), Some((g, g_scales, _))) = (&attention.gate, gate_cached) {
                segments.push(QuantSegment {
                    q: g,
                    scales: g_scales,
                    y: gate,
                    rows: attn_gate.rows,
                });
            }
            None
        };
        segments.push(QuantSegment {
            q: k_w,
            scales: k_scales,
            y: k,
            rows: attention.wk.as_ref().map_or(0, |wk| wk.rows),
        });
        segments.push(QuantSegment {
            q: v_w,
            scales: v_scales,
            y: v,
            rows: attention.wv.as_ref().map_or(0, |wv| wv.rows),
        });
        if mode == Int8Decode::Fast {
            quantise_x(cuda, ready, x_quant, x_scale, norm, attention.wq.cols, bpr)?;
            quant_decode_dp4a_multi_split(
                cuda,
                &mut segments,
                split,
                x_quant,
                x_scale,
                attention.wq.cols,
                bpr,
            )?;
            did_split_q_gate = fused_dp4a;
        } else {
            quant_matvec_int8_blocks_multi(
                cuda,
                &mut segments,
                norm,
                None,
                QuantActivation::None,
                attention.wq.cols,
                bpr,
            )?;
        }
    } else {
        let Scratch {
            q,
            q_fused,
            gate,
            k,
            v,
            norm,
            bf16_act,
            x_quant,
            x_scale,
            ..
        } = scratch;
        let q_target = if attention.fused_q_gate {
            q_fused
                .as_mut()
                .ok_or_else(|| unsupported("missing q_fused scratch"))?
        } else {
            q
        };
        let mut k4_pairs: Vec<(&Resident, &mut DeviceBuffer)> = Vec::with_capacity(4);
        k4_pairs.push((&attention.wq, q_target));
        if let Some(attn_gate) = &attention.gate {
            k4_pairs.push((attn_gate, gate));
        }
        if let Some(wk) = &attention.wk {
            k4_pairs.push((wk, k));
        }
        if let Some(wv) = &attention.wv {
            k4_pairs.push((wv, v));
        }
        if !try_dp4a_group(cuda, mode, &mut k4_pairs, norm, x_quant, x_scale, ready)? {
            for (weight, out) in k4_pairs {
                matvec_selected_ready(
                    cuda, blas, mode, weight, out, norm, bf16_act, x_quant, x_scale, ready,
                )?;
            }
        }
    }

    if attention.fused_q_gate && !did_split_q_gate {
        let Scratch {
            q, q_fused, gate, ..
        } = scratch;
        let q_fused = q_fused
            .as_ref()
            .ok_or_else(|| unsupported("missing q_fused scratch"))?;
        split_fused_q_gate(cuda, q, gate, q_fused, n_head, attention.head_dim)?;
    }

    // `value_from_key`: the value stream starts as the key projection, before
    // its own projection or either head norm, exactly as the reference copies
    // it. A present `wv` then overwrites it.
    if owns_kv && attention.value_from_key && attention.wv.is_none() {
        scratch
            .k
            .copy_device_range(cuda, &scratch.v, 0, &scratch.k, 0, kv_stride)?;
    }

    let cache_pos = pos % cache.cache_len;
    let rope_half = if attention.apply_rope {
        attention.rope_half
    } else {
        0
    };
    let fused_q8_store = owns_kv
        && attention.head_dim <= 1024
        && attention.head_dim.is_multiple_of(32)
        && matches!(cache.storage, DeviceKvStorage::Q8 { .. });
    if owns_kv
        && !fused_q8_store
        && let Some(bias) = &attention.v_bias
    {
        add_vectors_n(cuda, &mut scratch.v, bias, kv_stride)?;
    }
    drop(_n);
    drop(_p);

    let _p = PhaseScope::new(cuda, Phase::QkNormRope);
    let _n = span!(
        cuda,
        Op::QkNormRope,
        cost::qk_prep(attention, 1, n_head),
        "L{} qk_norm_rope [{}+{kv_heads} heads]",
        nvtx::layer(),
        n_head
    );
    if fused_q8_store
        && let DeviceKvStorage::Q8 {
            k,
            k_scales,
            v,
            v_scales,
            blocks_per_row,
        } = &mut cache.storage
    {
        qk_prep_store_kv_q8(
            cuda,
            &scratch.q,
            &scratch.k,
            &scratch.v,
            &mut scratch.q_normed,
            k,
            k_scales,
            v,
            v_scales,
            attention.q_bias.as_ref(),
            attention.k_bias.as_ref(),
            attention.v_bias.as_ref(),
            attention.q_norm.as_ref(),
            attention.k_norm.as_ref(),
            attention.v_ones.as_deref(),
            (rope_half > 0).then_some(&*attention.rope_inv_freq),
            dev_meta,
            pos,
            cache_pos,
            cache.cache_len,
            kv_stride,
            *blocks_per_row,
            attention.rope_scale,
            attention.head_dim,
            rope_half,
            n_head,
            kv_heads,
            eps,
        )?;
    } else {
        // Bias, per-head Q/K norms and RoPE in one launch. A layer without a norm
        // passes its projection through to the normalised buffer unchanged, so the
        // following ops have one source.
        let qk_prep = QkPrep {
            q: QkSide {
                input: &scratch.q,
                output: &mut scratch.q_normed,
                bias: attention.q_bias.as_ref(),
                norm_weight: attention.q_norm.as_ref(),
                heads: n_head,
            },
            k: owns_kv.then_some(QkSide {
                input: &scratch.k,
                output: &mut scratch.k_normed,
                bias: attention.k_bias.as_ref(),
                norm_weight: attention.k_norm.as_ref(),
                heads: kv_heads,
            }),
            head_dim: attention.head_dim,
            rope_half,
            inv_freq: &attention.rope_inv_freq,
            pos,
            rope_scale: attention.rope_scale,
            eps,
        };
        if let Some(meta) = dev_meta {
            qk_prep.run_with_dev_pos(cuda, meta)?;
        } else {
            qk_prep.run(cuda)?;
        }

        // The weightless V head norm runs through the batched kernel with a
        // `head_dim` vector of ones.
        if owns_kv && let (Some(ones), Some(v_normed)) = (&attention.v_ones, &mut scratch.v_normed)
        {
            rmsnorm_rows(
                cuda,
                v_normed,
                &scratch.v,
                ones,
                eps,
                attention.head_dim,
                kv_heads,
            )?;
        }
    }

    drop(_n);
    drop(_p);
    let _p = PhaseScope::new(cuda, Phase::AttnHeads);
    let _n = span!(
        cuda,
        Op::Attention,
        cost::attention(attention, cache, n_head, 1, pos, Compute::Fp32),
        "L{} attn [{n_head}h d{}]",
        nvtx::layer(),
        attention.head_dim
    );
    let start = if attention.window > 0 {
        pos.saturating_sub(attention.window - 1)
    } else {
        0
    };
    let v_source: &DeviceBuffer = match (&attention.v_ones, &scratch.v_normed) {
        (Some(_), Some(normed)) => normed,
        _ => &scratch.v,
    };
    if owns_kv && !fused_q8_store {
        match &mut cache.storage {
            DeviceKvStorage::F16 { k, v } => {
                if let Some(meta) = dev_meta {
                    store_kv_pairs_f16_dev(
                        cuda,
                        k,
                        v,
                        &scratch.k_normed,
                        v_source,
                        meta,
                        cache.cache_len,
                        kv_stride,
                    )?;
                } else {
                    store_kv_pairs_f16(
                        cuda,
                        k,
                        v,
                        &scratch.k_normed,
                        v_source,
                        cache_pos,
                        kv_stride,
                    )?;
                }
            }
            DeviceKvStorage::Q8 {
                k,
                k_scales,
                v,
                v_scales,
                blocks_per_row,
            } => {
                if let Some(meta) = dev_meta {
                    store_kv_pairs_q8_row_broadcast_dev(
                        cuda,
                        k,
                        k_scales,
                        v,
                        v_scales,
                        &scratch.k_normed,
                        v_source,
                        meta,
                        cache.cache_len,
                        kv_stride,
                        *blocks_per_row,
                    )?;
                } else {
                    store_kv_pairs_q8_row_broadcast(
                        cuda,
                        k,
                        k_scales,
                        v,
                        v_scales,
                        &scratch.k_normed,
                        v_source,
                        cache_pos,
                        kv_stride,
                        *blocks_per_row,
                    )?;
                }
            }
        }
    }
    let dev_step = dev_meta.map(|meta| {
        let positions = if attention.window > 0 {
            (pos + 1).min(attention.window)
        } else {
            pos + 1
        };
        let n_chunks = decode_chunks(
            positions,
            decode_head_warps(n_head, kv_heads, attention.head_dim),
            cuda.sm_count(),
        );
        (meta, attention.window, n_chunks)
    });
    let has_gate = attention.gate.is_some() || attention.fused_q_gate;
    let wants_o_ready = mode == Int8Decode::Fast && quantised_width(&attention.wo) == Some(q_dim);
    let can_fuse_epilogue =
        supports_fused_out_gate_quant(attention.head_dim, kv_stride) && (has_gate || wants_o_ready);
    let fused_epilogue = if let Some(qsa) = &attention.qsa_indexer {
        let qsa_ready = (mode == Int8Decode::Fast
            && (ready.is_some() || quantised_width(&attention.wq) == Some(attention.wq.cols))
            && quantised_width(&qsa.qk_proj) == Some(attention.wq.cols))
        .then_some(attention.wq.cols);
        run_qsa_attention(
            cuda,
            blas,
            mode,
            scratch,
            attention,
            qsa,
            cache,
            pos,
            start,
            dev_step,
            eps,
            softcap,
            n_head,
            qsa_ready,
            can_fuse_epilogue,
            has_gate,
            attention.gate_per_head,
            wants_o_ready,
        )?
    } else if can_fuse_epilogue {
        let epilogue = AttentionOutEpilogue {
            gate: has_gate.then_some(&scratch.gate),
            per_head: attention.gate_per_head,
            xq: wants_o_ready.then_some(&mut scratch.x_quant),
            xs: wants_o_ready.then_some(&mut scratch.x_scale),
        };
        attend_kv_storage_mixed_opts(
            cuda,
            &scratch.q_normed,
            0,
            &mut scratch.attn_out,
            0,
            &mut scratch.attn_splits,
            &cache.storage,
            pos,
            start,
            dev_step,
            None,
            kv_stride,
            attention.head_dim,
            n_head,
            kv_heads,
            cache.cache_len,
            cache.ring,
            attention.scale,
            softcap,
            Some(epilogue),
        )?;
        true
    } else {
        attend_kv_storage(
            cuda,
            &scratch.q_normed,
            &mut scratch.attn_out,
            &mut scratch.attn_splits,
            &cache.storage,
            pos,
            start,
            dev_step,
            kv_stride,
            attention.head_dim,
            n_head,
            kv_heads,
            cache.cache_len,
            cache.ring,
            attention.scale,
            softcap,
        )?;
        false
    };

    let mut o_ready = (fused_epilogue && wants_o_ready).then_some(q_dim);
    if !fused_epilogue && has_gate {
        o_ready = wants_o_ready.then_some(q_dim);
        attn_gate_scale_quant(
            cuda,
            &mut scratch.attn_out,
            &scratch.gate,
            1,
            q_dim,
            n_head,
            attention.head_dim,
            attention.gate_per_head,
            o_ready.map(|cols| QuantTarget {
                xq: &mut scratch.x_quant,
                xs: &mut scratch.x_scale,
                cols,
            }),
        )?;
    }
    drop(_n);
    drop(_p);

    let _p = PhaseScope::new(cuda, Phase::OProj);
    let _n = span!(
        cuda,
        Op::OProj,
        cost::matvec(&attention.wo),
        "L{} o_proj [1x{}->{}]",
        nvtx::layer(),
        attention.wo.cols,
        attention.wo.rows
    );
    matvec_selected_ready(
        cuda,
        blas,
        mode,
        &attention.wo,
        &mut scratch.proj,
        &scratch.attn_out,
        &mut scratch.bf16_act,
        &mut scratch.x_quant,
        &mut scratch.x_scale,
        o_ready,
    )?;
    Ok(())
}

impl Scratch {
    fn new(cuda: &Cuda, dims: &Dims) -> Result<Self, DeviceError> {
        let quant_cols = dims.max_activation();
        let quant_blocks = quant_cols.div_ceil(32);
        let ple = dims.ple_total();
        let (ple_input, ple_proj, ple_tok, ple_slice) = if ple == 0 {
            (None, None, None, None)
        } else {
            (
                Some(cuda.alloc_f32(ple)?),
                Some(cuda.alloc_f32(ple)?),
                Some(cuda.alloc_f32(ple)?),
                Some(cuda.alloc_f32(dims.ple_hidden)?),
            )
        };
        let delta = if dims.max_delta_conv_dim > 0 {
            Some(DeltaScratch::new(cuda, dims)?)
        } else {
            None
        };
        let q_fused = if dims.max_fused_q_dim > 0 {
            Some(cuda.alloc_f32(dims.max_fused_q_dim)?)
        } else {
            None
        };
        let streams = if dims.streams > 0 {
            Some(StreamScratch::new(
                cuda,
                dims.hidden,
                dims.streams,
                dims.max_stream_rank,
                dims.max_ngram_embed,
            )?)
        } else {
            None
        };
        let qsa = if dims.max_qsa_keep > 0 {
            Some(QsaScratch::new(cuda, dims)?)
        } else {
            None
        };
        Ok(Self {
            x: cuda.alloc_f32(dims.hidden)?,
            norm: cuda.alloc_f32(dims.hidden)?,
            norm2: cuda.alloc_f32(dims.hidden)?,
            q: cuda.alloc_f32(dims.max_q_dim)?,
            q_fused,
            k: cuda.alloc_f32(dims.max_kv_stride)?,
            v: cuda.alloc_f32(dims.max_kv_stride)?,
            q_normed: cuda.alloc_f32(dims.max_q_dim)?,
            k_normed: cuda.alloc_f32(dims.max_kv_stride)?,
            v_normed: match dims.has_v_norm {
                true => Some(cuda.alloc_f32(dims.max_kv_stride)?),
                false => None,
            },
            attn_out: cuda.alloc_f32(dims.max_q_dim)?,
            attn_splits: AttentionSplits::new(cuda, dims.max_q_dim, dims.head_count)?,
            gate: cuda.alloc_f32(dims.max_q_dim)?,
            proj: cuda.alloc_f32(dims.hidden)?,
            ffn_up: cuda.alloc_f32(dims.max_ffn)?,
            ffn_gate: cuda.alloc_f32(dims.max_ffn)?,
            ffn_act: cuda.alloc_f32(dims.max_ffn)?,
            sc_proj: cuda.alloc_f32(3 * dims.hidden)?,
            sc_conv: cuda.alloc_f32(dims.hidden)?,
            delta,
            streams,
            qsa,
            ple_input,
            ple_proj,
            ple_tok,
            ple_slice,
            logits: cuda.alloc_f32(dims.vocab)?,
            x_quant: cuda.alloc_i8(quant_blocks * 32)?,
            x_scale: cuda.alloc_f32(quant_blocks)?,
            act_quant: cuda.alloc_i8(quant_blocks * 32)?,
            act_scale: cuda.alloc_f32(quant_blocks)?,
            bf16_act: cuda.alloc_bf16(dims.max_activation())?,
            argmax_idx: cuda.alloc_i32(1)?,
            host_logits: vec![0.0; dims.vocab],
        })
    }

    /// Quantized-activation block count the fast decode path is sized for.
    fn quant_blocks(dims: &Dims) -> usize {
        dims.max_activation().div_ceil(32)
    }

    /// Bytes the scratch buffers hold; the residency report is checked against
    /// it at load.
    fn byte_len(&self) -> usize {
        let mut total = 0usize;
        for buffer in [
            Some(&self.x),
            Some(&self.norm),
            Some(&self.norm2),
            Some(&self.q),
            self.q_fused.as_ref(),
            Some(&self.k),
            Some(&self.v),
            Some(&self.q_normed),
            Some(&self.k_normed),
            self.v_normed.as_ref(),
            Some(&self.attn_out),
            Some(&self.gate),
            Some(&self.proj),
            Some(&self.ffn_up),
            Some(&self.ffn_gate),
            Some(&self.ffn_act),
            Some(&self.sc_proj),
            Some(&self.sc_conv),
            self.ple_input.as_ref(),
            self.ple_proj.as_ref(),
            self.ple_tok.as_ref(),
            self.ple_slice.as_ref(),
            Some(&self.logits),
            Some(&self.x_quant),
            Some(&self.x_scale),
            Some(&self.act_quant),
            Some(&self.act_scale),
            Some(&self.bf16_act),
            Some(&self.argmax_idx),
        ]
        .into_iter()
        .flatten()
        {
            total += buffer.byte_len();
        }
        total += self.delta.as_ref().map_or(0, DeltaScratch::byte_len);
        total += self.streams.as_ref().map_or(0, StreamScratch::byte_len);
        total += self.qsa.as_ref().map_or(0, QsaScratch::byte_len);
        total + self.attn_splits.byte_len()
    }
}

fn scratch_bytes(dims: &Dims) -> Result<usize, DeviceError> {
    // x, norm, norm2, proj, sc_conv: five hidden-sized vectors.
    // q, q_normed, attn_out, gate: four max_q_dim-sized vectors.
    // k, v, k_normed: three max_kv_stride-sized vectors.
    // sc_proj: 3*hidden.
    // Decode partials: one weighted-V row per (query head, chunk) plus a max and
    // a sum per head and chunk.
    let mut f32_elems = 5 * dims.hidden
        + 4 * dims.max_q_dim
        + 3 * dims.max_kv_stride
        + 3 * dims.max_ffn
        + 3 * dims.hidden
        + dims.vocab
        + 2 * Scratch::quant_blocks(dims)
        + (dims.max_q_dim + 2 * dims.head_count) * DECODE_MAX_CHUNKS
        + dims.max_fused_q_dim;
    if dims.max_delta_conv_dim > 0 {
        f32_elems += 2 * dims.max_delta_conv_dim
            + 2 * dims.max_delta_key_dim
            + 3 * dims.max_delta_value_dim
            + 2 * dims.max_delta_value_heads;
    }
    if dims.has_v_norm {
        f32_elems += dims.max_kv_stride;
    }
    let ple = dims.ple_total();
    if ple > 0 {
        f32_elems += 3 * ple + dims.ple_hidden;
    }
    f32_elems += StreamScratch::planned_f32_elems(
        dims.hidden,
        dims.streams,
        dims.max_stream_rank,
        dims.max_ngram_embed,
    );
    let bf16_elems = dims.max_activation();
    let i32_elems = 3;
    let i8_elems = 2 * Scratch::quant_blocks(dims) * 32;
    let qsa_bytes = QsaScratch::planned_bytes(dims)?;
    Ok(f32_elems * 4 + bf16_elems * 2 + i32_elems * 4 + i8_elems + qsa_bytes)
}

// ---------------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------------

/// The head geometry of a layer that runs attention; `None` for a recurrent
/// (short-conv) layer.
fn attention_shape(layer: &Layer) -> Option<(usize, usize)> {
    if layer.is_recurrent || layer.head_kv == 0 || layer.head_dim == 0 {
        None
    } else {
        Some((layer.head_dim, layer.head_kv))
    }
}

fn dense_ffn_weights(
    layer: &Layer,
    index: usize,
) -> Result<(&Weight, &Weight, &Weight), DeviceError> {
    let up = layer
        .ffn_up
        .as_ref()
        .ok_or_else(|| unsupported(format!("layer {index}: missing dense FFN up weight")))?;
    let gate = layer
        .ffn_gate
        .as_ref()
        .ok_or_else(|| unsupported(format!("layer {index}: missing dense FFN gate weight")))?;
    let down = layer
        .ffn_down
        .as_ref()
        .ok_or_else(|| unsupported(format!("layer {index}: missing dense FFN down weight")))?;
    Ok((up, gate, down))
}

/// The layer whose KV cache this layer reads.
///
/// The engine stores the sharing source as an `Option`, so a missing source
/// means the layer owns its cache.
fn kv_owner(instance: &Instance, index: usize) -> usize {
    instance.layers[index].shared_kv_source.unwrap_or(index)
}

/// KV heads this layer's attention reads, from the source layer when shared.
fn layer_kv_heads(instance: &Instance, index: usize) -> usize {
    let layer = &instance.layers[index];
    layer
        .shared_kv_source
        .and_then(|source| instance.layers.get(source))
        .map_or(layer.head_kv, |owner| owner.head_kv)
}

fn layer_head_count(instance: &Instance, layer: &Layer) -> usize {
    if layer.head_count > 0 {
        layer.head_count
    } else {
        instance.head_count
    }
}

fn dims_of(instance: &Instance) -> Result<Dims, DeviceError> {
    let hidden = instance.config.embedding_length;
    let vocab = instance.config.vocab_size;
    let mut n_head = instance.head_count;
    let mut max_ffn = 0usize;
    let mut max_kv_stride = 0usize;
    let mut max_q_dim = 0usize;
    let mut max_fused_q_dim = 0usize;
    let mut max_delta_key_dim = 0usize;
    let mut max_delta_value_dim = 0usize;
    let mut max_delta_conv_dim = 0usize;
    let mut max_delta_value_heads = 0usize;
    let mut max_gate_concat = 0usize;
    let mut have_attention = false;
    let mut has_v_norm = false;
    let mut max_qsa_heads = 0usize;
    let mut max_qsa_head_dim = 0usize;
    let mut max_qsa_keep = 0usize;
    let mut max_qsa_selected_len = 0usize;
    let mut max_qsa_blocks = 0usize;
    for (index, layer) in instance.layers.iter().enumerate() {
        if layer.moe.is_none() {
            let (ffn_up, _, _) = dense_ffn_weights(layer, index)?;
            max_ffn = max_ffn.max(ffn_up.rows());
        }
        if let Some((head_dim, _)) = attention_shape(layer) {
            have_attention = true;
            let heads = layer_head_count(instance, layer);
            n_head = n_head.max(heads);
            let q_dim = heads * head_dim;
            max_q_dim = max_q_dim.max(q_dim);
            if layer.fused_q_gate {
                max_fused_q_dim = max_fused_q_dim.max(2 * q_dim);
            }
            max_kv_stride = max_kv_stride.max(layer_kv_heads(instance, index) * head_dim);
            has_v_norm |= layer.apply_v_norm;
        }
        if layer.controllers.is_some() {
            max_gate_concat = max_gate_concat.max(2 * hidden);
        }
        if let Some(dn) = &layer.delta_net {
            max_delta_key_dim = max_delta_key_dim.max(dn.key_dim);
            max_delta_value_dim = max_delta_value_dim.max(dn.value_dim);
            max_delta_conv_dim = max_delta_conv_dim.max(2 * dn.key_dim + dn.value_dim);
            max_delta_value_heads = max_delta_value_heads.max(dn.num_value_heads);
        }
        if let Some(qsa) = &layer.qsa_indexer {
            let keep = qsa.budget / qsa.compress_ratio;
            max_qsa_heads = max_qsa_heads.max(qsa.heads);
            max_qsa_head_dim = max_qsa_head_dim.max(qsa.head_dim);
            max_qsa_keep = max_qsa_keep.max(keep);
            max_qsa_selected_len = max_qsa_selected_len.max(qsa.budget + qsa.compress_ratio - 1);
            max_qsa_blocks =
                max_qsa_blocks.max((instance.max_context / qsa.compress_ratio).max(keep + 1));
        }
    }
    if !have_attention {
        return Err(unsupported("model has no attention layers"));
    }
    if instance.layers.is_empty() {
        return Err(unsupported("model has no decoder layers"));
    }
    if max_ffn == 0 {
        // Every layer is routed (MoE); keep dense FFN scratch non-empty.
        max_ffn = 1;
    }
    let (ple_hidden, ple_layer_count) = match &instance.gemma4_per_layer {
        Some(per_layer) => (per_layer.hidden_size, per_layer.layer_count),
        None => (0, 0),
    };
    let (streams, max_stream_rank, max_ngram_embed) = stream_dims(instance);
    Ok(Dims {
        hidden,
        vocab,
        max_ffn,
        head_count: n_head,
        max_q_dim,
        max_fused_q_dim,
        max_kv_stride,
        max_delta_key_dim,
        max_delta_value_dim,
        max_delta_conv_dim,
        max_delta_value_heads,
        ple_hidden,
        ple_layer_count,
        max_gate_concat,
        has_v_norm,
        streams,
        max_stream_rank,
        max_ngram_embed,
        max_qsa_heads,
        max_qsa_head_dim,
        max_qsa_keep,
        max_qsa_selected_len,
        max_qsa_blocks,
        max_context: instance.max_context,
    })
}

/// Reject anything the device path does not execute, before any allocation.
fn validate_supported(
    instance: &Instance,
    kv_type: DeviceKvType,
    placement: MoePlacement,
    loop_passes: usize,
) -> Result<(), DeviceError> {
    let config = &instance.config;
    let is_block = looped::is_block_residual_model(instance);
    if is_block {
        if instance.attention_residual_output_query.is_none() {
            return Err(unsupported(
                "block-residual model has no final output residual query",
            ));
        }
        let layers = instance.layers.len();
        if config.loop_layer_start > config.loop_layer_end || config.loop_layer_end > layers {
            return Err(unsupported("invalid loop layer range"));
        }
        if loop_passes > 1 && instance.message_queries.is_none() {
            return Err(unsupported(
                "looped passes require cross-pass message queries",
            ));
        }
    } else {
        if instance.embedding_norm.is_some() {
            return Err(unsupported("embedding norm"));
        }
        if instance.attention_residual_output_query.is_some() {
            return Err(unsupported("block-attention output residual query"));
        }
        if instance.message_queries.is_some() {
            return Err(unsupported("cross-pass loop message queries"));
        }
        if config.block_residual_layers > 0 {
            return Err(unsupported("block-attention residuals"));
        }
        if config.loop_passes_max > 1 || config.loop_layer_start != config.loop_layer_end {
            return Err(unsupported("looped decoder passes"));
        }
        if config.qk_l2_clip_threshold != 0.0 {
            return Err(unsupported("query/key L2 clipping"));
        }
        if config.rel_l2_clip_threshold != 0.0 {
            return Err(unsupported("relative-bias L2 clipping"));
        }
        if config.log_scaling_alpha != 0.0 {
            return Err(unsupported("position log scaling"));
        }
        if config.d_rel > 0 {
            return Err(unsupported("relative-position attention bias"));
        }
    }
    if config.unpadded_vocab_size > config.vocab_size {
        return Err(unsupported("unpadded vocabulary exceeds vocab size"));
    }
    if config.attention_in_multiplier != 0.0 && config.attention_in_multiplier != 1.0 {
        return Err(unsupported("attention input multiplier"));
    }
    if config.attention_out_multiplier != 0.0 && config.attention_out_multiplier != 1.0 {
        return Err(unsupported("attention output multiplier"));
    }
    if config.ssm_in_multiplier != 0.0 && config.ssm_in_multiplier != 1.0 {
        return Err(unsupported("SSM input multiplier"));
    }
    if config.ssm_out_multiplier != 0.0 && config.ssm_out_multiplier != 1.0 {
        return Err(unsupported("SSM output multiplier"));
    }
    if config.mamba_inner > 0
        || config.mamba_head_count > 0
        || config.mamba_head_dim > 0
        || config.mamba_d_state > 0
        || config.mamba_groups > 0
        || config.mamba_conv_channels > 0
        || config.mamba_conv_kernel > 0
    {
        return Err(unsupported("Mamba state-space configuration"));
    }
    parse_ffn_activation(&config.hidden_act)?;
    if !instance.mu_p_scale.is_finite() {
        return Err(unsupported("non-finite mu_p scale"));
    }
    if !instance.rms_epsilon.is_finite()
        || !config.embedding_multiplier.is_finite()
        || !config.lm_head_multiplier.is_finite()
        || !config.final_logit_softcap.is_finite()
        || !config.attn_logit_softcap.is_finite()
        || !config.residual_scale.is_finite()
    {
        return Err(unsupported("non-finite model scaling parameter"));
    }
    let hidden = config.embedding_length;
    let n_head = instance.head_count;
    if hidden == 0 || config.vocab_size == 0 || n_head == 0 || instance.max_context == 0 {
        return Err(unsupported(
            "model dimensions and context length must be positive",
        ));
    }
    let mut have_attention = false;
    for (index, layer) in instance.layers.iter().enumerate() {
        let what = |detail: &str| unsupported(format!("layer {index}: {detail}"));
        if let Some(moe) = &layer.moe
            && placement == MoePlacement::DeviceOnly
            && !supports_device_moe(moe, hidden)
        {
            return Err(what("mixture-of-experts FFN"));
        }
        if layer.mamba.is_some() {
            return Err(what("Mamba block"));
        }
        if layer.gemma4_moe.is_some() {
            return Err(what("Gemma 4 MoE block"));
        }
        // The rounded FFN block (BF16 activation rounding, per-layer inputs,
        // layer scale) runs the dense FFN only.
        if layer.moe.is_some()
            && (layer.round_activations_bf16
                || layer.gemma4_ple.is_some()
                || layer.layer_scale != 1.0)
        {
            return Err(what("BF16-rounded FFN block with a routed FFN"));
        }
        if !is_block {
            if layer.block_residual.is_some() {
                return Err(what("block-attention residual"));
            }
            if layer.relative_bias.is_some() {
                return Err(what("relative-position attention bias"));
            }
            if layer.attn_sink.is_some() {
                return Err(what("attention sink"));
            }
            if layer.q_l2_clip.is_some() {
                return Err(what("query L2 clipping"));
            }
            if layer.key_input_norm.is_some() || layer.value_input_norm.is_some() {
                return Err(what("separate key/value input norms"));
            }
            if layer.key_conv.is_some()
                || layer.value_conv.is_some()
                || layer.post_attn_conv.is_some()
                || layer.post_ffn_conv.is_some()
            {
                return Err(what("depthwise attention/FFN convolution"));
            }
            if layer.controllers.is_some() {
                return Err(what("loop message gate controllers"));
            }
        }
        if !layer.layer_scale.is_finite() {
            return Err(what("non-finite per-layer residual scalar"));
        }
        // An empty activation means the loader did not populate it; the
        // engine's dense FFN defaults to SiLU in that case.
        parse_ffn_activation(&layer.ffn_activation)?;
        if let Some((attn_norm, ffn_norm)) = layer.single_norms()
            && (attn_norm.len() != hidden || ffn_norm.len() != hidden)
        {
            return Err(what("norm width differs from hidden size"));
        }
        for norm in [&layer.post_attn_norm, &layer.post_ffn_norm]
            .into_iter()
            .flatten()
        {
            if norm.len() != hidden {
                return Err(what("sandwich norm width differs from hidden size"));
            }
        }
        if layer.moe.is_none() {
            let (ffn_up, ffn_gate, ffn_down) = dense_ffn_weights(layer, index)?;
            let width = ffn_up.rows();
            if width == 0 {
                return Err(what("dense FFN width is zero"));
            }
            check_weight_shape(ffn_up, hidden, width, "ffn_up")?;
            check_weight_shape(ffn_gate, hidden, width, "ffn_gate")?;
            check_weight_shape(ffn_down, width, hidden, "ffn_down")?;
            require_device_weight(ffn_up, &format!("layer {index} ffn_up"))?;
            require_device_weight(ffn_gate, &format!("layer {index} ffn_gate"))?;
            require_device_weight(ffn_down, &format!("layer {index} ffn_down"))?;
        }

        if layer.is_recurrent {
            if layer.short_conv.is_some() && layer.delta_net.is_some() {
                return Err(what(
                    "recurrent layer carries both short-conv and DeltaNet weights",
                ));
            }
            if layer.wq.is_some()
                || layer.wk.is_some()
                || layer.wv.is_some()
                || layer.wo.is_some()
                || layer.attn_gate.is_some()
                || layer.fused_q_gate
                || layer.qsa_indexer.is_some()
            {
                return Err(what("recurrent layer also carries attention weights"));
            }
            if let Some(conv) = &layer.short_conv {
                validate_shortconv(conv, hidden, &what)?;
                require_device_weight(&conv.in_proj, &format!("layer {index} shortconv in_proj"))?;
                require_device_weight(
                    &conv.out_proj,
                    &format!("layer {index} shortconv out_proj"),
                )?;
            } else if let Some(dn) = &layer.delta_net {
                validate_delta_net(dn, hidden, index, &what)?;
            } else {
                return Err(what(
                    "recurrent layer has no short-conv or DeltaNet weights",
                ));
            }
            continue;
        }

        // Attention layer.
        if layer.short_conv.is_some() || layer.delta_net.is_some() {
            return Err(what(
                "attention layer also carries short-conv or DeltaNet weights",
            ));
        }
        let attn_type = layer.attn_type.trim().to_ascii_lowercase();
        if !attn_type.is_empty()
            && attn_type != "full_attention"
            && attn_type != "sliding_attention"
            && attn_type != "indexed_attention"
            && attn_type != "attention"
        {
            return Err(what(&format!(
                "unsupported attention type {:?}",
                layer.attn_type
            )));
        }
        let (head_dim, _) =
            attention_shape(layer).ok_or_else(|| what("attention layer has no head shape"))?;
        // A sharing consumer reads the source's cache, so its KV geometry is
        // the source's, as in the reference's `attn_params`.
        if let Some(source) = layer.shared_kv_source {
            if source >= index {
                return Err(what("shared KV source is not an earlier layer"));
            }
            let owner = &instance.layers[source];
            if owner.shared_kv_source.is_some() {
                return Err(what("shared KV source is itself a consumer"));
            }
            if owner.head_dim != head_dim {
                return Err(what("shared KV source head dimension differs"));
            }
        }
        let layer_heads = layer_head_count(instance, layer);
        let kv_heads = layer_kv_heads(instance, index);
        let kv_stride = kv_heads * head_dim;
        if head_dim == 0 || kv_heads == 0 || !layer_heads.is_multiple_of(kv_heads) {
            return Err(what("head count is not a multiple of the KV head count"));
        }
        if is_block {
            looped::validate_block_layer(instance, index, layer, layer_heads, kv_stride)?;
        }
        if layer.kv_head_dim != 0 && layer.kv_head_dim != head_dim {
            return Err(what("KV head dimension differs from the head dimension"));
        }
        if !layer.attn_scale.is_finite() {
            return Err(what("non-finite attention scale"));
        }
        if !layer.no_rope && !head_dim.is_multiple_of(2) {
            return Err(what("head dimension is odd, so RoPE cannot rotate it"));
        }
        let (inv_freq, _) = layer.rope(instance);
        if inv_freq.len() * 2 > head_dim {
            return Err(what("RoPE table does not fit the head dimension"));
        }
        if !is_block
            && instance.layers[kv_owner(instance, index)]
                .attn_cache
                .cache_len()
                == 0
        {
            return Err(what("attention layer has no KV cache capacity"));
        }
        // The mixed-cache attention kernels index Q8 scale strips by
        // `head_dim / 32` per head and `kv_stride / 32` per row.
        if kv_type == DeviceKvType::Q8
            && (!head_dim.is_multiple_of(32) || !kv_stride.is_multiple_of(32))
        {
            return Err(what(
                "Q8 KV cache requires head_dim and kv_stride to be multiples of 32",
            ));
        }
        have_attention = true;
        let wq = layer.wq.as_ref().ok_or_else(|| what("missing q_proj"))?;
        let wk = layer.wk.as_ref().ok_or_else(|| what("missing k_proj"))?;
        let wo = layer.wo.as_ref().ok_or_else(|| what("missing o_proj"))?;
        if let Some(wv) = &layer.wv {
            check_weight_shape(wv, hidden, kv_stride, "v_proj")?;
            require_device_weight(wv, &format!("layer {index} v_proj"))?;
        } else if !layer.value_from_key {
            return Err(what("missing v_proj"));
        }
        let want_q_rows = if layer.fused_q_gate {
            2 * layer_heads * head_dim
        } else {
            layer_heads * head_dim
        };
        if layer.fused_q_gate && layer.attn_gate.is_some() {
            return Err(what(
                "fused Q+gate and standalone attention gate are both present",
            ));
        }
        check_weight_shape(wq, hidden, want_q_rows, "q_proj")?;
        check_weight_shape(wk, hidden, kv_stride, "k_proj")?;
        check_weight_shape(wo, layer_heads * head_dim, hidden, "o_proj")?;
        for (weight, name) in [(wq, "q_proj"), (wk, "k_proj"), (wo, "o_proj")] {
            require_device_weight(weight, &format!("layer {index} {name}"))?;
        }
        if let Some(norm) = &layer.attn_q_norm
            && norm.len() != head_dim
        {
            return Err(what("Q norm width differs from head dimension"));
        }
        if let Some(norm) = &layer.attn_k_norm
            && norm.len() != head_dim
        {
            return Err(what("K norm width differs from head dimension"));
        }
        for (bias, width, name) in [
            (layer.wq_bias.as_ref(), layer_heads * head_dim, "q bias"),
            (layer.wk_bias.as_ref(), kv_stride, "k bias"),
            (layer.wv_bias.as_ref(), kv_stride, "v bias"),
        ] {
            if let Some(bias) = bias
                && bias.len() != width
            {
                return Err(what(&format!("{name} width differs from its projection")));
            }
        }
        if let Some(gate) = &layer.attn_gate {
            if gate.rows() != layer_heads && gate.rows() != layer_heads * head_dim {
                return Err(what(
                    "attention gate has neither one row per head nor one per element",
                ));
            }
            check_weight_shape(gate, hidden, gate.rows(), "attn_gate")?;
            require_device_weight(gate, &format!("layer {index} attn_gate"))?;
        }
        if let Some(qsa) = &layer.qsa_indexer {
            if layer.shared_kv_source.is_some() {
                return Err(what("shared-KV consumer layer carries QSA indexer"));
            }
            if layer.attn_window > 0 {
                return Err(what("sliding-window QSA is unsupported"));
            }
            if qsa.compress_ratio == 0 || qsa.budget < qsa.compress_ratio {
                return Err(what("QSA budget must cover compress_ratio"));
            }
            if !qsa.budget.is_multiple_of(qsa.compress_ratio) {
                return Err(what("QSA budget is not a multiple of compress_ratio"));
            }
            if qsa.heads == 0 || qsa.head_dim == 0 {
                return Err(what("QSA head count and head_dim must be positive"));
            }
            check_weight_shape(
                &qsa.qk_proj,
                hidden,
                (qsa.heads + 1) * qsa.head_dim,
                "qsa.qk_proj",
            )?;
            require_device_weight(&qsa.qk_proj, &format!("layer {index} qsa.qk_proj"))?;
            if qsa.q_norm.len() != qsa.head_dim || qsa.k_norm.len() != qsa.head_dim {
                return Err(what("QSA norm width differs from QSA head_dim"));
            }
            if qsa.tail.len() != qsa.compress_ratio * qsa.head_dim {
                return Err(what(
                    "QSA tail buffer differs from compress_ratio * head_dim",
                ));
            }
            if !inv_freq.is_empty()
                && (!qsa.head_dim.is_multiple_of(2) || inv_freq.len() * 2 > qsa.head_dim)
            {
                return Err(what("QSA head_dim does not fit RoPE table"));
            }
        }
    }
    if !have_attention {
        return Err(unsupported("model has no attention layers"));
    }
    validate_per_layer_inputs(instance)?;

    require_device_embedding(&instance.embeddings)?;
    if instance.embeddings.cols() != hidden || instance.embeddings.rows() == 0 {
        return Err(shape(
            instance.embeddings.name(),
            "embedding width differs from hidden size",
        ));
    }
    // Tokens are range-checked against the vocabulary only, and the
    // graph-captured gather reads its row from device memory unchecked.
    if instance.embeddings.rows() < config.vocab_size {
        return Err(shape(
            instance.embeddings.name(),
            format!(
                "embedding has {} rows, vocab is {}",
                instance.embeddings.rows(),
                config.vocab_size
            ),
        ));
    }
    require_device_weight(&instance.output, "output projection")?;
    check_weight_shape(
        &instance.output,
        hidden,
        instance.output.rows(),
        "output projection",
    )?;
    if instance.output.rows() != instance.config.vocab_size {
        return Err(shape(
            instance.output.name(),
            format!(
                "output has {} rows, vocab is {}",
                instance.output.rows(),
                instance.config.vocab_size
            ),
        ));
    }
    if is_block && instance.head_input.norm().is_none() {
        return Err(unsupported(
            "stream models do not support block-residual loops",
        ));
    }
    validate_streams(instance)?;
    if let Some(output_norm) = instance.head_input.norm()
        && output_norm.len() != hidden
    {
        return Err(shape(
            &output_norm.name,
            "output norm width differs from hidden size",
        ));
    }
    Ok(())
}

/// The Gemma 4 per-layer input model, when the container declares one.
fn validate_per_layer_inputs(instance: &Instance) -> Result<(), DeviceError> {
    let Some(per_layer) = &instance.gemma4_per_layer else {
        for (index, layer) in instance.layers.iter().enumerate() {
            if layer.gemma4_ple.is_some() {
                return Err(unsupported(format!(
                    "layer {index}: per-layer input without a per-layer model"
                )));
            }
        }
        return Ok(());
    };
    let hidden = instance.config.embedding_length;
    let width = per_layer.hidden_size;
    let count = per_layer.layer_count;
    if width == 0 || count == 0 {
        return Err(shape(
            "per-layer inputs",
            "zero per-layer width or layer count",
        ));
    }
    if count != instance.layers.len() {
        return Err(shape(
            per_layer.embeddings.name(),
            format!(
                "per-layer model covers {count} layers, the model has {}",
                instance.layers.len()
            ),
        ));
    }
    let total = per_layer.total_size();
    if per_layer.embeddings.cols() != total
        || per_layer.embeddings.rows() != instance.config.vocab_size
    {
        return Err(shape(
            per_layer.embeddings.name(),
            "per-layer embeddings are not [vocab, layers * hidden]",
        ));
    }
    if per_layer.projection.cols() != hidden || per_layer.projection.rows() != total {
        return Err(shape(
            per_layer.projection.name(),
            "per-layer projection is not [layers * hidden, hidden]",
        ));
    }
    if per_layer.projection_norm.len() != width {
        return Err(shape(
            &per_layer.projection_norm.name,
            "per-layer projection norm width differs from the per-layer width",
        ));
    }
    // Decoded a row at a time on the host, like the token embedding.
    require_device_embedding(&per_layer.embeddings)?;
    require_device_weight(&per_layer.projection, "per-layer projection")?;
    for (index, layer) in instance.layers.iter().enumerate() {
        let ple = layer.gemma4_ple.as_ref().ok_or_else(|| {
            unsupported(format!(
                "layer {index}: per-layer model without a per-layer input block"
            ))
        })?;
        if ple.input_gate.cols() != hidden || ple.input_gate.rows() != width {
            return Err(shape(
                ple.input_gate.name(),
                "per-layer input gate is not [per-layer width, hidden]",
            ));
        }
        if ple.projection.cols() != width || ple.projection.rows() != hidden {
            return Err(shape(
                ple.projection.name(),
                "per-layer input projection is not [hidden, per-layer width]",
            ));
        }
        if ple.post_norm.len() != hidden {
            return Err(shape(
                &ple.post_norm.name,
                "per-layer input post norm width differs from hidden size",
            ));
        }
        require_device_weight(
            &ple.input_gate,
            &format!("layer {index} per-layer input gate"),
        )?;
        require_device_weight(&ple.projection, &format!("layer {index} per-layer input"))?;
    }
    Ok(())
}

fn validate_shortconv(
    conv: &mantle_engine::runtime::ShortConvLayer,
    hidden: usize,
    what: &impl Fn(&str) -> DeviceError,
) -> Result<(), DeviceError> {
    if conv.kernel.cols == 0 {
        return Err(what("short-conv kernel length is zero"));
    }
    if conv.kernel.rows != hidden {
        return Err(what(
            "short-conv kernel channel count differs from hidden size",
        ));
    }
    let state_want = (conv.kernel.cols - 1)
        .checked_mul(hidden)
        .ok_or_else(|| what("short-conv state size overflows"))?;
    if conv.state.len() != state_want {
        return Err(what("short-conv state has the wrong length"));
    }
    if conv.in_proj.rows() != 3 * hidden
        || conv.in_proj.cols() != hidden
        || conv.out_proj.rows() != hidden
        || conv.out_proj.cols() != hidden
    {
        return Err(what("short-conv projection shape differs from hidden size"));
    }
    Ok(())
}

fn validate_delta_net(
    dn: &DeltaNetLayer,
    hidden: usize,
    index: usize,
    what: &impl Fn(&str) -> DeviceError,
) -> Result<(), DeviceError> {
    if dn.num_key_heads == 0
        || dn.num_value_heads == 0
        || dn.head_key_dim == 0
        || dn.head_value_dim == 0
        || !dn.num_value_heads.is_multiple_of(dn.num_key_heads)
    {
        return Err(what("DeltaNet head configuration is invalid"));
    }
    if dn.key_dim != dn.num_key_heads * dn.head_key_dim
        || dn.value_dim != dn.num_value_heads * dn.head_value_dim
    {
        return Err(what("DeltaNet key/value dimension product mismatch"));
    }
    let conv_dim = 2 * dn.key_dim + dn.value_dim;
    if dn.conv.cols == 0
        || dn.conv.rows != conv_dim
        || dn.conv.data.len() != conv_dim * dn.conv.cols
    {
        return Err(what("DeltaNet convolution kernel shape is invalid"));
    }
    let conv_state_want = (dn.conv.cols - 1)
        .checked_mul(conv_dim)
        .ok_or_else(|| what("DeltaNet conv state size overflows"))?;
    if dn.conv_state.len() != conv_state_want {
        return Err(what("DeltaNet conv state has the wrong length"));
    }
    let rec_state_want = dn
        .num_value_heads
        .checked_mul(dn.head_key_dim)
        .and_then(|v| v.checked_mul(dn.head_value_dim))
        .ok_or_else(|| what("DeltaNet recurrent state size overflows"))?;
    if dn.recurrent_state.len() != rec_state_want {
        return Err(what("DeltaNet recurrent state has the wrong length"));
    }
    if dn.norm.len() != dn.head_value_dim
        || dn.a_log.len() != dn.num_value_heads
        || dn.dt_bias.len() != dn.num_value_heads
    {
        return Err(what("DeltaNet norm or gate vector length mismatch"));
    }
    for (weight, cols, rows, name) in [
        (&dn.qkv_proj, hidden, conv_dim, "delta_qkv_proj"),
        (&dn.z_proj, hidden, dn.value_dim, "delta_z_proj"),
        (&dn.a_proj, hidden, dn.num_value_heads, "delta_a_proj"),
        (&dn.b_proj, hidden, dn.num_value_heads, "delta_b_proj"),
        (&dn.out_proj, dn.value_dim, hidden, "delta_out_proj"),
    ] {
        check_weight_shape(weight, cols, rows, name)?;
        require_device_weight(weight, &format!("layer {index} {name}"))?;
    }
    Ok(())
}

fn check_weight_shape(
    weight: &Weight,
    cols: usize,
    rows: usize,
    name: &str,
) -> Result<(), DeviceError> {
    if weight.cols() != cols || weight.rows() != rows {
        return Err(shape(
            weight.name(),
            format!(
                "{name} is [{}, {}], want [{rows}, {cols}]",
                weight.rows(),
                weight.cols()
            ),
        ));
    }
    Ok(())
}

/// Validate that a weight family can be made resident.
fn require_device_weight(weight: &Weight, name: &str) -> Result<(), DeviceError> {
    match weight {
        Weight::Dense { mat, .. } => match mat.dtype {
            ModelDType::BF16 | ModelDType::F32 => Ok(()),
            other => Err(unsupported(format!(
                "{name}: dense dtype {other} is not BF16 or F32"
            ))),
        },
        Weight::Quant {
            name: tensor,
            cache,
            mat,
        } => {
            let rows = mat.rows;
            let cols = mat.cols;
            let bpr = cache.blocks_per_row;
            let want_q = rows
                .checked_mul(bpr)
                .and_then(|v| v.checked_mul(32))
                .ok_or_else(|| quant_error(tensor, "cache size overflows"))?;
            let want_scales = rows
                .checked_mul(bpr)
                .ok_or_else(|| quant_error(tensor, "cache size overflows"))?;
            if bpr * 32 < cols {
                return Err(quant_error(tensor, "cache blocks do not cover the columns"));
            }
            if cache.q.len() < want_q || cache.scales.len() < want_scales {
                return Err(quant_error(tensor, "quant cache is the wrong length"));
            }
            Ok(())
        }
        Weight::Packed4 {
            name: tensor, mat, ..
        }
        | Weight::QuantRaw { name: tensor, mat } => match mat.dtype {
            ModelDType::Q4 | ModelDType::K4 | ModelDType::K6 | ModelDType::Q8 => Ok(()),
            other if other.is_nq() || other.is_tq() => Ok(()),
            other => Err(unsupported(format!(
                "{tensor}: raw quantized dtype {other} is not q4, k4, k6, q8, nq4 or tq"
            ))),
        },
    }
}

/// The embedding may be dense or quantized; it is decoded one row at a time.
fn require_device_embedding(weight: &Weight) -> Result<(), DeviceError> {
    match weight {
        Weight::Dense { mat, .. } => match mat.dtype {
            ModelDType::BF16 | ModelDType::F32 => Ok(()),
            other => Err(unsupported(format!(
                "{}: embedding dtype {other} is not BF16 or F32",
                weight.name()
            ))),
        },
        Weight::Quant { .. } | Weight::Packed4 { .. } | Weight::QuantRaw { .. } => {
            // `dequantize_row` handles every block family.
            Ok(())
        }
    }
}

/// How the device gathers rows of a resident embedding table, and its blocks
/// per row.
fn embedding_format(table: &Resident) -> Result<(EmbeddingFormat, usize), DeviceError> {
    match table.layout {
        ResidentLayout::DenseBf16 => Ok((EmbeddingFormat::Bf16, 0)),
        ResidentLayout::DenseF32 => Ok((EmbeddingFormat::F32, 0)),
        ResidentLayout::CachedInt8 { blocks_per_row } => {
            Ok((EmbeddingFormat::CachedInt8, blocks_per_row))
        }
        ResidentLayout::RawK4 { blocks_per_row } => Ok((EmbeddingFormat::K4, blocks_per_row)),
        ResidentLayout::RawQ4 { .. } | ResidentLayout::RawTable { .. } => {
            Err(unsupported(format!(
                "{}: no device row decoder for this embedding layout",
                table.name
            )))
        }
    }
}

fn gather_embedding_row_inner(
    cuda: &Cuda,
    table: &Resident,
    token: Option<usize>,
    step_meta: Option<&DeviceBuffer>,
    out: &mut DeviceBuffer,
    multiplier: f32,
    mu_p: f32,
) -> Result<(), DeviceError> {
    let (format, blocks_per_row) = embedding_format(table)?;
    let embed = EmbeddingTable {
        format,
        data: &table.buffers.primary,
        scales: table.buffers.scales.as_deref(),
        sub_scales: table.buffers.sub_scales.as_deref(),
        rows: table.rows,
        cols: table.cols,
        stride: table.stride,
        blocks_per_row,
    };
    match (token, step_meta) {
        (None, Some(meta)) => {
            embed_gather_dev(cuda, &embed, meta, out, multiplier, mu_p).map_err(DeviceError::from)
        }
        (Some(tok), None) => {
            embed_gather(cuda, &embed, tok, out, multiplier, mu_p).map_err(DeviceError::from)
        }
        _ => Err(shape("embed", "invalid token selector")),
    }
}

/// Gathers row `token` of a resident embedding table into `out`.
fn gather_embedding_row(
    cuda: &Cuda,
    table: &Resident,
    token: usize,
    out: &mut DeviceBuffer,
    multiplier: f32,
    mu_p: f32,
) -> Result<(), DeviceError> {
    gather_embedding_row_inner(cuda, table, Some(token), None, out, multiplier, mu_p)
}

/// Gathers the row indexed by `step_meta[0]` of a resident embedding table into `out`.
fn gather_embedding_row_dev(
    cuda: &Cuda,
    table: &Resident,
    step_meta: &DeviceBuffer,
    out: &mut DeviceBuffer,
    multiplier: f32,
    mu_p: f32,
) -> Result<(), DeviceError> {
    gather_embedding_row_inner(cuda, table, None, Some(step_meta), out, multiplier, mu_p)
}

/// Whether the device can dequantize a row of this embedding table itself.
/// A q4 or level-table payload has no device row decoder and keeps the host
/// path.
fn embedding_gatherable(weight: &Weight) -> bool {
    match weight {
        Weight::Dense { mat, .. } => matches!(mat.dtype, ModelDType::BF16 | ModelDType::F32),
        Weight::Quant { .. } => true,
        Weight::Packed4 { mat, .. } | Weight::QuantRaw { mat, .. } => {
            matches!(
                raw_quant_residency(weight, mat),
                Ok((
                    ResidentLayout::RawK4 { .. } | ResidentLayout::CachedInt8 { .. },
                    _
                ))
            )
        }
    }
}

#[cfg(test)]
fn planned_weight_bytes(instance: &Instance) -> Result<usize, DeviceError> {
    let all_host = vec![false; instance.layers.len()];
    planned_weight_bytes_with(instance, false, &all_host, &all_host)
}

/// Planned resident matrix bytes, plus the token embedding table when it is
/// resident (a tied table adds nothing) and any on-device MoE shared experts.
fn planned_weight_bytes_with(
    instance: &Instance,
    resident_embedding: bool,
    moe_on_device: &[bool],
    shared_on_device: &[bool],
) -> Result<usize, DeviceError> {
    planned_weight_bytes_inner(
        instance,
        resident_embedding,
        false,
        moe_on_device,
        shared_on_device,
    )
}

fn planned_weight_bytes_inner(
    instance: &Instance,
    resident_embedding: bool,
    resident_markov_w1: bool,
    moe_on_device: &[bool],
    shared_on_device: &[bool],
) -> Result<usize, DeviceError> {
    let mut seen: HashMap<(usize, usize, u8), usize> = HashMap::new();
    let mut total = 0usize;
    account_weight(&instance.output, &mut seen, &mut total)?;
    if resident_embedding {
        account_weight(&instance.embeddings, &mut seen, &mut total)?;
    }
    for (index, layer) in instance.layers.iter().enumerate() {
        // A shared-KV consumer never projects K or V, so neither weight is
        // uploaded (see `upload_layer`).
        let owns_kv = layer.shared_kv_source.is_none();
        for weight in [
            layer.wq.as_ref(),
            layer.wo.as_ref(),
            layer.wk.as_ref().filter(|_| owns_kv),
            layer.wv.as_ref().filter(|_| owns_kv),
        ]
        .into_iter()
        .flatten()
        {
            account_weight(weight, &mut seen, &mut total)?;
        }
        if let Some(gate) = &layer.attn_gate {
            account_weight(gate, &mut seen, &mut total)?;
        }
        if let Some(qsa) = &layer.qsa_indexer {
            account_weight(&qsa.qk_proj, &mut seen, &mut total)?;
        }
        if let Some(conv) = &layer.short_conv {
            account_weight(&conv.in_proj, &mut seen, &mut total)?;
            account_weight(&conv.out_proj, &mut seen, &mut total)?;
        }
        if let Some(dn) = &layer.delta_net {
            for weight in [
                &dn.qkv_proj,
                &dn.a_proj,
                &dn.b_proj,
                &dn.z_proj,
                &dn.out_proj,
            ] {
                account_weight(weight, &mut seen, &mut total)?;
            }
        }
        match &layer.moe {
            None => {
                let (ffn_up, ffn_gate, ffn_down) = dense_ffn_weights(layer, index)?;
                account_weight(ffn_up, &mut seen, &mut total)?;
                account_weight(ffn_gate, &mut seen, &mut total)?;
                account_weight(ffn_down, &mut seen, &mut total)?;
            }
            Some(moe) if moe_on_device[index] || shared_on_device[index] => {
                if let Some(shared) = &moe.shared {
                    account_weight(&shared.up, &mut seen, &mut total)?;
                    account_weight(&shared.gate, &mut seen, &mut total)?;
                    account_weight(&shared.down, &mut seen, &mut total)?;
                }
            }
            Some(_) => {}
        }
        if let Some(ple) = &layer.gemma4_ple {
            account_weight(&ple.input_gate, &mut seen, &mut total)?;
            account_weight(&ple.projection, &mut seen, &mut total)?;
        }
        if let Residual::Streams { attn, ffn } = &layer.residual {
            account_mixer_weights(attn, &mut seen, &mut total)?;
            account_mixer_weights(ffn, &mut seen, &mut total)?;
        }
        if let Some(ngram) = &layer.ngram_embed {
            account_ngram_weights(ngram, &mut seen, &mut total)?;
        }
        looped::account_block_layer_weights(layer, &mut seen, &mut total)?;
    }
    if let Some(per_layer) = &instance.gemma4_per_layer {
        account_weight(&per_layer.projection, &mut seen, &mut total)?;
    }
    if let HeadInput::Streams(head) = &instance.head_input {
        account_mixer_weights(head, &mut seen, &mut total)?;
    }
    if let Some(mtp_w) = instance.inkling_mtp.as_deref() {
        mtp::account_mtp_matrices(mtp_w, resident_markov_w1, &mut seen, &mut total)?;
    }
    Ok(total)
}

fn account_weight(
    weight: &Weight,
    seen: &mut HashMap<(usize, usize, u8), usize>,
    total: &mut usize,
) -> Result<(), DeviceError> {
    let (key, bytes) = match weight {
        Weight::Dense { mat, .. } => {
            let layout = match mat.dtype {
                ModelDType::BF16 => ResidentLayout::DenseBf16,
                ModelDType::F32 => ResidentLayout::DenseF32,
                other => {
                    return Err(unsupported(format!(
                        "{}: dense dtype {other} is not BF16 or F32",
                        weight.name()
                    )));
                }
            };
            let elems = mat
                .rows
                .checked_mul(mat.stride)
                .ok_or_else(|| shape(weight.name(), "resident size overflows usize"))?;
            let bytes = elems
                .checked_mul(match layout {
                    ResidentLayout::DenseBf16 => 2,
                    _ => 4,
                })
                .ok_or_else(|| shape(weight.name(), "resident size overflows usize"))?;
            (
                (mat.raw().as_ptr() as usize, mat.raw().len(), layout.tag()),
                bytes,
            )
        }
        Weight::Quant { mat, cache, .. } => {
            let layout = ResidentLayout::CachedInt8 {
                blocks_per_row: cache.blocks_per_row,
            };
            let bytes = cache
                .q
                .len()
                .checked_add(
                    cache
                        .scales
                        .len()
                        .checked_mul(4)
                        .ok_or_else(|| quant_error(weight.name(), "scale size overflows"))?,
                )
                .ok_or_else(|| quant_error(weight.name(), "resident size overflows"))?;
            (
                (mat.raw().as_ptr() as usize, mat.raw().len(), layout.tag()),
                bytes,
            )
        }
        Weight::Packed4 { mat, .. } | Weight::QuantRaw { mat, .. } => {
            let (layout, bytes) = raw_quant_residency(weight, mat)?;
            (
                (mat.raw().as_ptr() as usize, mat.raw().len(), layout.tag()),
                bytes,
            )
        }
    };
    if seen.contains_key(&key) {
        return Ok(());
    }
    seen.insert(key, bytes);
    *total = total
        .checked_add(bytes)
        .ok_or_else(|| shape("residency", "resident size overflows usize"))?;
    Ok(())
}

/// Norms, biases, replicated head norms, RoPE tables, conv kernels and conv
/// state: the resident f32 vectors that are not matrix-shaped. Returns
/// `(bytes, tensor count)` in the same shape the upload path allocates.
fn planned_aux_bytes(
    instance: &Instance,
    moe_on_device: &[bool],
    shared_on_device: &[bool],
    loop_passes: usize,
) -> Result<(usize, usize), DeviceError> {
    let no_routers = vec![false; instance.layers.len()];
    planned_aux_bytes_with(
        instance,
        moe_on_device,
        shared_on_device,
        &no_routers,
        loop_passes,
    )
}

fn planned_aux_bytes_with(
    instance: &Instance,
    moe_on_device: &[bool],
    shared_on_device: &[bool],
    router_on_device: &[bool],
    loop_passes: usize,
) -> Result<(usize, usize), DeviceError> {
    let mut bytes = 0usize;
    let mut count = 0usize;
    fn add_typed(
        bytes: &mut usize,
        count: &mut usize,
        elements: usize,
        elem_bytes: usize,
    ) -> Result<(), DeviceError> {
        *bytes = bytes
            .checked_add(
                elements
                    .checked_mul(elem_bytes)
                    .ok_or_else(|| shape("residency", "auxiliary size overflows usize"))?,
            )
            .ok_or_else(|| shape("residency", "auxiliary size overflows usize"))?;
        *count += 1;
        Ok(())
    }
    if let Some(norm) = instance.head_input.norm() {
        add_typed(&mut bytes, &mut count, norm.len(), 4)?;
    }
    let (stream_aux, stream_count) = planned_stream_aux_bytes(instance)?;
    bytes = bytes
        .checked_add(stream_aux)
        .ok_or_else(|| shape("residency", "stream auxiliary size overflows usize"))?;
    count += stream_count;
    let mut v_ones_sizes: BTreeSet<usize> = BTreeSet::new();
    if let Some(per_layer) = &instance.gemma4_per_layer {
        add_typed(&mut bytes, &mut count, per_layer.projection_norm.len(), 4)?;
    }
    let (loop_aux, loop_count) = looped::planned_looped_aux_bytes(instance, loop_passes)?;
    bytes = bytes
        .checked_add(loop_aux)
        .ok_or_else(|| shape("residency", "auxiliary size overflows usize"))?;
    count += loop_count;
    if let Some(mtp_w) = instance.inkling_mtp.as_deref() {
        let (mtp_aux, mtp_count) = mtp::planned_mtp_aux_bytes(mtp_w);
        bytes = bytes
            .checked_add(mtp_aux)
            .ok_or_else(|| shape("residency", "mtp auxiliary size overflows usize"))?;
        count += mtp_count;
    }
    let hidden = instance.config.embedding_length;
    for (index, layer) in instance.layers.iter().enumerate() {
        if let Some(moe) = &layer.moe {
            if moe_on_device[index] {
                let (moe_bytes, moe_tensors) = planned_device_moe_aux_bytes(moe, hidden)?;
                bytes = bytes
                    .checked_add(moe_bytes)
                    .ok_or_else(|| shape("residency", "device MoE size overflows usize"))?;
                count += moe_tensors;
            } else {
                if router_on_device[index] {
                    let (router_bytes, router_tensors) =
                        DeviceHostRouter::planned_aux_bytes(moe, hidden);
                    bytes = bytes.checked_add(router_bytes).ok_or_else(|| {
                        shape("residency", "device host router size overflows usize")
                    })?;
                    count += router_tensors;
                }
                if shared_on_device[index]
                    && let Some(shared) = &moe.shared
                {
                    let (shared_bytes, shared_tensors) =
                        DeviceSharedFfn::planned_aux_bytes(shared, hidden);
                    let routed_out_bytes = hidden.checked_mul(4).ok_or_else(|| {
                        shape("residency", "host routed output size overflows usize")
                    })?;
                    bytes = bytes
                        .checked_add(shared_bytes)
                        .and_then(|v| v.checked_add(routed_out_bytes))
                        .ok_or_else(|| {
                            shape("residency", "device shared FFN size overflows usize")
                        })?;
                    count += shared_tensors + 1;
                }
            }
        }
        if let Some((attn_norm, ffn_norm)) = layer.single_norms() {
            add_typed(&mut bytes, &mut count, attn_norm.len(), 4)?;
            add_typed(&mut bytes, &mut count, ffn_norm.len(), 4)?;
        }
        if let Some(norm) = &layer.post_attn_norm {
            add_typed(&mut bytes, &mut count, norm.len(), 4)?;
        }
        if let Some(norm) = &layer.post_ffn_norm {
            add_typed(&mut bytes, &mut count, norm.len(), 4)?;
        }
        if let Some(ple) = &layer.gemma4_ple {
            add_typed(&mut bytes, &mut count, ple.post_norm.len(), 4)?;
        }
        if let Some(conv) = &layer.short_conv {
            add_typed(
                &mut bytes,
                &mut count,
                conv.kernel
                    .data
                    .len()
                    .checked_add(conv.state.len())
                    .ok_or_else(|| shape("residency", "conv state size overflows usize"))?,
                4,
            )?;
        }
        if let Some(dn) = &layer.delta_net {
            let total = dn
                .conv
                .data
                .len()
                .checked_add(dn.conv_state.len().max(1))
                .and_then(|v| v.checked_add(dn.norm.len()))
                .and_then(|v| v.checked_add(dn.a_log.len()))
                .and_then(|v| v.checked_add(dn.dt_bias.len()))
                .and_then(|v| v.checked_add(dn.recurrent_state.len()))
                .ok_or_else(|| shape("residency", "DeltaNet aux size overflows usize"))?;
            add_typed(&mut bytes, &mut count, total, 4)?;
        }
        if let Some(norm) = &layer.attn_q_norm {
            add_typed(&mut bytes, &mut count, norm.len(), 4)?;
        }
        if let Some(norm) = &layer.attn_k_norm {
            add_typed(&mut bytes, &mut count, norm.len(), 4)?;
        }
        if let Some(qsa) = &layer.qsa_indexer {
            add_typed(&mut bytes, &mut count, qsa.q_norm.len(), 4)?;
            add_typed(&mut bytes, &mut count, qsa.k_norm.len(), 4)?;
        }
        if layer.apply_v_norm && v_ones_sizes.insert(layer.head_dim) {
            add_typed(&mut bytes, &mut count, layer.head_dim, 4)?;
        }
        for bias in [
            layer.wq_bias.as_ref(),
            layer.wk_bias.as_ref(),
            layer.wv_bias.as_ref(),
        ]
        .into_iter()
        .flatten()
        {
            add_typed(&mut bytes, &mut count, bias.len(), 4)?;
        }
        let (inv_freq, _) = layer.rope(instance);
        // A recurrent layer has no `DeviceAttention`, so it holds no device
        // RoPE table; non-recurrent layers upload the table as f64.
        if !layer.is_recurrent {
            add_typed(&mut bytes, &mut count, inv_freq.len().max(1), 8)?;
        }
    }
    Ok((bytes, count))
}

fn layer_kv_cache_len(
    layer: &Layer,
    max_context: usize,
    is_block: bool,
    extra_ring: usize,
) -> usize {
    let base = layer.attn_cache.cache_len();
    if base > 0 {
        base.min(max_context)
    } else if is_block {
        if layer.attn_type == "sliding_attention" && layer.attn_window > 0 {
            layer
                .attn_window
                .saturating_add(extra_ring)
                .min(max_context)
        } else {
            max_context
        }
    } else {
        0
    }
}

/// Device KV bytes with every cache holding `context` positions (each capped at
/// its own length, so a sliding window stops at the window).
fn planned_kv_bytes(
    instance: &Instance,
    kv_type: DeviceKvType,
    context: usize,
    loop_passes: usize,
) -> Result<usize, DeviceError> {
    planned_kv_rounded(instance, kv_type, context, loop_passes, 1)
}

/// [`planned_kv_bytes`] as the device allocator holds it: every buffer rounded
/// up to [`ALLOC_GRANULE`]. A KV cache is two to four buffers per layer, so the
/// rounding is tens of MiB on a deep model.
fn planned_kv_footprint(
    instance: &Instance,
    kv_type: DeviceKvType,
    context: usize,
    loop_passes: usize,
) -> Result<usize, DeviceError> {
    planned_kv_rounded(instance, kv_type, context, loop_passes, ALLOC_GRANULE)
}

fn planned_kv_rounded(
    instance: &Instance,
    kv_type: DeviceKvType,
    context: usize,
    loop_passes: usize,
    granule: usize,
) -> Result<usize, DeviceError> {
    let overflow = || shape("kv cache", "allocation size overflows usize");
    let is_block = looped::is_block_residual_model(instance);
    let extra_ring = instance
        .inkling_mtp
        .as_deref()
        .map_or(0, |m| m.config.block_size);
    let mut total = 0usize;
    for (index, layer) in instance.layers.iter().enumerate() {
        // A sharing consumer reads its source's cache and allocates nothing.
        if layer.is_recurrent || layer.shared_kv_source.is_some() {
            continue;
        }
        let stride = layer.kv_stride();
        if stride == 0 {
            continue;
        }
        let cache_len = layer_kv_cache_len(layer, context, is_block, extra_ring);
        let elems = cache_len.checked_mul(stride).ok_or_else(overflow)?;
        // k and v are separate buffers, each with its own scales under Q8.
        let buffers: [usize; 4] = match kv_type {
            DeviceKvType::F16 => [elems.checked_mul(2).ok_or_else(overflow)?, 0, 0, 0],
            DeviceKvType::Q8 => {
                if !stride.is_multiple_of(32) {
                    return Err(unsupported(format!(
                        "Q8 KV cache requires kv_stride ({stride}) to be a multiple of 32"
                    )));
                }
                let scales = cache_len
                    .checked_mul(stride / 32)
                    .and_then(|v| v.checked_mul(4))
                    .ok_or_else(overflow)?;
                [elems, scales, 0, 0]
            }
        };
        let per_side = buffers
            .iter()
            .filter(|&&bytes| bytes > 0)
            .try_fold(0usize, |sum, &bytes| {
                sum.checked_add(bytes.div_ceil(granule).checked_mul(granule)?)
            })
            .ok_or_else(overflow)?;
        let mut bytes = per_side.checked_mul(2).ok_or_else(overflow)?;
        if let Some(qsa) = &layer.qsa_indexer {
            let tail_bytes = qsa
                .compress_ratio
                .checked_mul(qsa.head_dim)
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(overflow)?;
            let blocks_bytes = (cache_len / qsa.compress_ratio)
                .max(1)
                .checked_mul(qsa.head_dim)
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(overflow)?;
            let round = |b: usize| b.div_ceil(granule).checked_mul(granule);
            bytes = bytes
                .checked_add(round(tail_bytes).ok_or_else(overflow)?)
                .and_then(|v| v.checked_add(round(blocks_bytes)?))
                .ok_or_else(overflow)?;
        }
        let visits = looped::layer_visit_count(instance, index, loop_passes);
        total = bytes
            .checked_mul(visits)
            .and_then(|v| total.checked_add(v))
            .ok_or_else(overflow)?;
    }
    if let Some(mtp_w) = instance.inkling_mtp.as_deref() {
        let mtp_kv = mtp::planned_mtp_kv_rounded(mtp_w, context, granule)?;
        total = total.checked_add(mtp_kv).ok_or_else(overflow)?;
    }
    Ok(total)
}

/// What the upload path actually allocated for [`planned_aux_bytes`]'s part of
/// the residency report.
fn actual_aux_bytes(
    head_input: &DeviceHeadInput,
    per_layer: Option<&DevicePerLayerInputs>,
    looped_aux: usize,
    layers: &[DeviceLayer],
    v_ones: &HashMap<usize, Rc<DeviceBuffer>>,
) -> usize {
    let mut total = head_input.aux_byte_len();
    if let Some(per_layer) = per_layer {
        total += per_layer.projection_norm.byte_len();
    }
    total += looped_aux;
    for layer in layers {
        total += match &layer.residual {
            DeviceResidual::Single {
                attn_norm,
                ffn_norm,
            } => attn_norm.byte_len() + ffn_norm.byte_len(),
            DeviceResidual::Streams { attn, ffn } => attn.aux_byte_len() + ffn.aux_byte_len(),
        } + layer
            .ngram_embed
            .as_ref()
            .map_or(0, |ngram| ngram.aux_byte_len())
            + layer
                .post_attn_norm
                .as_ref()
                .map_or(0, DeviceBuffer::byte_len)
            + layer
                .post_ffn_norm
                .as_ref()
                .map_or(0, DeviceBuffer::byte_len)
            + layer.ple.as_ref().map_or(0, |ple| ple.post_norm.byte_len())
            + layer
                .block
                .as_deref()
                .map_or(0, looped::DeviceBlockLayer::aux_byte_len);
        match &layer.ffn {
            DeviceFfn::DeviceRouted(routed) => total += routed.aux_byte_len(),
            DeviceFfn::HostRouted(host) => total += host.aux_byte_len(),
            DeviceFfn::Dense(_) => {}
        }
        if let Some(conv) = &layer.short_conv {
            total += conv.kernel.byte_len() + conv.state.byte_len();
        }
        if let Some(dn) = &layer.delta_net {
            total += dn.conv_kernel.byte_len()
                + dn.conv_state.byte_len()
                + dn.norm.byte_len()
                + dn.a_log.byte_len()
                + dn.dt_bias.byte_len()
                + dn.recurrent_state.byte_len();
        }
        if let Some(attention) = &layer.attention {
            total += attention.q_norm.as_ref().map_or(0, DeviceBuffer::byte_len)
                + attention.k_norm.as_ref().map_or(0, DeviceBuffer::byte_len)
                + attention
                    .qsa_indexer
                    .as_ref()
                    .map_or(0, |qsa| qsa.q_norm.byte_len() + qsa.k_norm.byte_len())
                + attention.q_bias.as_ref().map_or(0, DeviceBuffer::byte_len)
                + attention.k_bias.as_ref().map_or(0, DeviceBuffer::byte_len)
                + attention.v_bias.as_ref().map_or(0, DeviceBuffer::byte_len)
                + attention.rope_inv_freq.byte_len();
        }
    }
    // The all-ones V norm vector is shared per head dimension.
    total += v_ones
        .values()
        .map(|buffer| buffer.byte_len())
        .sum::<usize>();
    total
}

type WeightCache = HashMap<(usize, usize, u8), ResidentBuffers>;

/// Uploads an element-order int8 matrix and its f32 block scales, built by
/// `host` only when the weight is not already resident.
fn upload_int8<'a>(
    cuda: &Cuda,
    weight: &Weight,
    mat: &Mat,
    cache: &mut WeightCache,
    blocks_per_row: usize,
    host: impl FnOnce() -> Result<(Cow<'a, [i8]>, Cow<'a, [f32]>), DeviceError>,
) -> Result<Resident, DeviceError> {
    let layout = ResidentLayout::CachedInt8 { blocks_per_row };
    let key = (mat.raw().as_ptr() as usize, mat.raw().len(), layout.tag());
    let buffers = if let Some(buffers) = cache.get(&key) {
        buffers.clone()
    } else {
        let (q_host, scales_host) = host()?;
        let q = cuda.alloc_i8(q_host.len())?;
        q.upload_i8(cuda, &q_host)?;
        let scales = cuda.alloc_f32(scales_host.len())?;
        scales.upload(cuda, &scales_host)?;
        let buffers = ResidentBuffers {
            primary: Rc::new(q),
            scales: Some(Rc::new(scales)),
            sub_scales: None,
        };
        cache.insert(key, buffers.clone());
        buffers
    };
    Ok(Resident::new(
        weight.name(),
        layout,
        mat.rows,
        mat.cols,
        mat.cols,
        buffers,
    ))
}

fn upload_weight(
    cuda: &Cuda,
    weight: &Weight,
    cache: &mut WeightCache,
) -> Result<Resident, DeviceError> {
    match weight {
        Weight::Dense { mat, .. } => {
            let layout = match mat.dtype {
                ModelDType::BF16 => ResidentLayout::DenseBf16,
                ModelDType::F32 => ResidentLayout::DenseF32,
                other => {
                    return Err(unsupported(format!(
                        "{}: dense dtype {other} is not BF16 or F32",
                        weight.name()
                    )));
                }
            };
            let key = (mat.raw().as_ptr() as usize, mat.raw().len(), layout.tag());
            let buffers = if let Some(buffers) = cache.get(&key) {
                buffers.clone()
            } else {
                let dtype = match layout {
                    ResidentLayout::DenseBf16 => DType::BF16,
                    _ => DType::F32,
                };
                let elems = mat
                    .rows
                    .checked_mul(mat.stride)
                    .ok_or_else(|| shape(weight.name(), "resident size overflows usize"))?;
                let bytes = elems
                    .checked_mul(dtype.size())
                    .ok_or_else(|| shape(weight.name(), "resident size overflows usize"))?;
                if mat.raw().len() < bytes {
                    return Err(shape(
                        weight.name(),
                        format!("payload {} bytes, matrix needs {bytes}", mat.raw().len()),
                    ));
                }
                let buffer = cuda.alloc_typed(dtype, elems)?;
                buffer.upload_bytes(cuda, &mat.raw()[..bytes])?;
                let buffers = ResidentBuffers {
                    primary: Rc::new(buffer),
                    scales: None,
                    sub_scales: None,
                };
                cache.insert(key, buffers.clone());
                buffers
            };
            Ok(Resident::new(
                weight.name(),
                layout,
                mat.rows,
                mat.cols,
                mat.stride,
                buffers,
            ))
        }
        Weight::Quant { mat, cache: qc, .. } => {
            upload_int8(cuda, weight, mat, cache, qc.blocks_per_row, || {
                Ok((Cow::Borrowed(&qc.q[..]), Cow::Borrowed(&qc.scales[..])))
            })
        }
        Weight::Packed4 { mat, .. } | Weight::QuantRaw { mat, .. } => {
            let (layout, regions) = raw_quant_regions(weight, mat)?;
            let key = (mat.raw().as_ptr() as usize, mat.raw().len(), layout.tag());
            let buffers = if let Some(buffers) = cache.get(&key) {
                buffers.clone()
            } else if let ResidentLayout::CachedInt8 { blocks_per_row } = layout {
                let (primary, scales) = if mat.dtype == ModelDType::K6 {
                    let sub_scales = regions.sub.ok_or_else(|| {
                        quant_error(weight.name(), "k6 layout missing sub-scales")
                    })?;
                    let super_scales: Vec<u16> = regions
                        .scales
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|chunk| u16::from_le_bytes(*chunk))
                        .collect();
                    let k6 = K6Weights {
                        data: regions.data,
                        super_scales: &super_scales,
                        sub_scales,
                        super_blocks_per_row: blocks_per_row.div_ceil(8),
                    };
                    let total_blocks = mat.rows * blocks_per_row;
                    let mut q_host = vec![0i8; total_blocks * 32];
                    let mut scales_f32 = vec![0.0f32; total_blocks];
                    for row in 0..mat.rows {
                        let q_off = row * blocks_per_row * 32;
                        let s_off = row * blocks_per_row;
                        decode_k6_row(
                            &mut q_host[q_off..q_off + blocks_per_row * 32],
                            &mut scales_f32[s_off..s_off + blocks_per_row],
                            &k6,
                            row,
                            blocks_per_row,
                        );
                    }
                    let primary = cuda.alloc_i8(q_host.len())?;
                    primary.upload_i8(cuda, &q_host)?;
                    let scales = cuda.alloc_f32(scales_f32.len())?;
                    scales.upload(cuda, &scales_f32)?;
                    (primary, scales)
                } else {
                    let primary = cuda.alloc_i8(regions.data.len())?;
                    primary.upload_bytes(cuda, regions.data)?;
                    let scales_f32: Vec<f32> = regions
                        .scales
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|chunk| mcf::fp16_to_f32(u16::from_le_bytes(*chunk)))
                        .collect();
                    let scales = cuda.alloc_f32(scales_f32.len())?;
                    scales.upload(cuda, &scales_f32)?;
                    (primary, scales)
                };
                let buffers = ResidentBuffers {
                    primary: Rc::new(primary),
                    scales: Some(Rc::new(scales)),
                    sub_scales: None,
                };
                cache.insert(key, buffers.clone());
                buffers
            } else {
                let primary = cuda.alloc_u8(regions.data.len())?;
                primary.upload_u8(cuda, regions.data)?;
                let scales = cuda.alloc_f16(regions.scales.len() / 2)?;
                scales.upload_bytes(cuda, regions.scales)?;
                let sub_scales = match regions.sub {
                    Some(sub) => {
                        let buffer = cuda.alloc_u8(sub.len())?;
                        buffer.upload_u8(cuda, sub)?;
                        Some(Rc::new(buffer))
                    }
                    None => None,
                };
                let buffers = ResidentBuffers {
                    primary: Rc::new(primary),
                    scales: Some(Rc::new(scales)),
                    sub_scales,
                };
                cache.insert(key, buffers.clone());
                buffers
            };
            Ok(Resident::new(
                weight.name(),
                layout,
                mat.rows,
                mat.cols,
                mat.cols,
                buffers,
            ))
        }
    }
}

struct RawRegions<'a> {
    data: &'a [u8],
    scales: &'a [u8],
    sub: Option<&'a [u8]>,
}

/// Residency bytes for a raw q4/k4 payload, computed from the shape so a
/// malformed payload is rejected before any allocation.
fn raw_quant_residency(weight: &Weight, mat: &Mat) -> Result<(ResidentLayout, usize), DeviceError> {
    let blocks_per_row = mat
        .cols
        .checked_add(31)
        .ok_or_else(|| quant_error(weight.name(), "block count overflows"))?
        / 32;
    let total_blocks = mat
        .rows
        .checked_mul(blocks_per_row)
        .ok_or_else(|| quant_error(weight.name(), "block count overflows"))?;
    match mat.dtype {
        ModelDType::Q4 => {
            let data_bytes = total_blocks
                .checked_mul(16)
                .ok_or_else(|| quant_error(weight.name(), "q4 data size overflows"))?;
            let scale_bytes = total_blocks
                .checked_mul(2)
                .ok_or_else(|| quant_error(weight.name(), "q4 scale size overflows"))?;
            Ok((
                ResidentLayout::RawQ4 { blocks_per_row },
                data_bytes
                    .checked_add(scale_bytes)
                    .ok_or_else(|| quant_error(weight.name(), "q4 size overflows"))?,
            ))
        }
        ModelDType::K4 => {
            let super_blocks_per_row = blocks_per_row.div_ceil(8);
            let super_count = mat
                .rows
                .checked_mul(super_blocks_per_row)
                .ok_or_else(|| quant_error(weight.name(), "k4 super count overflows"))?;
            let super_bytes = super_count
                .checked_mul(2)
                .ok_or_else(|| quant_error(weight.name(), "k4 super size overflows"))?;
            let data_bytes = total_blocks
                .checked_mul(16)
                .ok_or_else(|| quant_error(weight.name(), "k4 data size overflows"))?;
            let total = super_bytes
                .checked_add(total_blocks)
                .and_then(|v| v.checked_add(data_bytes))
                .ok_or_else(|| quant_error(weight.name(), "k4 size overflows"))?;
            Ok((ResidentLayout::RawK4 { blocks_per_row }, total))
        }
        dtype if dtype.is_nq() || dtype.is_tq() => {
            let format = TableFormat::for_dtype(dtype)
                .ok_or_else(|| quant_error(weight.name(), "dtype has no table format"))?;
            let (scale_bytes, data_bytes) =
                table_region_bytes(weight, mat, format, blocks_per_row)?;
            Ok((
                ResidentLayout::RawTable {
                    blocks_per_row,
                    format,
                },
                data_bytes
                    .checked_add(scale_bytes)
                    .ok_or_else(|| quant_error(weight.name(), "table size overflows"))?,
            ))
        }
        ModelDType::Q8 | ModelDType::K6 => {
            let data_bytes = total_blocks
                .checked_mul(32)
                .ok_or_else(|| quant_error(weight.name(), "int8 data size overflows"))?;
            let scale_bytes = total_blocks
                .checked_mul(4)
                .ok_or_else(|| quant_error(weight.name(), "int8 scale size overflows"))?;
            Ok((
                ResidentLayout::CachedInt8 { blocks_per_row },
                data_bytes
                    .checked_add(scale_bytes)
                    .ok_or_else(|| quant_error(weight.name(), "int8 size overflows"))?,
            ))
        }
        other => Err(unsupported(format!(
            "{}: raw quantized dtype {other} is not q4, k4, k6, q8, nq4 or tq",
            weight.name()
        ))),
    }
}

/// Scale and packed-data bytes of a raw level-table payload.
fn table_region_bytes(
    weight: &Weight,
    mat: &Mat,
    format: TableFormat,
    blocks_per_row: usize,
) -> Result<(usize, usize), DeviceError> {
    let scale_bytes = mat
        .rows
        .checked_mul(mat.cols.div_ceil(format.group()))
        .and_then(|groups| groups.checked_mul(2))
        .ok_or_else(|| quant_error(weight.name(), "table scale size overflows"))?;
    let data_bytes = format
        .data_bytes(mat.rows, blocks_per_row)
        .ok_or_else(|| quant_error(weight.name(), "table data size overflows"))?;
    Ok((scale_bytes, data_bytes))
}

/// Splits a raw q4/k4 payload into its scale, sub-scale and data regions with
/// the expected payload alignment.
fn raw_quant_regions<'a>(
    weight: &Weight,
    mat: &'a Mat,
) -> Result<(ResidentLayout, RawRegions<'a>), DeviceError> {
    let (layout, _) = raw_quant_residency(weight, mat)?;
    let raw = mat.raw();
    let blocks_per_row = layout
        .blocks_per_row()
        .ok_or_else(|| quant_error(weight.name(), "raw layout has no block count"))?;
    let total_blocks = mat
        .rows
        .checked_mul(blocks_per_row)
        .ok_or_else(|| quant_error(weight.name(), "block count overflows"))?;
    let data_bytes = total_blocks
        .checked_mul(16)
        .ok_or_else(|| quant_error(weight.name(), "data size overflows"))?;
    match layout {
        ResidentLayout::RawQ4 { .. } => {
            let scale_bytes = total_blocks
                .checked_mul(2)
                .ok_or_else(|| quant_error(weight.name(), "q4 scale size overflows"))?;
            let data_off = align64(scale_bytes)
                .ok_or_else(|| quant_error(weight.name(), "q4 layout overflows"))?;
            let end = data_off
                .checked_add(data_bytes)
                .ok_or_else(|| quant_error(weight.name(), "q4 layout overflows"))?;
            if end > raw.len() {
                return Err(quant_error(
                    weight.name(),
                    format!("q4 payload {} bytes, layout needs {end}", raw.len()),
                ));
            }
            Ok((
                layout,
                RawRegions {
                    data: &raw[data_off..end],
                    scales: &raw[..scale_bytes],
                    sub: None,
                },
            ))
        }
        ResidentLayout::RawK4 { .. } => {
            let super_blocks_per_row = blocks_per_row.div_ceil(8);
            let super_count = mat
                .rows
                .checked_mul(super_blocks_per_row)
                .ok_or_else(|| quant_error(weight.name(), "k4 super count overflows"))?;
            let super_bytes = super_count
                .checked_mul(2)
                .ok_or_else(|| quant_error(weight.name(), "k4 super size overflows"))?;
            let sub_off = align64(super_bytes)
                .ok_or_else(|| quant_error(weight.name(), "k4 layout overflows"))?;
            let sub_end = sub_off
                .checked_add(total_blocks)
                .ok_or_else(|| quant_error(weight.name(), "k4 layout overflows"))?;
            let data_off = align64(sub_end)
                .ok_or_else(|| quant_error(weight.name(), "k4 layout overflows"))?;
            let end = data_off
                .checked_add(data_bytes)
                .ok_or_else(|| quant_error(weight.name(), "k4 layout overflows"))?;
            if end > raw.len() || sub_end > raw.len() {
                return Err(quant_error(
                    weight.name(),
                    format!("k4 payload {} bytes, layout needs {end}", raw.len()),
                ));
            }
            Ok((
                layout,
                RawRegions {
                    data: &raw[data_off..end],
                    scales: &raw[..super_bytes],
                    sub: Some(&raw[sub_off..sub_end]),
                },
            ))
        }
        ResidentLayout::RawTable { format, .. } => {
            let (scale_bytes, data_bytes) =
                table_region_bytes(weight, mat, format, blocks_per_row)?;
            let data_off = align64(scale_bytes)
                .ok_or_else(|| quant_error(weight.name(), "table layout overflows"))?;
            let end = data_off
                .checked_add(data_bytes)
                .ok_or_else(|| quant_error(weight.name(), "table layout overflows"))?;
            if end > raw.len() {
                return Err(quant_error(
                    weight.name(),
                    format!("table payload {} bytes, layout needs {end}", raw.len()),
                ));
            }
            Ok((
                layout,
                RawRegions {
                    data: &raw[data_off..end],
                    scales: &raw[..scale_bytes],
                    sub: None,
                },
            ))
        }
        ResidentLayout::CachedInt8 { .. } if mat.dtype == ModelDType::K6 => {
            let super_blocks_per_row = blocks_per_row.div_ceil(8);
            let super_count = mat
                .rows
                .checked_mul(super_blocks_per_row)
                .ok_or_else(|| quant_error(weight.name(), "k6 super count overflows"))?;
            let super_bytes = super_count
                .checked_mul(2)
                .ok_or_else(|| quant_error(weight.name(), "k6 super size overflows"))?;
            let sub_off = align64(super_bytes)
                .ok_or_else(|| quant_error(weight.name(), "k6 layout overflows"))?;
            let sub_end = sub_off
                .checked_add(total_blocks)
                .ok_or_else(|| quant_error(weight.name(), "k6 layout overflows"))?;
            let data_off = align64(sub_end)
                .ok_or_else(|| quant_error(weight.name(), "k6 layout overflows"))?;
            let k6_data_bytes = total_blocks
                .checked_mul(K6_BLOCK_BYTES)
                .ok_or_else(|| quant_error(weight.name(), "k6 data size overflows"))?;
            let end = data_off
                .checked_add(k6_data_bytes)
                .ok_or_else(|| quant_error(weight.name(), "k6 layout overflows"))?;
            if end > raw.len() || sub_end > raw.len() {
                return Err(quant_error(
                    weight.name(),
                    format!("k6 payload {} bytes, layout needs {end}", raw.len()),
                ));
            }
            Ok((
                layout,
                RawRegions {
                    data: &raw[data_off..end],
                    scales: &raw[..super_bytes],
                    sub: Some(&raw[sub_off..sub_end]),
                },
            ))
        }
        ResidentLayout::CachedInt8 { .. } => {
            let scale_bytes = total_blocks
                .checked_mul(2)
                .ok_or_else(|| quant_error(weight.name(), "q8 scale size overflows"))?;
            let data_off = align64(scale_bytes)
                .ok_or_else(|| quant_error(weight.name(), "q8 layout overflows"))?;
            let data_bytes = total_blocks
                .checked_mul(32)
                .ok_or_else(|| quant_error(weight.name(), "q8 data size overflows"))?;
            let end = data_off
                .checked_add(data_bytes)
                .ok_or_else(|| quant_error(weight.name(), "q8 layout overflows"))?;
            if end > raw.len() {
                return Err(quant_error(
                    weight.name(),
                    format!("q8 payload {} bytes, layout needs {end}", raw.len()),
                ));
            }
            Ok((
                layout,
                RawRegions {
                    data: &raw[data_off..end],
                    scales: &raw[..scale_bytes],
                    sub: None,
                },
            ))
        }
        _ => Err(quant_error(weight.name(), "raw layout has no region split")),
    }
}

fn align64(value: usize) -> Option<usize> {
    value.checked_add(63).map(|v| v & !63)
}

fn upload_values(cuda: &Cuda, values: &LoadedVec) -> Result<DeviceBuffer, DeviceError> {
    Ok(cuda.alloc_from(&values.values)?)
}

/// A device vector of `len` ones.
fn ones(cuda: &Cuda, len: usize) -> Result<DeviceBuffer, CudaError> {
    cuda.alloc_from(&vec![1.0f32; len])
}

fn upload_conv_kernel(cuda: &Cuda, kernel: &ConvKernel) -> Result<DeviceBuffer, DeviceError> {
    let want = kernel
        .rows
        .checked_mul(kernel.cols)
        .ok_or_else(|| shape(&kernel.name, "conv kernel size overflows usize"))?;
    if kernel.data.len() != want {
        return Err(shape(
            &kernel.name,
            format!("conv kernel has {} values, want {want}", kernel.data.len()),
        ));
    }
    Ok(cuda.alloc_from(&kernel.data)?)
}

fn allocate_kv(
    cuda: &Cuda,
    layer: &Layer,
    max_context: usize,
    kv_type: DeviceKvType,
    is_block: bool,
    extra_ring: usize,
) -> Result<Option<DeviceKv>, DeviceError> {
    let stride = layer.kv_stride();
    // A sharing consumer reads its source's cache and allocates nothing.
    if stride == 0 || layer.is_recurrent || layer.shared_kv_source.is_some() {
        return Ok(None);
    }
    let cache_len = layer_kv_cache_len(layer, max_context, is_block, extra_ring);
    let storage = allocate_kv_storage(cuda, kv_type, cache_len, stride)?;
    let (qsa_tail, qsa_blocks) = match &layer.qsa_indexer {
        Some(qsa) => (
            Some(cuda.alloc_f32(qsa.compress_ratio * qsa.head_dim)?),
            Some(cuda.alloc_f32((cache_len / qsa.compress_ratio).max(1) * qsa.head_dim)?),
        ),
        None => (None, None),
    };
    Ok(Some(DeviceKv {
        storage,
        kv_stride: stride,
        cache_len,
        // The loader shortens a sliding-window layer's cache to its window, so
        // a cache shorter than the run's context limit is a ring by
        // construction. A full-context cache never wraps.
        ring: cache_len < max_context,
        qsa_tail,
        qsa_blocks,
    }))
}

#[allow(clippy::too_many_arguments)]
fn upload_layer(
    cuda: &Cuda,
    instance: &Instance,
    index: usize,
    layer: &Layer,
    moe_on_device: bool,
    router_on_device: bool,
    shared_on_device: bool,
    cache: &mut WeightCache,
    v_ones_cache: &mut HashMap<usize, Rc<DeviceBuffer>>,
) -> Result<DeviceLayer, DeviceError> {
    let ffn = match &layer.moe {
        Some(block) if !moe_on_device => DeviceFfn::HostRouted(Box::new(HostRoutedFfn::new(
            cuda,
            block.clone(),
            instance.config.embedding_length,
            router_on_device,
            shared_on_device,
            cache,
        )?)),
        Some(block) => DeviceFfn::DeviceRouted(Box::new(DeviceRoutedFfn::from_moe(
            cuda,
            block,
            instance.config.embedding_length,
            cache,
        )?)),
        None => {
            let (up, gate, down) = dense_ffn_weights(layer, index)?;
            DeviceFfn::Dense(Box::new(DenseFfn {
                width: up.rows(),
                up: upload_weight(cuda, up, cache)?,
                gate: upload_weight(cuda, gate, cache)?,
                down: upload_weight(cuda, down, cache)?,
            }))
        }
    };
    let block = looped::upload_block_layer(cuda, layer, cache)?;
    let ffn_activation = parse_ffn_activation(&layer.ffn_activation)?;
    let ple = match &layer.gemma4_ple {
        Some(ple) => Some(DevicePleLayer {
            input_gate: upload_weight(cuda, &ple.input_gate, cache)?,
            projection: upload_weight(cuda, &ple.projection, cache)?,
            post_norm: upload_values(cuda, &ple.post_norm)?,
        }),
        None => None,
    };
    // Gemma 4 BF16 rounding: the block rounds activations to BF16 when
    // it has a per-layer input, an MoE block, or a non-unit layer scale.
    let gemma4_round = layer.round_activations_bf16
        || ple.is_some()
        || layer.gemma4_moe.is_some()
        || layer.layer_scale != 1.0;
    let residual = match &layer.residual {
        Residual::Single {
            attn_norm,
            ffn_norm,
        } => DeviceResidual::Single {
            attn_norm: upload_values(cuda, attn_norm)?,
            ffn_norm: upload_values(cuda, ffn_norm)?,
        },
        Residual::Streams { attn, ffn } => DeviceResidual::Streams {
            attn: Box::new(upload_mixer(cuda, attn, cache)?),
            ffn: Box::new(upload_mixer(cuda, ffn, cache)?),
        },
    };
    let ngram_embed = match &layer.ngram_embed {
        Some(ngram) => {
            let streams = match &residual {
                DeviceResidual::Streams { attn, .. } => attn.streams,
                DeviceResidual::Single { .. } => {
                    return Err(unsupported("n-gram PLE block requires residual streams"));
                }
            };
            Some(Box::new(upload_ngram(cuda, ngram, streams, cache)?))
        }
        None => None,
    };
    let post_attn_norm = match &layer.post_attn_norm {
        Some(norm) => Some(upload_values(cuda, norm)?),
        None => None,
    };
    let post_ffn_norm = match &layer.post_ffn_norm {
        Some(norm) => Some(upload_values(cuda, norm)?),
        None => None,
    };

    if layer.is_recurrent {
        if let Some(conv) = &layer.short_conv {
            let exact = shortconv_is_exact(conv);
            return Ok(DeviceLayer {
                residual,
                post_attn_norm,
                post_ffn_norm,
                attention: None,
                short_conv: Some(DeviceShortConv {
                    kernel: upload_conv_kernel(cuda, &conv.kernel)?,
                    state: cuda.alloc_from(&conv.state)?,
                    in_proj: upload_weight(cuda, &conv.in_proj, cache)?,
                    out_proj: upload_weight(cuda, &conv.out_proj, cache)?,
                    embd: conv.kernel.rows,
                    klen: conv.kernel.cols,
                    exact,
                }),
                delta_net: None,
                ngram_embed,
                ffn,
                ffn_activation,
                gemma4_round,
                layer_scale: layer.layer_scale,
                ple,
                block: None,
            });
        }
        let dn = layer.delta_net.as_ref().ok_or_else(|| {
            unsupported(format!("layer {index}: missing recurrent layer weights"))
        })?;
        let conv_state = if dn.conv_state.is_empty() {
            cuda.alloc_from(&[0.0])?
        } else {
            cuda.alloc_from(&dn.conv_state)?
        };
        return Ok(DeviceLayer {
            residual,
            post_attn_norm,
            post_ffn_norm,
            attention: None,
            short_conv: None,
            delta_net: Some(DeviceDeltaNet {
                qkv_proj: upload_weight(cuda, &dn.qkv_proj, cache)?,
                a_proj: upload_weight(cuda, &dn.a_proj, cache)?,
                b_proj: upload_weight(cuda, &dn.b_proj, cache)?,
                z_proj: upload_weight(cuda, &dn.z_proj, cache)?,
                out_proj: upload_weight(cuda, &dn.out_proj, cache)?,
                conv_kernel: upload_conv_kernel(cuda, &dn.conv)?,
                conv_state,
                norm: upload_values(cuda, &dn.norm)?,
                a_log: upload_values(cuda, &dn.a_log)?,
                dt_bias: upload_values(cuda, &dn.dt_bias)?,
                recurrent_state: cuda.alloc_from(&dn.recurrent_state)?,
                num_key_heads: dn.num_key_heads,
                num_value_heads: dn.num_value_heads,
                head_key_dim: dn.head_key_dim,
                head_value_dim: dn.head_value_dim,
                value_dim: dn.value_dim,
                conv_dim: 2 * dn.key_dim + dn.value_dim,
                conv_klen: dn.conv.cols,
                output_gate: dn.output_gate,
            }),
            ngram_embed,
            ffn,
            ffn_activation,
            gemma4_round,
            layer_scale: layer.layer_scale,
            ple,
            block: None,
        });
    }

    let wq = layer
        .wq
        .as_ref()
        .ok_or_else(|| unsupported(format!("layer {index}: missing q_proj")))?;
    let wo = layer
        .wo
        .as_ref()
        .ok_or_else(|| unsupported(format!("layer {index}: missing o_proj")))?;
    // A sharing consumer reads the source's cache and never projects K or V,
    // so those weights stay on the host.
    let kv_source = kv_owner(instance, index);
    let owns_kv = kv_source == index;
    let upload_kv = |weight: &Weight, cache: &mut WeightCache| -> Result<Resident, DeviceError> {
        upload_weight(cuda, weight, cache)
    };
    let wk = match &layer.wk {
        Some(weight) if owns_kv => Some(upload_kv(weight, cache)?),
        _ => None,
    };
    let wv = match &layer.wv {
        Some(weight) if owns_kv => Some(upload_kv(weight, cache)?),
        _ => None,
    };

    let (inv_freq, rope_scale) = layer.rope(instance);
    // The table stays `f64` on the device: RoPE multiplies the position by the
    // inverse frequency, and an `f32` table loses the angle's precision long
    // before the trig does.
    let rope = if inv_freq.is_empty() {
        // A 1-element placeholder keeps the buffer non-empty; `apply_rope`
        // stays false when the table is empty.
        Rc::new(cuda.alloc_from_f64(&[0.0])?)
    } else {
        Rc::new(cuda.alloc_from_f64(inv_freq)?)
    };
    let apply_rope = !layer.no_rope
        && !inv_freq.is_empty()
        && !(instance.rope_local_only && layer.attn_type == "full_attention");
    // The reference's batched gate: `layer.NoRoPE`, or a RoPE-applying layer
    // whose table is empty or longer than half the head dimension.
    let host_applies_rope =
        !layer.no_rope && !(instance.rope_local_only && layer.attn_type == "full_attention");
    let prefill_blocker = if layer.no_rope {
        Some(format!("layer {index}: NoRoPE layer"))
    } else if host_applies_rope && (inv_freq.is_empty() || inv_freq.len() * 2 > layer.head_dim) {
        Some(format!(
            "layer {index}: RoPE table of {} entries does not fit head dimension {}",
            inv_freq.len(),
            layer.head_dim
        ))
    } else {
        None
    };
    let layer_heads = layer_head_count(instance, layer);
    let gate_per_head = !layer.fused_q_gate
        && layer.attn_gate.as_ref().is_some_and(|gate| {
            gate.rows() == layer_heads && layer_heads * layer.head_dim != gate.rows()
        });
    // The zero-tail V norm has no weight vector of its own, so the batched
    // weightless RMSNorm runs with an all-ones weight, shared per head
    // dimension.
    let v_ones = match layer.apply_v_norm {
        true => {
            let buffer = match v_ones_cache.entry(layer.head_dim) {
                std::collections::hash_map::Entry::Occupied(entry) => entry.get().clone(),
                std::collections::hash_map::Entry::Vacant(entry) => {
                    entry.insert(Rc::new(ones(cuda, layer.head_dim)?)).clone()
                }
            };
            Some(buffer)
        }
        false => None,
    };

    Ok(DeviceLayer {
        residual,
        post_attn_norm,
        post_ffn_norm,
        attention: Some(DeviceAttention {
            wq: upload_weight(cuda, wq, cache)?,
            wk,
            wv,
            wo: upload_weight(cuda, wo, cache)?,
            gate: match &layer.attn_gate {
                Some(gate) => Some(upload_weight(cuda, gate, cache)?),
                None => None,
            },
            gate_per_head,
            fused_q_gate: layer.fused_q_gate,
            q_norm: match &layer.attn_q_norm {
                Some(norm) => Some(upload_values(cuda, norm)?),
                None => None,
            },
            k_norm: match &layer.attn_k_norm {
                Some(norm) => Some(upload_values(cuda, norm)?),
                None => None,
            },
            v_ones,
            q_bias: match &layer.wq_bias {
                Some(bias) => Some(upload_values(cuda, bias)?),
                None => None,
            },
            k_bias: match &layer.wk_bias {
                Some(bias) => Some(upload_values(cuda, bias)?),
                None => None,
            },
            v_bias: match &layer.wv_bias {
                Some(bias) => Some(upload_values(cuda, bias)?),
                None => None,
            },
            rope_inv_freq: rope,
            rope_half: inv_freq.len(),
            rope_scale,
            apply_rope,
            head_count: layer_heads,
            head_dim: layer.head_dim,
            q_dim: layer_heads * layer.head_dim,
            kv_heads: layer_kv_heads(instance, index),
            kv_stride: layer_kv_heads(instance, index) * layer.head_dim,
            window: layer.attn_window,
            scale: if layer.attn_scale == 0.0 {
                (1.0 / (layer.head_dim as f64).sqrt()) as f32
            } else {
                layer.attn_scale
            },
            value_from_key: layer.value_from_key,
            kv_source,
            owns_kv,
            prefill_blocker,
            qsa_indexer: match &layer.qsa_indexer {
                Some(qsa) => Some(Box::new(DeviceQsaIndexer {
                    qk_proj: upload_weight(cuda, &qsa.qk_proj, cache)?,
                    q_norm: upload_values(cuda, &qsa.q_norm)?,
                    k_norm: upload_values(cuda, &qsa.k_norm)?,
                    heads: qsa.heads,
                    head_dim: qsa.head_dim,
                    budget: qsa.budget,
                    compress_ratio: qsa.compress_ratio,
                    apply_rope: !inv_freq.is_empty(),
                })),
                None => None,
            },
        }),
        short_conv: None,
        delta_net: None,
        ngram_embed,
        ffn,
        ffn_activation,
        gemma4_round,
        layer_scale: layer.layer_scale,
        ple,
        block,
    })
}

// ---------------------------------------------------------------------------
// Host-side helpers
// ---------------------------------------------------------------------------

/// Copies one dense embedding row into `out`, widening BF16 to f32.
fn copy_dense_row(mat: &Mat, row: usize, out: &mut [f32]) -> Result<(), DeviceError> {
    if row >= mat.rows || out.len() < mat.cols {
        return Err(shape(
            "embedding",
            "row out of range or destination too short",
        ));
    }
    match mat.dtype {
        ModelDType::F32 => {
            let start = row
                .checked_mul(mat.stride)
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| shape("embedding", "row offset overflows"))?;
            let need = mat
                .cols
                .checked_mul(4)
                .ok_or_else(|| shape("embedding", "row size overflows"))?;
            let bytes = mat
                .raw()
                .get(start..start + need)
                .ok_or_else(|| shape("embedding", "row is outside the payload"))?;
            for (slot, chunk) in out.iter_mut().zip(bytes.as_chunks::<4>().0) {
                *slot = f32::from_le_bytes(*chunk);
            }
            Ok(())
        }
        ModelDType::BF16 => {
            let start = row
                .checked_mul(mat.stride)
                .and_then(|v| v.checked_mul(2))
                .ok_or_else(|| shape("embedding", "row offset overflows"))?;
            let need = mat
                .cols
                .checked_mul(2)
                .ok_or_else(|| shape("embedding", "row size overflows"))?;
            let bytes = mat
                .raw()
                .get(start..start + need)
                .ok_or_else(|| shape("embedding", "row is outside the payload"))?;
            for (slot, chunk) in out.iter_mut().zip(bytes.as_chunks::<2>().0) {
                let bits = u16::from_le_bytes(*chunk) as u32;
                *slot = f32::from_bits(bits << 16);
            }
            Ok(())
        }
        other => Err(unsupported(format!(
            "embedding dtype {other} is not BF16 or F32"
        ))),
    }
}

/// A raw-view `QuantMat` for `dequantize_row` (no cache, no repack).
fn quant_view(weight: &Weight) -> Result<QuantMat<'_>, DeviceError> {
    let mat = weight.mat();
    if !matches!(
        mat.dtype,
        ModelDType::Q4 | ModelDType::K4 | ModelDType::K6 | ModelDType::Q8
    ) && !mat.dtype.is_nq()
        && !mat.dtype.is_tq()
    {
        return Err(unsupported(format!(
            "{}: row dequant for dtype {} is outside the device subset",
            weight.name(),
            mat.dtype
        )));
    }
    Ok(QuantMat {
        rows: mat.rows,
        cols: mat.cols,
        dtype: mat.dtype,
        raw: mat.raw(),
        cache: None,
        packed4x8: None,
    })
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use mantle_engine::kv::{AttnCache, KvDtype};
    use mantle_engine::loader::{self, LoadOptions};
    use mantle_engine::model::Mat;
    use mantle_engine::runtime::{
        BlockResidualQueries, ConvKernel, DepthwiseConv, Instance, Layer, LayerControllers,
        LoadedVec, MessageGate, MessageQueries, ModelConfig, RelativeBias, Tower, Weight,
    };
    use mcf::DType as ModelDType;

    use super::{
        BoundedGraphs, Cuda, DeviceError, DeviceKvType, DeviceModel, DeviceOptions, MoePlacement,
        TableFormat, dims_of, graphs_env_enabled, plan_all_moe_residency, planned_aux_bytes,
        planned_device_moe_footprint, planned_kv_bytes, planned_kv_footprint, planned_weight_bytes,
        planned_weight_bytes_with, scratch_bytes, validate_supported,
    };

    #[test]
    fn cuda_graph_env_switch_parses_disable_values() {
        assert!(graphs_env_enabled(None));
        assert!(!graphs_env_enabled(Some("0")));
        assert!(!graphs_env_enabled(Some("false")));
        assert!(!graphs_env_enabled(Some("OFF")));
        assert!(graphs_env_enabled(Some("1")));
        assert!(graphs_env_enabled(Some("true")));
        assert!(graphs_env_enabled(Some("unrecognised")));
    }

    fn tiny_inkling_path() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../oracle/inkling/tiny-model/tiny.mcf")
    }

    fn zero_weight(name: &str, rows: usize, cols: usize) -> Weight {
        let mat = Mat::from_owned(rows, cols, ModelDType::F32, vec![0u8; rows * cols * 4])
            .expect("owned f32 mat");
        Weight::Dense {
            name: name.to_string(),
            mat,
        }
    }

    fn ones_vec(name: &str, len: usize) -> LoadedVec {
        LoadedVec {
            name: name.to_string(),
            dtype: ModelDType::F32,
            values: vec![1.0; len],
        }
    }

    fn static_conv(name: &str, channels: usize, kernel: usize) -> DepthwiseConv {
        DepthwiseConv::Static(ConvKernel {
            name: name.to_string(),
            dtype: ModelDType::F32,
            rows: channels,
            cols: kernel,
            data: vec![0.0; channels * kernel],
        })
    }

    fn message_gate(prefix: &str, hidden: usize, rank: usize) -> MessageGate {
        MessageGate {
            down: zero_weight(&format!("{prefix}.down"), rank, hidden * 2),
            forget: zero_weight(&format!("{prefix}.forget"), hidden, rank),
            gain: zero_weight(&format!("{prefix}.gain"), hidden, rank),
        }
    }

    /// Minimal dense attention instance with parameterized head geometry.
    fn supported_instance_with_heads(
        head_count: usize,
        head_kv: usize,
        head_dim: usize,
    ) -> Instance {
        let hidden = 16;
        let ffn = 32;
        let vocab = 24;
        let max_context = 16;
        let q_dim = head_count * head_dim;
        let kv_stride = head_kv * head_dim;

        let config = ModelConfig {
            arch: "qwen3".to_string(),
            block_count: 1,
            embedding_length: hidden,
            ffn_length: ffn,
            head_count,
            head_dim,
            rotary_dim: head_dim,
            head_count_kv: vec![head_kv],
            rms_epsilon: 1e-6,
            rope_freq_base: 10_000.0,
            rope_freq_base_local: 10_000.0,
            rope_scaling: None,
            context_length: max_context,
            vocab_size: vocab,
            sliding_window: 0,
            block_residual_layers: 0,
            loop_layer_start: 0,
            loop_layer_end: 0,
            loop_passes_max: 0,
            qk_l2_clip_threshold: 0.0,
            rel_l2_clip_threshold: 0.0,
            log_scaling_alpha: 0.0,
            log_scaling_n_floor: 0,
            d_rel: 0,
            unpadded_vocab_size: 0,
            layer_types: vec!["full_attention".to_string()],
            attention_bias: false,
            hidden_act: "silu".to_string(),
            cache_type: KvDtype::F16,
            embedding_multiplier: 0.0,
            lm_head_multiplier: 0.0,
            final_logit_softcap: 0.0,
            attn_logit_softcap: 0.0,
            residual_scale: 1.0,
            attention_in_multiplier: 0.0,
            attention_out_multiplier: 0.0,
            ssm_in_multiplier: 0.0,
            ssm_out_multiplier: 0.0,
            mamba_rms_norm: false,
            mamba_norm_before_gate: false,
            time_step_min: 0.0,
            time_step_max: 0.0,
            time_step_floor: 0.0,
            mamba_inner: 0,
            mamba_head_count: 0,
            mamba_head_dim: 0,
            mamba_d_state: 0,
            mamba_groups: 0,
            mamba_conv_channels: 0,
            mamba_conv_kernel: 0,
            mtp_config: None,
        };

        let layer = Layer {
            index: 0,
            is_recurrent: false,
            head_count,
            head_kv,
            head_dim,
            kv_head_dim: head_dim,
            attn_type: "full_attention".to_string(),
            attn_window: 0,
            attn_scale: 0.5,
            no_rope: false,
            fused_q_gate: false,
            value_from_key: false,
            apply_v_norm: false,
            shared_kv_source: None,
            store_full_kv: false,
            rope_inv_freq: None,
            rope_attn_scale: 1.0,
            layer_scale: 1.0,
            layer_scalar: None,
            ffn_activation: "silu".to_string(),
            round_activations_bf16: false,
            gemma4_ple: None,
            gemma4_moe: None,
            residual: mantle_engine::runtime::Residual::Single {
                attn_norm: ones_vec("layers.0.attn_norm", hidden),
                ffn_norm: ones_vec("layers.0.ffn_norm", hidden),
            },
            post_attn_norm: None,
            post_ffn_norm: None,
            attn_q_norm: None,
            attn_k_norm: None,
            wq: Some(zero_weight("layers.0.wq", q_dim, hidden)),
            wk: Some(zero_weight("layers.0.wk", kv_stride, hidden)),
            wv: Some(zero_weight("layers.0.wv", kv_stride, hidden)),
            wo: Some(zero_weight("layers.0.wo", hidden, q_dim)),
            wq_bias: None,
            wk_bias: None,
            wv_bias: None,
            attn_gate: None,
            block_residual: None,
            relative_bias: None,
            attn_sink: None,
            q_l2_clip: None,
            key_input_norm: None,
            value_input_norm: None,
            key_conv: None,
            value_conv: None,
            post_attn_conv: None,
            post_ffn_conv: None,
            controllers: None,
            short_conv: None,
            delta_net: None,
            ngram_embed: None,
            qsa_indexer: None,
            mamba: None,
            moe: None,
            ffn_up: Some(zero_weight("layers.0.ffn_up", ffn, hidden)),
            ffn_gate: Some(zero_weight("layers.0.ffn_gate", ffn, hidden)),
            ffn_down: Some(zero_weight("layers.0.ffn_down", hidden, ffn)),
            attn_cache: AttnCache::new(KvDtype::F16, kv_stride, max_context),
        };

        Instance {
            config,
            embeddings: zero_weight("embed_tokens", vocab, hidden),
            head_input: mantle_engine::runtime::HeadInput::Norm(ones_vec("output_norm", hidden)),
            output: zero_weight("lm_head", vocab, hidden),
            layers: vec![layer],
            max_context,
            embedding_norm: None,
            attention_residual_output_query: None,
            message_queries: None,
            rms_epsilon: 1e-6,
            head_dim,
            head_count,
            max_head_kv: head_kv,
            max_q_dim: q_dim,
            max_kv_stride: kv_stride,
            rope_inv_freq: vec![1.0; (head_dim / 2).max(1)],
            rope_attn_scale: 1.0,
            rope_inv_freq_local: None,
            rope_attn_scale_local: 1.0,
            mu_p_scale: 1.0,
            rope_local_only: false,
            gemma4_per_layer: None,
            audio: None,
            vision: None,
            declared_towers: Vec::new(),
            inkling_mtp: None,
            qwen4_mtp: None,
        }
    }

    /// Minimal dense attention instance that lies inside the device subset.
    /// Individual tests mutate one field at a time to verify that each
    /// unsupported mechanism is refused on its own.
    fn minimal_supported_instance() -> Instance {
        supported_instance_with_heads(4, 2, 4)
    }

    fn assert_unsupported(result: Result<(), DeviceError>, label: &str) {
        match result {
            Err(DeviceError::Unsupported(_)) => {}
            Err(other) => panic!("{label}: expected DeviceError::Unsupported, got {other:?}"),
            Ok(()) => panic!("{label}: expected rejection, but validation succeeded"),
        }
    }

    #[test]
    fn validate_supported_accepts_looped_block_residual_checkpoint() {
        let path = tiny_inkling_path();
        assert!(path.exists(), "missing test checkpoint {}", path.display());
        let opts = LoadOptions {
            build_quant_cache: false,
            cache_q8: false,
            cache_type: KvDtype::F16,
            ..LoadOptions::default()
        };
        let instance = loader::load_model(&path, 64, &opts).expect("load looped checkpoint");
        // Dense routed experts require host_routed_experts when not native NVFP4/MXFP8.
        match validate_supported(&instance, DeviceKvType::F16, MoePlacement::DeviceOnly, 3) {
            Err(DeviceError::Unsupported(message)) => {
                assert!(message.contains("mixture-of-experts"), "{message}");
            }
            Err(other) => panic!("expected DeviceError::Unsupported, got {other:?}"),
            Ok(()) => panic!("non-native MoE checkpoint must require host_routed_experts"),
        }
        validate_supported(&instance, DeviceKvType::F16, MoePlacement::HostOnly, 3)
            .expect("looped block-residual checkpoint with host_routed_experts must validate");
        validate_supported(&instance, DeviceKvType::F16, MoePlacement::Auto, 3)
            .expect("looped block-residual checkpoint with Auto placement must validate");
    }

    #[test]
    fn device_load_runs_looped_block_residual_checkpoint() {
        let cuda = match Cuda::new() {
            Ok(cuda) => cuda,
            Err(error) if error.is_unavailable() => return,
            Err(error) => panic!("CUDA initialization failed: {error}"),
        };
        let path = tiny_inkling_path();
        let opts = DeviceOptions {
            max_context: 64,
            host_routed_experts: true,
            ..DeviceOptions::default()
        };
        let mut device = DeviceModel::load(cuda, &path, &opts)
            .expect("DeviceModel::load must accept looped block-residual checkpoint");
        let logits = device.forward_token(1).expect("device forward token");
        assert_eq!(logits.len(), device.vocab_size());
        assert!(logits.iter().all(|v| v.is_finite()), "non-finite logits");
    }

    #[test]
    fn baseline_instance_and_multimodal_towers_are_accepted() {
        let mut instance = minimal_supported_instance();
        validate_supported(&instance, DeviceKvType::F16, MoePlacement::DeviceOnly, 1)
            .expect("baseline dense instance should pass");
        dims_of(&instance).expect("dims_of baseline");
        planned_weight_bytes(&instance).expect("planned_weight_bytes baseline");

        // Declared multimodal towers do not prevent text-only decoder execution.
        instance.declared_towers = vec![Tower::Vision, Tower::Audio];
        // A matching or trimmed unpadded_vocab_size and zero per-layer head_count are accepted.
        instance.config.unpadded_vocab_size = instance.config.vocab_size;
        instance.layers[0].head_count = 0;
        validate_supported(&instance, DeviceKvType::F16, MoePlacement::DeviceOnly, 1)
            .expect("text decoder with declared towers should pass");
    }

    #[test]
    fn q8_kv_requires_32_aligned_head_dim_and_kv_stride() {
        // head_dim = 4, kv_stride = 8: valid for F16, rejected for Q8.
        let non_aligned = supported_instance_with_heads(4, 2, 4);
        validate_supported(&non_aligned, DeviceKvType::F16, MoePlacement::DeviceOnly, 1)
            .expect("F16 accepts head_dim not divisible by 32");
        assert_unsupported(
            validate_supported(&non_aligned, DeviceKvType::Q8, MoePlacement::DeviceOnly, 1),
            "Q8 rejects head_dim=4, kv_stride=8",
        );

        // head_dim = 16, head_kv = 2 -> kv_stride = 32 is divisible by 32,
        // but head_dim is not (mixed-cache kernel indexes blocks_per_head = head_dim / 32).
        let unaligned_head = supported_instance_with_heads(4, 2, 16);
        validate_supported(
            &unaligned_head,
            DeviceKvType::F16,
            MoePlacement::DeviceOnly,
            1,
        )
        .expect("F16 accepts head_dim=16, kv_stride=32");
        assert_unsupported(
            validate_supported(
                &unaligned_head,
                DeviceKvType::Q8,
                MoePlacement::DeviceOnly,
                1,
            ),
            "Q8 rejects head_dim=16 even when kv_stride=32",
        );

        // head_dim = 32, head_kv = 2 -> kv_stride = 64: valid for both F16 and Q8.
        let aligned = supported_instance_with_heads(4, 2, 32);
        validate_supported(&aligned, DeviceKvType::F16, MoePlacement::DeviceOnly, 1)
            .expect("F16 accepts head_dim=32");
        validate_supported(&aligned, DeviceKvType::Q8, MoePlacement::DeviceOnly, 1)
            .expect("Q8 accepts head_dim=32");
    }

    #[test]
    fn planned_kv_bytes_q8_matches_formula_and_is_smaller_than_f16() {
        let instance = supported_instance_with_heads(4, 2, 64);
        let cache_len = instance.layers[0]
            .attn_cache
            .cache_len()
            .min(instance.max_context);
        let kv_stride = instance.layers[0].kv_stride();
        let f16_bytes = planned_kv_bytes(&instance, DeviceKvType::F16, instance.max_context, 1)
            .expect("planned f16 bytes");
        let q8_bytes = planned_kv_bytes(&instance, DeviceKvType::Q8, instance.max_context, 1)
            .expect("planned q8 bytes");
        let expected_f16 = cache_len * kv_stride * 2 * 2;
        let expected_q8 = cache_len * kv_stride * 2 + cache_len * (kv_stride / 32) * 4 * 2;
        assert_eq!(f16_bytes, expected_f16);
        assert_eq!(q8_bytes, expected_q8);
        assert!(
            q8_bytes < f16_bytes,
            "Q8 KV bytes ({q8_bytes}) must be strictly smaller than F16 ({f16_bytes})"
        );

        let unaligned = supported_instance_with_heads(4, 2, 4);
        assert_unsupported(
            planned_kv_bytes(&unaligned, DeviceKvType::Q8, unaligned.max_context, 1).map(|_| ()),
            "planned_kv_bytes Q8 rejects unaligned kv_stride",
        );
    }

    #[test]
    fn missing_dense_ffn_weights_return_unsupported() {
        type Mutator = (&'static str, fn(&mut Layer));
        let cases: &[Mutator] = &[
            ("missing ffn_up", |l| l.ffn_up = None),
            ("missing ffn_gate", |l| l.ffn_gate = None),
            ("missing ffn_down", |l| l.ffn_down = None),
        ];
        for (label, mutate) in cases {
            let mut instance = minimal_supported_instance();
            mutate(&mut instance.layers[0]);
            assert_unsupported(
                validate_supported(&instance, DeviceKvType::F16, MoePlacement::DeviceOnly, 1),
                label,
            );
            assert_unsupported(dims_of(&instance).map(|_| ()), label);
            assert_unsupported(planned_weight_bytes(&instance).map(|_| ()), label);
        }
    }

    #[test]
    fn unsupported_instance_and_config_fields_are_rejected() {
        type Case = (&'static str, fn(&mut Instance));
        let cases: &[Case] = &[
            ("embedding_norm", |i| {
                i.embedding_norm = Some(ones_vec("embedding_norm", 16))
            }),
            (
                "attention_residual_output_query without layer block_residual",
                |i| i.attention_residual_output_query = Some(ones_vec("attn_res_out", 16)),
            ),
            ("message_queries", |i| {
                i.message_queries = Some(MessageQueries {
                    values: vec![0.0; 64],
                    rows: 1,
                })
            }),
            ("block_residual_layers without output query", |i| {
                i.config.block_residual_layers = 3
            }),
            ("loop_passes_max without output query", |i| {
                i.config.loop_passes_max = 2
            }),
            ("loop_layer range invalid", |i| {
                i.config.loop_layer_start = 1;
                i.config.loop_layer_end = 2;
            }),
            ("qk_l2_clip_threshold", |i| {
                i.config.qk_l2_clip_threshold = 22.0
            }),
            ("rel_l2_clip_threshold", |i| {
                i.config.rel_l2_clip_threshold = 8.0
            }),
            ("log_scaling_alpha", |i| i.config.log_scaling_alpha = 0.1),
            ("d_rel", |i| i.config.d_rel = 4),
            ("unpadded_vocab_size exceeds vocab", |i| {
                i.config.unpadded_vocab_size = i.config.vocab_size + 1
            }),
            ("attention_in_multiplier", |i| {
                i.config.attention_in_multiplier = 2.0
            }),
            ("attention_out_multiplier", |i| {
                i.config.attention_out_multiplier = 0.5
            }),
            ("ssm_in_multiplier", |i| i.config.ssm_in_multiplier = 2.0),
            ("ssm_out_multiplier", |i| i.config.ssm_out_multiplier = 0.5),
            ("mamba_inner", |i| i.config.mamba_inner = 64),
            ("config hidden_act swish", |i| {
                i.config.hidden_act = "swish".to_string()
            }),
            ("non-finite embedding_multiplier", |i| {
                i.config.embedding_multiplier = f32::NAN
            }),
        ];
        for (label, mutate) in cases {
            let mut instance = minimal_supported_instance();
            mutate(&mut instance);
            assert_unsupported(
                validate_supported(&instance, DeviceKvType::F16, MoePlacement::DeviceOnly, 1),
                label,
            );
        }
    }

    #[test]
    fn bounded_graphs_evict_the_oldest_capture_only() {
        let mut graphs: BoundedGraphs<u32, u32> = BoundedGraphs::new(3);
        for key in 0..3 {
            graphs.insert(key, key * 10);
        }
        // Replacing a cached key keeps its place and evicts nothing.
        graphs.insert(1, 11);
        assert_eq!(graphs.execs.len(), 3);
        graphs.insert(3, 30);
        graphs.insert(4, 40);
        let mut kept: Vec<_> = graphs.execs.iter().map(|(&k, &v)| (k, v)).collect();
        kept.sort_unstable();
        assert_eq!(kept, [(2, 20), (3, 30), (4, 40)]);
        assert_eq!(graphs.order, [2, 3, 4]);
    }

    #[test]
    fn embedding_shorter_than_the_vocab_is_refused() {
        let instance = minimal_supported_instance();
        validate_supported(&instance, DeviceKvType::F16, MoePlacement::DeviceOnly, 1)
            .expect("full-height embedding validates");
        let mut short = minimal_supported_instance();
        let (vocab, hidden) = (short.config.vocab_size, short.config.embedding_length);
        short.embeddings = zero_weight("embed_tokens", vocab - 1, hidden);
        match validate_supported(&short, DeviceKvType::F16, MoePlacement::DeviceOnly, 1) {
            Err(DeviceError::Shape { message, .. }) => {
                assert!(message.contains("rows, vocab is"), "{message}");
            }
            other => panic!("expected a shape refusal, got {other:?}"),
        }
    }

    #[test]
    fn rounded_ffn_block_with_a_routed_ffn_is_refused() {
        let with_moe = || {
            let mut instance = minimal_supported_instance();
            let hidden = instance.config.embedding_length;
            instance.layers[0].moe = Some(synthetic_moe_layer(hidden, 8, 8, false, false));
            instance
        };
        validate_supported(&with_moe(), DeviceKvType::F16, MoePlacement::HostOnly, 1)
            .expect("a routed layer without the rounded block validates");
        let mut rounded = with_moe();
        rounded.layers[0].round_activations_bf16 = true;
        let mut scaled = with_moe();
        scaled.layers[0].layer_scale = 0.5;
        for (label, instance) in [("bf16 rounding", rounded), ("layer scale", scaled)] {
            match validate_supported(&instance, DeviceKvType::F16, MoePlacement::HostOnly, 1) {
                Err(DeviceError::Unsupported(message)) => {
                    assert!(message.contains("routed FFN"), "{label}: {message}");
                }
                other => panic!("{label}: expected a refusal, got {other:?}"),
            }
        }
    }

    /// A rewind that needs no checkpoint must drop the checkpoints after it.
    /// Otherwise, once the ring cache wraps, `rewind_to` restores ring KV saved
    /// on the abandoned continuation.
    #[test]
    fn kv_only_rewind_drops_checkpoints_of_the_abandoned_continuation() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("skip: no CUDA device");
            return;
        };
        let _gpu_guard = mantle_testkit::gpu_lock();
        let window = 4;
        let sliding = || {
            let mut instance = minimal_supported_instance();
            let layer = &mut instance.layers[0];
            layer.attn_type = "sliding_attention".to_string();
            layer.attn_window = window;
            layer.attn_cache = AttnCache::new(KvDtype::F16, layer.kv_stride(), window);
            instance
        };
        let instance = sliding();
        let opts = DeviceOptions {
            max_context: instance.max_context,
            ..DeviceOptions::default()
        };
        let mut model = DeviceModel::from_instance(cuda, instance, &opts).expect("device model");
        assert!(model.needs_checkpoint(), "a ring cache needs checkpoints");
        let feed = |model: &mut DeviceModel, n: u32| {
            for token in 0..n {
                model.forward_token(token + 1).expect("forward");
            }
        };

        // Without the KV-only rewind, the wrapped cache restores the checkpoint.
        feed(&mut model, 3);
        model.checkpoint().expect("checkpoint");
        feed(&mut model, 3);
        assert_eq!(model.rewind_to(window), Some(3), "the check cannot tell");

        model.reset().expect("reset");
        feed(&mut model, 3);
        model.checkpoint().expect("checkpoint");
        assert_eq!(
            model.rewind_to(1),
            Some(1),
            "unwrapped rewinds need no checkpoint"
        );
        feed(&mut model, 5);
        assert_eq!(
            model.rewind_to(window),
            None,
            "the checkpoint at 3 belongs to the abandoned continuation"
        );
    }

    /// The Gemma 4 per-layer block fields the device path now runs: a GELU
    /// activation, a layer scale, BF16 activation rounding, a value stream
    /// derived from the key, and the weightless V head norm.
    #[test]
    fn gemma_style_layer_fields_are_accepted() {
        let mut instance = minimal_supported_instance();
        let layer = &mut instance.layers[0];
        layer.ffn_activation = "gelu_pytorch_tanh".to_string();
        layer.layer_scale = 0.5;
        layer.round_activations_bf16 = true;
        layer.value_from_key = true;
        layer.apply_v_norm = true;
        layer.wv = None;
        layer.attn_q_norm = Some(ones_vec("q_norm", layer.head_dim));
        layer.attn_k_norm = Some(ones_vec("k_norm", layer.head_dim));
        instance.config.hidden_act = "gelu_pytorch_tanh".to_string();
        validate_supported(&instance, DeviceKvType::F16, MoePlacement::DeviceOnly, 1)
            .expect("gemma-style layer is supported");
    }

    #[test]
    fn unsupported_layer_fields_are_rejected() {
        type Case = (&'static str, fn(&mut Layer));
        let cases: &[Case] = &[
            ("block_residual", |l| {
                l.block_residual = Some(BlockResidualQueries {
                    attn: None,
                    attn_rows: 0,
                    ffn: ones_vec("block_res_ffn", 16),
                })
            }),
            ("relative_bias", |l| {
                l.relative_bias = Some(RelativeBias {
                    w: zero_weight("rel_w", 16, 16),
                    clip_scale: ones_vec("rel_clip", 16),
                    proj: ones_vec("rel_proj", 16),
                    extent: 4,
                })
            }),
            ("attn_sink", |l| {
                l.attn_sink = Some(zero_weight("attn_sink", 4, 16))
            }),
            ("q_l2_clip", |l| {
                l.q_l2_clip = Some(ones_vec("q_l2_clip", 16))
            }),
            ("key_input_norm", |l| {
                l.key_input_norm = Some(ones_vec("key_input_norm", 16))
            }),
            ("value_input_norm", |l| {
                l.value_input_norm = Some(ones_vec("value_input_norm", 16))
            }),
            ("key_conv", |l| {
                l.key_conv = Some(static_conv("k_conv", 8, 4))
            }),
            ("value_conv", |l| {
                l.value_conv = Some(static_conv("v_conv", 8, 4))
            }),
            ("post_attn_conv", |l| {
                l.post_attn_conv = Some(static_conv("post_attn_conv", 16, 4))
            }),
            ("post_ffn_conv", |l| {
                l.post_ffn_conv = Some(static_conv("post_ffn_conv", 16, 4))
            }),
            ("controllers", |l| {
                l.controllers = Some(LayerControllers {
                    attn: message_gate("ctrl.attn", 16, 4),
                    key: message_gate("ctrl.key", 16, 4),
                    value: message_gate("ctrl.value", 16, 4),
                    mlp: message_gate("ctrl.mlp", 16, 4),
                })
            }),
            ("non-finite layer_scale", |l| l.layer_scale = f32::NAN),
            ("layer ffn_activation swish", |l| {
                l.ffn_activation = "swish".to_string()
            }),
            ("shared KV source out of range", |l| {
                l.shared_kv_source = Some(3)
            }),
            ("per-layer input without a per-layer model", |l| {
                l.gemma4_ple = Some(mantle_engine::runtime::Gemma4PleLayer {
                    input_gate: zero_weight("ple.gate", 4, 16),
                    projection: zero_weight("ple.proj", 16, 4),
                    post_norm: ones_vec("ple.post", 16),
                })
            }),
            ("unsupported attn_type", |l| {
                l.attn_type = "linear_attention".to_string()
            }),
            ("zero kv cache capacity", |l| {
                l.attn_cache = AttnCache::new(KvDtype::F16, 0, 0)
            }),
        ];
        for (label, mutate) in cases {
            let mut instance = minimal_supported_instance();
            mutate(&mut instance.layers[0]);
            assert_unsupported(
                validate_supported(&instance, DeviceKvType::F16, MoePlacement::DeviceOnly, 1),
                label,
            );
        }
    }

    /// A raw-view and a cached-int8 `Weight` over the same payload, and the
    /// cache the CPU would have built.
    fn raw_and_cached_weights(
        dtype: ModelDType,
        tag: &str,
        rows: usize,
        cols: usize,
        payload: &[u8],
    ) -> (Weight, Weight, mantle_kernels::gemm::quant::BuiltQuantCache) {
        let tensor_name = format!("w.{tag}");
        let temp_path = std::env::temp_dir().join(format!(
            "mantle-cuda-raw-{tag}-{rows}x{cols}-{}.mcf",
            std::process::id()
        ));
        {
            let file = std::fs::OpenOptions::new()
                .create(true)
                .truncate(true)
                .read(true)
                .write(true)
                .open(&temp_path)
                .expect("create mcf");
            let mut writer = mcf::Writer::new(file).expect("writer");
            writer
                .add_flags(mcf::FLAG_TENSOR_DATA_ALIGNED64)
                .expect("add flags");
            let mut sw = writer
                .begin_section(mcf::SectionType::TENSOR_DATA, 1)
                .expect("begin tensor data");
            sw.align(64).expect("align tensor data");
            let data_off = sw.current_abs_offset().expect("offset");
            sw.write_all(payload).expect("write payload");
            sw.end().expect("end tensor data");
            let records = [mcf::TensorIndexRecord {
                name: tensor_name.clone(),
                dtype,
                shape: vec![rows as u64, cols as u64],
                data_off,
                data_size: payload.len() as u64,
            }];
            let index_bytes = mcf::encode_tensor_index_section(&records).expect("encode index");
            writer
                .write_section(mcf::SectionType::TENSOR_INDEX, 1, &index_bytes)
                .expect("write index");
            writer.finalise().expect("finalise mcf");
        }
        let model_file = mantle_engine::model::ModelFile::map(&temp_path).expect("map mcf");
        let raw_mat = Mat::from_model_raw(&model_file, &tensor_name).expect("from_model_raw");
        let _ = std::fs::remove_file(&temp_path);

        let built = mantle_kernels::gemm::quant::build_quant_cache(&super::QuantMat {
            rows,
            cols,
            dtype,
            raw: payload,
            cache: None,
            packed4x8: None,
        })
        .expect("build cache");
        let raw_weight = Weight::QuantRaw {
            name: tensor_name.clone(),
            mat: raw_mat.clone(),
        };
        let cached_weight = Weight::Quant {
            name: tensor_name,
            mat: raw_mat,
            cache: built.clone(),
        };
        (raw_weight, cached_weight, built)
    }

    fn assert_raw_int8_upload_matches_cached(
        dtype: ModelDType,
        tag: &str,
        rows: usize,
        cols: usize,
        payload: Vec<u8>,
    ) {
        let (raw_weight, cached_weight, built) =
            raw_and_cached_weights(dtype, tag, rows, cols, &payload);

        if rows == 16 && cols == 16 {
            let mut raw_instance = minimal_supported_instance();
            raw_instance.layers[0].wq = Some(raw_weight.clone());
            let mut cached_instance = minimal_supported_instance();
            cached_instance.layers[0].wq = Some(cached_weight.clone());

            validate_supported(
                &raw_instance,
                DeviceKvType::F16,
                MoePlacement::DeviceOnly,
                1,
            )
            .expect("raw supported");
            let raw_bytes = planned_weight_bytes(&raw_instance).expect("raw bytes");
            let cached_bytes = planned_weight_bytes(&cached_instance).expect("cached bytes");
            assert_eq!(raw_bytes, cached_bytes);
        } else {
            super::require_device_weight(&raw_weight, "test").expect("raw supported");
            let (layout, bytes) =
                super::raw_quant_residency(&raw_weight, raw_weight.mat()).expect("raw residency");
            assert_eq!(
                layout,
                super::ResidentLayout::CachedInt8 {
                    blocks_per_row: built.blocks_per_row
                }
            );
            assert_eq!(bytes, built.q.len() + built.scales.len() * 4);
        }

        if let Ok(cuda) = Cuda::new() {
            let mut raw_cache = super::WeightCache::new();
            let mut cached_cache = super::WeightCache::new();
            let r_raw = super::upload_weight(&cuda, &raw_weight, &mut raw_cache).expect("raw up");
            let r_cached =
                super::upload_weight(&cuda, &cached_weight, &mut cached_cache).expect("cached up");
            assert_eq!(r_raw.layout, r_cached.layout);
            let mut got_q = vec![0i8; built.q.len()];
            let mut want_q = vec![0i8; built.q.len()];
            r_raw
                .buffers
                .primary
                .download_i8(&cuda, &mut got_q)
                .expect("dl raw q");
            r_cached
                .buffers
                .primary
                .download_i8(&cuda, &mut want_q)
                .expect("dl cached q");
            assert_eq!(got_q, want_q);
            let mut got_s = vec![0.0f32; built.scales.len()];
            let mut want_s = vec![0.0f32; built.scales.len()];
            r_raw
                .buffers
                .scales
                .as_ref()
                .expect("raw scales")
                .download(&cuda, &mut got_s)
                .expect("dl raw s");
            r_cached
                .buffers
                .scales
                .as_ref()
                .expect("cached scales")
                .download(&cuda, &mut want_s)
                .expect("dl cached s");
            assert_eq!(
                got_s.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                want_s.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn raw_q8_matches_cached_q8_residency_and_uploads() {
        let rows = 16;
        let cols = 16;
        let src: Vec<f32> = (0..rows * cols).map(|i| (i as f32) * 0.05 - 3.0).collect();
        let payload = mcf::encode_q_tensor(&src, rows, cols, 8).expect("encode q8");
        assert_raw_int8_upload_matches_cached(ModelDType::Q8, "q8", rows, cols, payload);
    }

    /// A dense BF16 or F32 table with values in `[-3, 3]`.
    fn dense_embedding(dtype: ModelDType, rows: usize, cols: usize) -> Weight {
        let values: Vec<f32> = (0..rows * cols)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.06)
            .collect();
        let bytes: Vec<u8> = match dtype {
            ModelDType::BF16 => values
                .iter()
                .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                .collect(),
            _ => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        };
        Weight::Dense {
            name: format!("embed.{dtype}"),
            mat: Mat::from_owned(rows, cols, dtype, bytes).expect("owned mat"),
        }
    }

    #[test]
    fn device_embedding_gather_matches_host_rows() {
        let Ok(cuda) = Cuda::new() else { return };
        let (rows, cols) = (24usize, 288usize);
        let src: Vec<f32> = (0..rows * cols)
            .map(|i| ((i % 97) as f32 - 48.0) * 0.07)
            .collect();
        let mut weights = vec![
            dense_embedding(ModelDType::BF16, rows, cols),
            dense_embedding(ModelDType::F32, rows, cols),
        ];
        for (dtype, bits, tag) in [(ModelDType::K4, 4, "k4"), (ModelDType::K6, 6, "k6")] {
            let payload = mcf::encode_k_tensor(&src, rows, cols, bits).expect("encode");
            let (raw, cached, _) = raw_and_cached_weights(dtype, tag, rows, cols, &payload);
            weights.push(raw);
            weights.push(cached);
        }
        for weight in &weights {
            assert!(super::embedding_gatherable(weight), "{}", weight.name());
            let mut cache = super::WeightCache::new();
            let table = super::upload_weight(&cuda, weight, &mut cache).expect("upload");
            for (multiplier, mu_p) in [(1.0f32, 1.0f32), (12.0, 1.0), (1.0, 0.7), (3.0, 0.25)] {
                for token in [0usize, 1, 13, rows - 1] {
                    let mut want = Vec::new();
                    super::host_embedding_row(weight, token as u32, &mut want).expect("host row");
                    for value in &mut want {
                        if multiplier != 1.0 {
                            *value *= multiplier;
                        }
                        if mu_p != 1.0 {
                            *value *= mu_p;
                        }
                    }
                    let mut out = cuda.alloc_f32(cols).expect("alloc");
                    super::gather_embedding_row(&cuda, &table, token, &mut out, multiplier, mu_p)
                        .expect("gather");
                    let mut got = vec![0.0f32; cols];
                    out.download(&cuda, &mut got).expect("download");
                    assert_eq!(
                        got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "{} token {token} x{multiplier} x{mu_p}",
                        weight.name()
                    );
                }
            }
        }
    }

    #[test]
    fn raw_k6_matches_cached_k6_residency_and_uploads() {
        for (rows, cols) in [(16, 16), (16, 288)] {
            let src: Vec<f32> = (0..rows * cols)
                .map(|i| ((i % 97) as f32 - 48.0) * 0.07)
                .collect();
            let payload = mcf::encode_k_tensor(&src, rows, cols, 6).expect("encode k6");
            assert_raw_int8_upload_matches_cached(ModelDType::K6, "k6", rows, cols, payload);
        }
    }

    #[test]
    fn raw_table_matches_cached_residency_and_uploads() {
        // tq at 320 columns ends in a partial super-block, and its 256-column
        // groups leave the last scale covering a partial group.
        for (format, cols) in [
            (TableFormat::Nq4 { group: 32 }, 64usize),
            (TableFormat::Nq4 { group: 64 }, 128),
            (TableFormat::Nq4 { group: 128 }, 256),
            (TableFormat::Tq { group: 64 }, 64),
            (TableFormat::Tq { group: 128 }, 256),
            (TableFormat::Tq { group: 256 }, 320),
        ] {
            let rows = 16;
            let src: Vec<f32> = (0..rows * cols)
                .map(|i| ((i % 89) as f32 - 44.0) * 0.05)
                .collect();
            let group = format.group() as u32;
            let (dtype, payload) = match format {
                TableFormat::Nq4 { .. } => {
                    mcf::encode_nq_tensor(&src, rows, cols, group).expect("encode nq4")
                }
                TableFormat::Tq { .. } => {
                    mcf::encode_tq_tensor(&src, rows, cols, group).expect("encode tq")
                }
            };
            let (raw_weight, cached_weight, built) =
                raw_and_cached_weights(dtype, &format!("{format:?}"), rows, cols, &payload);

            // Packed on the device: half a byte (nq4) or 52/256 of a byte
            // (tq, padded to whole 256-column super-blocks) per weight plus
            // the group scales, under the 1.125 bytes of the int8 expansion.
            super::require_device_weight(&raw_weight, "test").expect("raw supported");
            let (layout, bytes) =
                super::raw_quant_residency(&raw_weight, raw_weight.mat()).expect("raw residency");
            let blocks_per_row = cols.div_ceil(32);
            assert_eq!(
                layout,
                super::ResidentLayout::RawTable {
                    blocks_per_row,
                    format
                }
            );
            let row_bytes = match format {
                TableFormat::Nq4 { .. } => blocks_per_row * 16,
                TableFormat::Tq { .. } => cols.div_ceil(256) * 52,
            };
            assert_eq!(
                bytes,
                rows * row_bytes + rows * cols.div_ceil(format.group()) * 2
            );
            assert!(bytes < built.q.len() + built.scales.len() * 4);

            if let Ok(cuda) = Cuda::new() {
                let mut cache = super::WeightCache::new();
                let r_raw = super::upload_weight(&cuda, &raw_weight, &mut cache).expect("raw up");
                assert_eq!(r_raw.layout, layout);
                assert_eq!(
                    r_raw.buffers.primary.byte_len()
                        + r_raw.buffers.scales.as_ref().expect("scales").byte_len(),
                    bytes
                );
                let mut cached_cache = super::WeightCache::new();
                let r_cached = super::upload_weight(&cuda, &cached_weight, &mut cached_cache)
                    .expect("cached up");

                // The packed matrix and its int8 expansion give the same
                // decode output through the selected-kernel entry point.
                let x: Vec<f32> = (0..cols).map(|i| ((i % 23) as f32 - 11.0) * 0.1).collect();
                let d_x = cuda.alloc_from(&x).expect("x");
                let run = |weight: &super::Resident| {
                    let mut out = cuda.alloc_f32(rows).expect("out");
                    let mut bf16 = cuda.alloc_typed(crate::DType::BF16, cols).expect("bf16");
                    let mut xq = cuda.alloc_i8(blocks_per_row * 32).expect("xq");
                    let mut xs = cuda.alloc_f32(blocks_per_row).expect("xs");
                    super::matvec_selected(
                        &cuda,
                        &crate::Blas::new(&cuda).expect("blas"),
                        crate::Int8Decode::Fast,
                        weight,
                        &mut out,
                        &d_x,
                        &mut bf16,
                        &mut xq,
                        &mut xs,
                    )
                    .expect("matvec");
                    let mut host = vec![0.0f32; rows];
                    out.download(&cuda, &mut host).expect("download");
                    host
                };
                let got = run(&r_raw);
                let want = run(&r_cached);
                assert_eq!(
                    got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    want.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                );

                // Exact decode, which a one-token prefill also takes, is the
                // cached exact kernel's fold over packed weights: bit-equal.
                // A deliberately wrong output shows what the gate can see.
                let exact = |weight: &super::Resident| {
                    let mut out = cuda.alloc_f32(rows).expect("out");
                    let mut bf16 = cuda.alloc_typed(crate::DType::BF16, cols).expect("bf16");
                    weight
                        .matvec(
                            &cuda,
                            &crate::Blas::new(&cuda).expect("blas"),
                            &mut out,
                            &d_x,
                            &mut bf16,
                        )
                        .expect("exact matvec");
                    let mut host = vec![0.0f32; rows];
                    out.download(&cuda, &mut host).expect("download");
                    host
                };
                let exact_got = exact(&r_raw);
                let exact_want = exact(&r_cached);
                let residual = exact_got
                    .iter()
                    .zip(&exact_want)
                    .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
                let wrong = exact_got
                    .iter()
                    .zip(&exact_want)
                    .fold(0.0f32, |m, (a, b)| m.max((a - (b * 0.9 + 0.1)).abs()));
                println!(
                    "{format:?} exact: residual {residual:.3e}, wrong-input error {wrong:.3e}"
                );
                assert_eq!(residual, 0.0);
                assert!(wrong > 1e-3);
            }
        }
    }

    fn det_values(len: usize, seed: u32) -> Vec<f32> {
        let mut x = seed | 1;
        (0..len)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                ((x % 2001) as f32 - 1000.0) * 1e-3
            })
            .collect()
    }

    fn det_weight(name: &str, rows: usize, cols: usize, seed: u32) -> Weight {
        let values = det_values(rows * cols, seed);
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let mat = Mat::from_owned(rows, cols, ModelDType::F32, bytes).expect("owned f32 mat");
        Weight::Dense {
            name: name.to_string(),
            mat,
        }
    }

    #[test]
    fn deltanet_and_fused_q_gate_device_matches_cpu_decode_prefill_and_reset() {
        let build_inst = || {
            let mut inst = supported_instance_with_heads(4, 2, 16);
            let hidden = inst.config.embedding_length;
            let vocab = inst.config.vocab_size;
            let head_dim = inst.layers[0].head_dim;
            let q_dim = inst.head_count * head_dim;
            let kv_stride = inst.layers[0].head_kv * head_dim;
            let ffn = inst.layers[0].ffn_up.as_ref().expect("ffn_up").rows();

            // Layer 1 (Attention with fused_q_gate), reuses the minimal layer shell.
            let mut attn_layer = inst.layers.pop().expect("layer 0");
            attn_layer.index = 1;
            attn_layer.fused_q_gate = true;
            attn_layer.wq = Some(det_weight("l1.wq", 2 * q_dim, hidden, 11));
            attn_layer.wk = Some(det_weight("l1.wk", kv_stride, hidden, 12));
            attn_layer.wv = Some(det_weight("l1.wv", kv_stride, hidden, 13));
            attn_layer.wo = Some(det_weight("l1.wo", hidden, q_dim, 14));
            attn_layer.ffn_up = Some(det_weight("l1.up", ffn, hidden, 15));
            attn_layer.ffn_gate = Some(det_weight("l1.gate", ffn, hidden, 16));
            attn_layer.ffn_down = Some(det_weight("l1.down", hidden, ffn, 17));

            // Layer 0 (DeltaNet recurrent with group_size = 2).
            let key_heads = 2;
            let value_heads = 4;
            let head_key_dim = 4;
            let head_value_dim = 4;
            let key_dim = key_heads * head_key_dim;
            let value_dim = value_heads * head_value_dim;
            let conv_dim = 2 * key_dim + value_dim;
            let klen = 3;
            let mut dn_layer = supported_instance_with_heads(4, 2, 16)
                .layers
                .pop()
                .expect("layer 0");
            dn_layer.is_recurrent = true;
            dn_layer.head_kv = 0;
            dn_layer.wq = None;
            dn_layer.wk = None;
            dn_layer.wv = None;
            dn_layer.wo = None;
            dn_layer.ffn_up = Some(det_weight("l0.up", ffn, hidden, 21));
            dn_layer.ffn_gate = Some(det_weight("l0.gate", ffn, hidden, 22));
            dn_layer.ffn_down = Some(det_weight("l0.down", hidden, ffn, 23));
            dn_layer.delta_net = Some(super::DeltaNetLayer {
                qkv_proj: det_weight("l0.qkv", conv_dim, hidden, 31),
                a_proj: det_weight("l0.a", value_heads, hidden, 32),
                b_proj: det_weight("l0.b", value_heads, hidden, 33),
                z_proj: det_weight("l0.z", value_dim, hidden, 34),
                out_proj: det_weight("l0.out", hidden, value_dim, 35),
                conv: ConvKernel {
                    name: "l0.conv".to_string(),
                    dtype: ModelDType::F32,
                    rows: conv_dim,
                    cols: klen,
                    data: det_values(conv_dim * klen, 36),
                },
                norm: LoadedVec {
                    name: "l0.norm".to_string(),
                    dtype: ModelDType::F32,
                    values: vec![1.0; head_value_dim],
                },
                a_log: LoadedVec {
                    name: "l0.a_log".to_string(),
                    dtype: ModelDType::F32,
                    values: det_values(value_heads, 37),
                },
                dt_bias: LoadedVec {
                    name: "l0.dt_bias".to_string(),
                    dtype: ModelDType::F32,
                    values: det_values(value_heads, 38),
                },
                num_key_heads: key_heads,
                num_value_heads: value_heads,
                head_key_dim,
                head_value_dim,
                key_dim,
                value_dim,
                conv_state: vec![0.0; (klen - 1) * conv_dim],
                recurrent_state: vec![0.0; value_heads * head_key_dim * head_value_dim],
                output_gate: mantle_engine::runtime::GateActivation::Silu,
            });

            inst.embeddings = det_weight("embed", vocab, hidden, 41);
            inst.output = det_weight("lm_head", vocab, hidden, 42);
            inst.layers = vec![dn_layer, attn_layer];
            inst
        };

        let inst = build_inst();
        let hidden = inst.config.embedding_length;
        let q_dim = inst.head_count * inst.layers[1].head_dim;

        // Negative validation check: colliding fused_q_gate + standalone attn_gate.
        let mut bad_colliding = build_inst();
        bad_colliding.layers[1].attn_gate = Some(zero_weight("bad.gate", q_dim, hidden));
        assert_unsupported(
            validate_supported(
                &bad_colliding,
                DeviceKvType::F16,
                MoePlacement::DeviceOnly,
                1,
            ),
            "fused_q_gate + attn_gate",
        );

        // Negative validation check: bad DeltaNet conv channels.
        let mut bad_dn = build_inst();
        bad_dn.layers[0].delta_net.as_mut().unwrap().conv.rows += 1;
        assert_unsupported(
            validate_supported(&bad_dn, DeviceKvType::F16, MoePlacement::DeviceOnly, 1),
            "bad deltanet conv",
        );

        validate_supported(&inst, DeviceKvType::F16, MoePlacement::DeviceOnly, 1)
            .expect("hybrid deltanet+fused_q_gate supported");

        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let opts = DeviceOptions {
            max_context: inst.max_context,
            ..DeviceOptions::default()
        };
        let mut device = DeviceModel::from_instance(cuda, inst, &opts).expect("device model");
        let mut cpu = mantle_engine::forward::Model::new(build_inst()).expect("cpu model");

        let prompt = [1u32, 5, 9, 13];
        let mut dev_last = Vec::new();
        for &tok in &prompt {
            let cpu_last = cpu.forward_token(tok as i32).expect("cpu token");
            dev_last = device.forward_token(tok).expect("dev token");
            let max_abs = cpu_last
                .iter()
                .zip(dev_last.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let scale = cpu_last
                .iter()
                .fold(0.0f32, |m, v| m.max(v.abs()))
                .max(1e-30);
            let rel = max_abs / scale;
            assert!(
                rel < 1e-2,
                "decode rel diff {rel} (abs {max_abs}) exceeds 1e-2"
            );
        }

        // Batched prefill (chunked to 2 rows) after reset must agree with decode
        // and re-running after a second reset must be bit-exact.
        device.reset().expect("reset");
        device.cap_prefill_batch_rows(2);
        let prefill1 = device.prefill(&prompt).expect("prefill1");
        assert!(device.last_prefill().batched);
        assert_eq!(device.last_prefill().chunks, 2);
        let prefill_diff = dev_last
            .iter()
            .zip(prefill1.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            prefill_diff < 1e-5,
            "prefill diff {prefill_diff} exceeds 1e-5"
        );

        device.reset().expect("reset 2");
        let prefill2 = device.prefill(&prompt).expect("prefill2");
        assert_eq!(
            prefill1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            prefill2.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        );
    }

    fn encode_stacked_moe_nq4(
        moe: &mut mantle_engine::runtime::MoELayer,
        hidden: usize,
        width: usize,
    ) {
        let mantle_engine::runtime::MoEExperts::Stacked(stacked) = &mut moe.experts else {
            panic!("expected stacked MoE experts");
        };
        let experts = stacked.experts;
        stacked.intermediate = width;
        let (gu_dt, gu_raw) = mcf::encode_nq_tensor(
            &vec![0.1f32; experts * 2 * width * hidden],
            experts * 2 * width,
            hidden,
            32,
        )
        .expect("encode gu");
        let (dn_dt, dn_raw) = mcf::encode_nq_tensor(
            &vec![0.1f32; experts * hidden * width],
            experts * hidden,
            width,
            32,
        )
        .expect("encode dn");
        stacked.gate_up = mantle_engine::runtime::StackedMat::Quant(
            Mat::from_owned_raw(experts * 2 * width, hidden, gu_dt, gu_raw).expect("gu"),
        );
        stacked.down = mantle_engine::runtime::StackedMat::Quant(
            Mat::from_owned_raw(experts * hidden, width, dn_dt, dn_raw).expect("dn"),
        );
    }

    fn load_tiny_inkling_nq4(max_context: usize) -> Instance {
        let path = tiny_inkling_path();
        let opts = LoadOptions {
            build_quant_cache: false,
            cache_q8: false,
            cache_type: KvDtype::F16,
            ..LoadOptions::default()
        };
        let mut instance =
            loader::load_model(&path, max_context, &opts).expect("load tiny inkling");
        let hidden = instance.config.embedding_length;
        for layer in &mut instance.layers {
            if let Some(moe) = &mut layer.moe {
                let width = match &moe.experts {
                    mantle_engine::runtime::MoEExperts::Stacked(stacked) => stacked.intermediate,
                    _ => panic!("expected stacked MoE experts"),
                };
                encode_stacked_moe_nq4(moe, hidden, width);
            }
        }
        instance
    }

    fn base_moe_plan_bytes(instance: &Instance, loop_passes: usize) -> (usize, usize) {
        let all_host = vec![false; instance.layers.len()];
        let base_w =
            planned_weight_bytes_with(instance, false, &all_host, &all_host).expect("base w");
        let (base_aux, _) =
            planned_aux_bytes(instance, &all_host, &all_host, loop_passes).expect("base aux");
        let scratch = scratch_bytes(&dims_of(instance).expect("dims")).expect("scratch")
            + super::looped::LoopedScratch::planned_bytes(instance);
        (base_w + base_aux + scratch, scratch)
    }

    #[test]
    fn auto_placement_prioritizes_looped_layers_under_budget() {
        let instance = load_tiny_inkling_nq4(64);
        let hidden = instance.config.embedding_length;
        let loop_passes = 3usize;
        let loop_start = instance.config.loop_layer_start;
        let loop_end = instance.config.loop_layer_end;
        assert!(loop_start > 0 && loop_end > loop_start + 1);

        let (base, scratch) = base_moe_plan_bytes(&instance, loop_passes);
        let kv = planned_kv_bytes(&instance, DeviceKvType::F16, 64, loop_passes).expect("kv");
        let moe0 =
            planned_device_moe_footprint(instance.layers[loop_start].moe.as_ref().unwrap(), hidden)
                .expect("moe0");
        let moe1 = planned_device_moe_footprint(
            instance.layers[loop_start + 1].moe.as_ref().unwrap(),
            hidden,
        )
        .expect("moe1");
        let budget = base + kv + moe0 + moe1;

        let placed = plan_all_moe_residency(
            &instance,
            MoePlacement::Auto,
            DeviceKvType::F16,
            loop_passes,
            budget,
            scratch,
            false,
            true,
            64,
            64,
        )
        .expect("plan placement")
        .0;
        assert!(placed[loop_start], "first looped layer must go on device");
        assert!(
            placed[loop_start + 1],
            "second looped layer must go on device"
        );
        for (idx, &on_dev) in placed.iter().enumerate() {
            if idx != loop_start && idx != loop_start + 1 {
                assert!(!on_dev, "layer {idx} should stay on host");
            }
        }
    }

    #[test]
    fn auto_placement_ranks_by_heat_density() {
        let mut instance = load_tiny_inkling_nq4(64);
        let hidden = instance.config.embedding_length;
        let loop_passes = 3usize;
        let loop_start = instance.config.loop_layer_start;
        let loop_end = instance.config.loop_layer_end;
        let compact_idx = loop_end + 1;
        assert!(loop_start > 0 && compact_idx < instance.layers.len());

        // Looped layers (3x visits) at medium width, one late non-looped layer (1x)
        // at compact width, and all other non-looped layers (including index 0) at
        // wide width so 3x looped > 1x compact > 1x wide in visits/byte.
        for (idx, layer) in instance.layers.iter_mut().enumerate() {
            let moe = layer.moe.as_mut().expect("moe layer");
            let width = if idx >= loop_start && idx < loop_end {
                32
            } else if idx == compact_idx {
                16
            } else {
                48
            };
            encode_stacked_moe_nq4(moe, hidden, width);
        }

        let fp_wide =
            planned_device_moe_footprint(instance.layers[0].moe.as_ref().unwrap(), hidden)
                .expect("wide fp");
        let fp_looped =
            planned_device_moe_footprint(instance.layers[loop_start].moe.as_ref().unwrap(), hidden)
                .expect("looped fp");
        let fp_compact = planned_device_moe_footprint(
            instance.layers[compact_idx].moe.as_ref().unwrap(),
            hidden,
        )
        .expect("compact fp");
        assert!(
            fp_looped > fp_compact && (loop_passes * fp_compact) > fp_looped,
            "3x looped ({fp_looped}) must be larger than 1x compact ({fp_compact}) yet higher heat density"
        );
        assert!(
            fp_compact > 0 && fp_wide > fp_compact,
            "1x wide ({fp_wide}) must be larger than 1x compact ({fp_compact})"
        );

        let (base, scratch) = base_moe_plan_bytes(&instance, loop_passes);
        let kv = planned_kv_bytes(&instance, DeviceKvType::F16, 64, loop_passes).expect("kv");

        // Case 1: budget fits either one 3x looped layer or the 1x compact layer, not both.
        // Heat density must pick the 3x looped layer even though it is larger.
        let one_looped = plan_all_moe_residency(
            &instance,
            MoePlacement::Auto,
            DeviceKvType::F16,
            loop_passes,
            base + kv + fp_looped,
            scratch,
            false,
            true,
            64,
            64,
        )
        .expect("plan one looped")
        .0;
        assert!(
            one_looped[loop_start],
            "3x looped layer must outrank 1x compact layer"
        );
        assert!(
            !one_looped[compact_idx],
            "compact layer must not displace 3x looped layer"
        );

        // Case 2: budget fits all 6 looped layers plus one wide layer (enough for either
        // wide layer 0 or compact layer `compact_idx`, but not both). Heat density must
        // pick compact `compact_idx` ahead of lower-index wide layer 0.
        let all_looped_fp: usize = (loop_start..loop_end)
            .map(|i| {
                planned_device_moe_footprint(instance.layers[i].moe.as_ref().unwrap(), hidden)
                    .expect("looped fp")
            })
            .sum();
        let with_compact = plan_all_moe_residency(
            &instance,
            MoePlacement::Auto,
            DeviceKvType::F16,
            loop_passes,
            base + kv + all_looped_fp + fp_wide,
            scratch,
            false,
            true,
            64,
            64,
        )
        .expect("plan with compact")
        .0;
        for (idx, &on_dev) in with_compact
            .iter()
            .enumerate()
            .take(loop_end)
            .skip(loop_start)
        {
            assert!(on_dev, "looped layer {idx} must be on device");
        }
        assert!(
            with_compact[compact_idx],
            "1x compact layer {compact_idx} must beat lower-index 1x wide layer 0"
        );
        assert!(
            !with_compact[0],
            "1x wide layer 0 must stay on host after compact layer takes the slot"
        );
    }

    #[test]
    fn auto_placement_reserves_working_context_when_fitting() {
        let mut instance = load_tiny_inkling_nq4(64);
        let hidden = instance.config.embedding_length;
        let loop_passes = 3usize;
        let loop_start = instance.config.loop_layer_start;

        // Widen KV head_dim so the 2 MiB allocator granule distinguishes 256,
        // 16_384, 32_768, and 524_288 token contexts.
        for layer in &mut instance.layers {
            layer.head_dim = 128;
        }

        let floor = 256usize;
        let working = super::AUTO_MOE_FIT_CONTEXT_RESERVE;
        let requested = 524_288usize;
        let kv_floor =
            planned_kv_footprint(&instance, DeviceKvType::F16, floor, loop_passes).expect("floor");
        let kv_working = planned_kv_footprint(&instance, DeviceKvType::F16, working, loop_passes)
            .expect("working");
        let kv_requested =
            planned_kv_footprint(&instance, DeviceKvType::F16, requested, loop_passes)
                .expect("requested");
        assert!(
            kv_floor < kv_working && kv_working < kv_requested,
            "expected kv_floor ({kv_floor}) < kv_working ({kv_working}) < kv_requested ({kv_requested})"
        );

        let (base, scratch) = base_moe_plan_bytes(&instance, loop_passes);
        let moe0 =
            planned_device_moe_footprint(instance.layers[loop_start].moe.as_ref().unwrap(), hidden)
                .expect("moe0");
        assert!(
            kv_working - kv_floor > moe0,
            "working-context KV delta must exceed one MoE layer"
        );

        let overhead = super::FIT_HEADROOM + super::AUTO_MOE_DRIVER_OVERHEAD;

        // Budget that only covers floor KV + 1 MoE must place 0 MoE layers when
        // fitting against real VRAM, protecting the 16k working context.
        let starved = plan_all_moe_residency(
            &instance,
            MoePlacement::Auto,
            DeviceKvType::F16,
            loop_passes,
            base + overhead + kv_floor + moe0,
            scratch,
            true,
            false,
            floor,
            requested,
        )
        .expect("plan starved")
        .0;
        assert!(
            starved.iter().all(|&on_dev| !on_dev),
            "must not starve working-context KV reserve down to 256 tokens"
        );

        // Budget covering working (16k) KV + 1 MoE places the hottest layer without
        // reserving the full 512k requested context.
        let fitted = plan_all_moe_residency(
            &instance,
            MoePlacement::Auto,
            DeviceKvType::F16,
            loop_passes,
            base + overhead + kv_working + moe0,
            scratch,
            true,
            false,
            floor,
            requested,
        )
        .expect("plan fitted")
        .0;
        assert_eq!(fitted.iter().filter(|&&on_dev| on_dev).count(), 1);
        assert!(fitted[loop_start]);

        // A floor larger than the 16k default must still be honoured via `.max(floor_context)`.
        let higher_floor = 32_768usize;
        let kv_higher =
            planned_kv_footprint(&instance, DeviceKvType::F16, higher_floor, loop_passes)
                .expect("higher floor");
        assert!(kv_higher > kv_working);
        let respects_floor = plan_all_moe_residency(
            &instance,
            MoePlacement::Auto,
            DeviceKvType::F16,
            loop_passes,
            base + overhead + kv_working + moe0,
            scratch,
            true,
            false,
            higher_floor,
            requested,
        )
        .expect("plan higher floor")
        .0;
        assert!(
            respects_floor.iter().all(|&on_dev| !on_dev),
            "floor above 16k must still be reserved"
        );

        // Explicit custom_budget keeps exact floor_context reserve.
        let kv_floor_exact =
            planned_kv_bytes(&instance, DeviceKvType::F16, floor, loop_passes).expect("exact");
        let explicit = plan_all_moe_residency(
            &instance,
            MoePlacement::Auto,
            DeviceKvType::F16,
            loop_passes,
            base + super::FIT_HEADROOM + kv_floor_exact + moe0,
            scratch,
            true,
            true,
            floor,
            requested,
        )
        .expect("plan explicit budget")
        .0;
        assert_eq!(explicit.iter().filter(|&&on_dev| on_dev).count(), 1);
        assert!(explicit[loop_start]);
    }

    fn seeded_f32_weight(name: &str, rows: usize, cols: usize, seed: u64, scale: f32) -> Weight {
        let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut bytes = Vec::with_capacity(rows * cols * 4);
        for _ in 0..(rows * cols) {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let unit = ((state >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
            bytes.extend_from_slice(&(unit * scale).to_le_bytes());
        }
        let mat = Mat::from_owned(rows, cols, ModelDType::F32, bytes).expect("owned f32 mat");
        Weight::Dense {
            name: name.to_string(),
            mat,
        }
    }

    fn synthetic_moe_layer(
        hidden: usize,
        routed_width: usize,
        shared_width: usize,
        with_shared: bool,
        with_output_gate: bool,
    ) -> mantle_engine::runtime::MoELayer {
        use mantle_engine::runtime::{MoEActivation, MoEExpert, MoEExperts, MoELayer, MoEShared};
        let experts = (0..4)
            .map(|e| MoEExpert {
                up: seeded_f32_weight(
                    &format!("exp.{e}.up"),
                    routed_width,
                    hidden,
                    100 + e as u64,
                    0.2,
                ),
                gate: seeded_f32_weight(
                    &format!("exp.{e}.gate"),
                    routed_width,
                    hidden,
                    200 + e as u64,
                    0.2,
                ),
                down: seeded_f32_weight(
                    &format!("exp.{e}.down"),
                    hidden,
                    routed_width,
                    300 + e as u64,
                    0.2,
                ),
            })
            .collect();
        let shared = with_shared.then(|| MoEShared {
            up: seeded_f32_weight("shared.up", shared_width, hidden, 401, 0.25),
            gate: seeded_f32_weight("shared.gate", shared_width, hidden, 402, 0.25),
            down: seeded_f32_weight("shared.down", hidden, shared_width, 403, 0.25),
            intermediate: shared_width,
            output_gate: with_output_gate
                .then(|| seeded_f32_weight("shared.output_gate", 1, hidden, 404, 0.4)),
        });
        MoELayer {
            router: seeded_f32_weight("router", 4, hidden, 501, 0.3),
            expert_bias: LoadedVec {
                name: String::new(),
                dtype: ModelDType::F32,
                values: vec![0.0; 4],
            },
            shared,
            experts: MoEExperts::Separate(experts),
            activation: MoEActivation::Silu,
            router_score: mantle_engine::RouterScore::Softmax,
            top_k: 2,
            route_scale: 1.0,
            norm_eps: 0.0,
        }
    }

    #[test]
    fn host_routed_gpu_shared_expert_matches_cpu_single_and_batch() {
        let Ok(cuda) = Cuda::new() else {
            eprintln!("skip: no CUDA device");
            return;
        };
        let _gpu_guard = mantle_testkit::gpu_lock();
        let blas = super::Blas::new(&cuda).expect("blas");
        let hidden = 64usize;
        let routed_width = 32usize;
        let shared_width = 48usize;

        for with_output_gate in [true, false] {
            let moe =
                synthetic_moe_layer(hidden, routed_width, shared_width, true, with_output_gate);
            let mut routed_only_moe = moe.clone();
            routed_only_moe.shared = None;

            let mut cache = std::collections::HashMap::new();
            let mut gpu_ffn =
                super::HostRoutedFfn::new(&cuda, moe.clone(), hidden, true, true, &mut cache)
                    .expect("gpu router + shared HostRoutedFfn");
            let mut cpu_ffn =
                super::HostRoutedFfn::new(&cuda, moe, hidden, false, false, &mut cache)
                    .expect("cpu router + shared HostRoutedFfn");
            let mut no_shared_ffn =
                super::HostRoutedFfn::new(&cuda, routed_only_moe, hidden, false, false, &mut cache)
                    .expect("no-shared HostRoutedFfn");

            assert!(gpu_ffn.gpu_router.is_some());
            assert!(gpu_ffn.gpu_shared.is_some());
            assert!(gpu_ffn.block.shared.is_none());
            assert!(cpu_ffn.gpu_router.is_none());
            assert!(cpu_ffn.gpu_shared.is_none());
            assert!(cpu_ffn.block.shared.is_some());

            // Single-token decode across consecutive calls (tests event ordering across calls).
            let norm_dev = cuda.alloc_f32(hidden).expect("norm_dev");
            let mut gpu_proj = cuda.alloc_f32(hidden).expect("gpu_proj");
            let mut cpu_proj = cuda.alloc_f32(hidden).expect("cpu_proj");
            let mut routed_proj = cuda.alloc_f32(hidden).expect("routed_proj");
            let mut gpu_out = vec![0.0f32; hidden];
            let mut cpu_out = vec![0.0f32; hidden];
            let mut routed_out = vec![0.0f32; hidden];
            for step in 0..3usize {
                let x: Vec<f32> = (0..hidden)
                    .map(|i| (((i + step * 17) as f32) * 0.13).sin() * 0.8)
                    .collect();
                norm_dev.upload(&cuda, &x).expect("upload norm");
                gpu_ffn
                    .run_with_shared(
                        &cuda,
                        &blas,
                        super::Int8Decode::Fast,
                        &norm_dev,
                        &mut gpu_proj,
                    )
                    .expect("gpu_ffn run");
                cpu_ffn
                    .run_with_shared(
                        &cuda,
                        &blas,
                        super::Int8Decode::Fast,
                        &norm_dev,
                        &mut cpu_proj,
                    )
                    .expect("cpu_ffn run");
                no_shared_ffn
                    .run_with_shared(
                        &cuda,
                        &blas,
                        super::Int8Decode::Fast,
                        &norm_dev,
                        &mut routed_proj,
                    )
                    .expect("no_shared_ffn run");
                gpu_proj.download(&cuda, &mut gpu_out).expect("dl gpu");
                cpu_proj.download(&cuda, &mut cpu_out).expect("dl cpu");
                routed_proj
                    .download(&cuda, &mut routed_out)
                    .expect("dl routed");
                let max_diff = mantle_testkit::max_abs_diff_checked(
                    &gpu_out,
                    &cpu_out,
                    "host_routed single decode",
                );
                let shared_contrib = mantle_testkit::max_abs_diff_checked(
                    &gpu_out,
                    &routed_out,
                    "shared expert contribution",
                );
                eprintln!(
                    "single decode (output_gate={with_output_gate}, step={step}): max_diff={max_diff:.2e}, shared_contrib={shared_contrib:.2e}"
                );
                assert!(
                    max_diff < 1e-4,
                    "single decode parity failed (output_gate={with_output_gate}, step={step}): max_diff={max_diff:.2e}"
                );
                assert!(
                    shared_contrib > 100.0 * max_diff.max(1e-7),
                    "shared expert contribution too small to discriminate: {shared_contrib:.2e} vs {max_diff:.2e}"
                );
            }

            // Batched prefill across growing batch sizes (exercises PinnedBuffer growth).
            let gemm = super::prefill::Gemm::new(&cuda, &blas, super::MmaTerms::One);
            let mut gpu_scratch = super::MoeBatchScratch::default();
            let mut cpu_scratch = super::MoeBatchScratch::default();
            let mut routed_scratch = super::MoeBatchScratch::default();
            for n in [1usize, 5, 12] {
                let elems = n * hidden;
                let xs: Vec<f32> = (0..elems)
                    .map(|i| ((i as f32) * 0.07 - 1.5).cos() * 0.7)
                    .collect();
                let norm_batch = cuda.alloc_from(&xs).expect("norm_batch");
                let mut gpu_batch = cuda.alloc_f32(elems).expect("gpu_batch");
                let mut cpu_batch = cuda.alloc_f32(elems).expect("cpu_batch");
                let mut routed_batch = cuda.alloc_f32(elems).expect("routed_batch");
                gpu_ffn
                    .run_batch_with_shared(&gemm, &mut gpu_scratch, &norm_batch, &mut gpu_batch, n)
                    .expect("gpu_ffn run_batch");
                cpu_ffn
                    .run_batch_with_shared(&gemm, &mut cpu_scratch, &norm_batch, &mut cpu_batch, n)
                    .expect("cpu_ffn run_batch");
                no_shared_ffn
                    .run_batch_with_shared(
                        &gemm,
                        &mut routed_scratch,
                        &norm_batch,
                        &mut routed_batch,
                        n,
                    )
                    .expect("no_shared_ffn run_batch");
                let mut gpu_ys = vec![0.0f32; elems];
                let mut cpu_ys = vec![0.0f32; elems];
                let mut routed_ys = vec![0.0f32; elems];
                gpu_batch
                    .download(&cuda, &mut gpu_ys)
                    .expect("dl gpu batch");
                cpu_batch
                    .download(&cuda, &mut cpu_ys)
                    .expect("dl cpu batch");
                routed_batch
                    .download(&cuda, &mut routed_ys)
                    .expect("dl routed batch");
                let max_diff = mantle_testkit::max_abs_diff_checked(
                    &gpu_ys,
                    &cpu_ys,
                    "host_routed batch prefill",
                );
                let shared_contrib = mantle_testkit::max_abs_diff_checked(
                    &gpu_ys,
                    &routed_ys,
                    "batch shared expert contribution",
                );
                eprintln!(
                    "batch prefill (output_gate={with_output_gate}, n={n}): max_diff={max_diff:.2e}, shared_contrib={shared_contrib:.2e}"
                );
                assert!(
                    max_diff < 1e-4,
                    "batch parity failed (output_gate={with_output_gate}, n={n}): max_diff={max_diff:.2e}"
                );
                assert!(
                    shared_contrib > 100.0 * max_diff.max(1e-7),
                    "batch shared expert contribution too small to discriminate: {shared_contrib:.2e} vs {max_diff:.2e}"
                );
            }
        }
    }

    #[test]
    fn host_shared_placement_respects_vram_budget_and_falls_back_cleanly() {
        let qwen4_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../oracle/qwen4_moe/tiny-model/tiny.mcf");
        let instance =
            loader::load_model(&qwen4_path, 64, &LoadOptions::default()).expect("load tiny qwen4");
        let hidden = instance.config.embedding_length;
        let all_host = vec![false; instance.layers.len()];
        let moe_indices: Vec<usize> = instance
            .layers
            .iter()
            .enumerate()
            .filter_map(|(i, l)| l.moe.as_ref().and_then(|m| m.shared.as_ref()).map(|_| i))
            .collect();
        assert!(
            moe_indices.len() >= 2,
            "expected at least 2 MoE layers with shared experts in tiny qwen4"
        );

        let base_w =
            planned_weight_bytes_with(&instance, false, &all_host, &all_host).expect("base w");
        let (base_aux, _) =
            planned_aux_bytes(&instance, &all_host, &all_host, 1).expect("base aux");
        let scratch = scratch_bytes(&dims_of(&instance).expect("dims")).expect("scratch");
        let kv = planned_kv_bytes(&instance, DeviceKvType::F16, 64, 1).expect("kv");
        let base_total = base_w + base_aux + scratch + kv;
        let first_fp = super::planned_host_shared_footprint(
            instance.layers[moe_indices[0]]
                .moe
                .as_ref()
                .unwrap()
                .shared
                .as_ref()
                .unwrap(),
            hidden,
        )
        .expect("shared fp");

        // Tight budget (only base + KV): zero shared experts on GPU (CPU fallback).
        let tight = super::plan_host_shared_placement(
            &instance,
            &all_host,
            DeviceKvType::F16,
            1,
            base_total,
            scratch,
            false,
            true,
            64,
            64,
        )
        .expect("plan tight");
        assert!(
            tight.iter().all(|&on_dev| !on_dev),
            "tight budget must keep all shared experts on host"
        );

        // Partial budget (fits exactly one layer's shared expert).
        let partial = super::plan_host_shared_placement(
            &instance,
            &all_host,
            DeviceKvType::F16,
            1,
            base_total + first_fp,
            scratch,
            false,
            true,
            64,
            64,
        )
        .expect("plan partial");
        assert_eq!(partial.iter().filter(|&&on_dev| on_dev).count(), 1);
        assert!(partial[moe_indices[0]]);

        // Generous budget: every shared expert placed on GPU.
        let full = super::plan_host_shared_placement(
            &instance,
            &all_host,
            DeviceKvType::F16,
            1,
            base_total + first_fp * moe_indices.len() * 2,
            scratch,
            false,
            true,
            64,
            64,
        )
        .expect("plan full");
        assert_eq!(
            full.iter().filter(|&&on_dev| on_dev).count(),
            moe_indices.len()
        );

        // End-to-end DeviceModel fallback check on GPU when available.
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let _gpu_guard = mantle_testkit::gpu_lock();
        let tight_opts = DeviceOptions {
            max_context: 64,
            vram_budget: Some(base_total),
            host_routed_experts: true,
            ..DeviceOptions::default()
        };
        let mut tight_model =
            DeviceModel::load(cuda, &qwen4_path, &tight_opts).expect("load tight budget");
        assert!(
            tight_model
                .layers
                .iter()
                .filter_map(|l| match &l.ffn {
                    super::DeviceFfn::HostRouted(h) => Some(h.gpu_shared.is_some()),
                    _ => None,
                })
                .all(|has_gpu| !has_gpu),
            "tight budget model must keep shared experts on host"
        );
        let tight_logits = tight_model.forward_token(1).expect("tight forward");
        let tight_weight_bytes = tight_model.residency().weight_bytes;
        drop(tight_model);

        let cuda = Cuda::new().expect("cuda");
        let full_opts = DeviceOptions {
            max_context: 64,
            host_routed_experts: true,
            ..DeviceOptions::default()
        };
        let mut full_model =
            DeviceModel::load(cuda, &qwen4_path, &full_opts).expect("load full budget");
        let gpu_shared_count = full_model
            .layers
            .iter()
            .filter_map(|l| match &l.ffn {
                super::DeviceFfn::HostRouted(h) => Some(h.gpu_shared.is_some()),
                _ => None,
            })
            .filter(|&has_gpu| has_gpu)
            .count();
        assert_eq!(gpu_shared_count, moe_indices.len());
        assert!(full_model.residency().weight_bytes > tight_weight_bytes);
        let full_logits = full_model.forward_token(1).expect("full forward");

        let max_diff = mantle_testkit::max_abs_diff_checked(
            &full_logits,
            &tight_logits,
            "qwen4 gpu-shared vs cpu-shared logits",
        );
        assert!(
            max_diff < 1e-4,
            "qwen4 GPU shared expert diverged from CPU shared fallback: max_diff={max_diff:.2e}"
        );
    }

    #[test]
    fn cuda_sync_free_mtp_matches_plain_greedy_and_runs_stochastic() {
        use mantle_decoding::sampler::{Sampler, SamplerConfig};
        use mantle_engine::generate::{Decoder, Generator};
        use mantle_engine::runtime::{
            InklingMtpLayerWeights, InklingMtpMarkovWeights, InklingMtpWeights, MtpConfig,
        };

        struct NoopDecoder;
        impl Decoder for NoopDecoder {
            fn decode(&self, _ids: &[i32]) -> Result<String, String> {
                Ok(String::new())
            }
        }

        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let _gpu_guard = mantle_testkit::gpu_lock();

        let path = tiny_inkling_path();
        let load_opts = LoadOptions {
            build_quant_cache: false,
            cache_q8: false,
            cache_type: KvDtype::F16,
            ..LoadOptions::default()
        };
        let base_inst = loader::load_model(&path, 64, &load_opts).expect("load tiny inkling");
        let passes = base_inst.config.loop_passes_max.max(1);
        let hidden = base_inst.config.embedding_length;
        let vocab = base_inst.config.vocab_size;
        let layer_len = base_inst.layers.len();
        let loop_span = base_inst
            .config
            .loop_layer_end
            .min(layer_len)
            .saturating_sub(base_inst.config.loop_layer_start.min(layer_len));
        let total_visits = layer_len + loop_span * passes.saturating_sub(1);

        let det_vec = |name: &str, len: usize, seed: u64, scale: f32| -> LoadedVec {
            let mut s = seed.wrapping_add(0x9e3779b97f4a7c15);
            let values = (0..len)
                .map(|_| {
                    s = s
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let u = ((s >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
                    u * scale
                })
                .collect();
            LoadedVec {
                name: name.to_string(),
                dtype: ModelDType::F32,
                values,
            }
        };
        let det_weight = |name: &str, rows: usize, cols: usize, seed: u64, scale: f32| -> Weight {
            let v = det_vec(name, rows * cols, seed, scale);
            let mut bytes = Vec::with_capacity(v.values.len() * 4);
            for val in v.values {
                bytes.extend_from_slice(&val.to_le_bytes());
            }
            Weight::Dense {
                name: name.to_string(),
                mat: Mat::from_owned(rows, cols, ModelDType::F32, bytes).expect("mat"),
            }
        };

        let heads = 4usize;
        let kv_heads = 2usize;
        let head_dim = hidden / heads;
        let q_dim = heads * head_dim;
        let kv_dim = kv_heads * head_dim;
        let inter = hidden * 2;
        let rank = 16usize;
        let num_layers = 2usize;
        let tap_ids = vec![0, total_visits / 2, total_visits];
        let mut fuse_alpha = Vec::new();
        for r in 0..=num_layers {
            let raw: Vec<f32> = (0..tap_ids.len())
                .map(|k| ((r * 3 + k) as f32) * 0.25)
                .collect();
            let max_v = raw.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = raw.iter().map(|&v| (v - max_v).exp()).collect();
            let sum: f32 = exps.iter().sum();
            fuse_alpha.push(exps.into_iter().map(|v| v / sum).collect());
        }
        let layers = (0..num_layers)
            .map(|i| {
                let is_local = i == 0;
                let s = (i as u64 + 1) * 100;
                InklingMtpLayerWeights {
                    index: i,
                    is_local,
                    sliding_window: if is_local { 4 } else { 0 },
                    dflare_norm: det_vec("dflare_norm", hidden, s + 1, 1.0),
                    input_layernorm: det_vec("input_layernorm", hidden, s + 2, 1.0),
                    post_attention_layernorm: det_vec("post_attn_norm", hidden, s + 3, 1.0),
                    q_proj: det_weight("q_proj", q_dim, hidden, s + 4, 0.2),
                    q_norm: det_vec("q_norm", head_dim, s + 5, 1.0),
                    k_proj: det_weight("k_proj", kv_dim, hidden, s + 6, 0.2),
                    k_norm: det_vec("k_norm", head_dim, s + 7, 1.0),
                    v_proj: det_weight("v_proj", kv_dim, hidden, s + 8, 0.2),
                    k_proj_ctx: det_weight("k_proj_ctx", kv_dim, hidden, s + 9, 0.2),
                    k_norm_ctx: det_vec("k_norm_ctx", head_dim, s + 10, 1.0),
                    v_proj_ctx: det_weight("v_proj_ctx", kv_dim, hidden, s + 11, 0.2),
                    o_proj: det_weight("o_proj", hidden, q_dim, s + 12, 0.2),
                    gate_proj: det_weight("gate_proj", inter, hidden, s + 13, 0.2),
                    up_proj: det_weight("up_proj", inter, hidden, s + 14, 0.2),
                    down_proj: det_weight("down_proj", hidden, inter, s + 15, 0.2),
                }
            })
            .collect();
        let mtp_weights = InklingMtpWeights {
            config: MtpConfig {
                hidden_size: hidden,
                num_hidden_layers: num_layers,
                num_attention_heads: heads,
                num_key_value_heads: kv_heads,
                head_dim,
                intermediate_size: inter,
                max_position_embeddings: 4096,
                rms_norm_eps: 1e-6,
                rope_theta: 1_000_000.0,
                local_layer_ids: vec![0],
                sliding_window_size: 4,
                block_size: 4,
                markov_rank: rank,
                target_layer_ids: tap_ids,
            },
            fuse_alpha,
            mask_embed: det_vec("mask_embed", hidden, 777, 0.5),
            norm: det_vec("norm", hidden, 778, 1.0),
            layers,
            markov: InklingMtpMarkovWeights {
                dflare_norm: det_vec("markov_dflare", hidden, 900, 1.0),
                markov_w1: det_weight("markov_w1", vocab, rank, 901, 0.2),
                rnn_proj_weight: det_weight(
                    "rnn_proj_w",
                    3 * rank,
                    2 * rank + 2 * hidden,
                    902,
                    0.1,
                ),
                rnn_proj_bias: det_vec("rnn_proj_b", 3 * rank, 903, 0.1),
                hidden_out_weight: det_weight("hidden_out_w", hidden, rank, 904, 0.2),
                hidden_out_bias: det_vec("hidden_out_b", hidden, 905, 0.1),
            },
        };

        let plain_opts = DeviceOptions {
            max_context: 64,
            host_routed_experts: true,
            ..DeviceOptions::default()
        };
        let plain_dev =
            DeviceModel::from_instance(cuda, base_inst, &plain_opts).expect("plain device");
        let greedy_sampler = || {
            Sampler::new(SamplerConfig {
                temperature: 0.0,
                repeat_penalty: 1.0,
                ..Default::default()
            })
        };
        let prompt = [3i32, 7, 11, 5, 2];
        let mut plain_gen = Generator::new(plain_dev, greedy_sampler(), NoopDecoder, vec![]);
        let (plain_out, _) = plain_gen.run(&prompt, 16, None).expect("plain greedy");
        drop(plain_gen);

        let cuda2 = Cuda::new().expect("cuda");
        let mut mtp_inst = loader::load_model(&path, 64, &load_opts).expect("load tiny inkling 2");
        mtp_inst.inkling_mtp = Some(Box::new(mtp_weights));
        let mtp_opts = DeviceOptions {
            max_context: 64,
            host_routed_experts: true,
            mtp: true,
            ..DeviceOptions::default()
        };
        let mtp_dev = DeviceModel::from_instance(cuda2, mtp_inst, &mtp_opts).expect("mtp device");
        let mut mtp_gen = Generator::new(mtp_dev, greedy_sampler(), NoopDecoder, vec![]);
        let (spec_out, spec_stats) = mtp_gen.run(&prompt, 16, None).expect("mtp greedy");
        assert!(spec_stats.spec_rounds > 0);
        assert_eq!(
            spec_out, plain_out,
            "CUDA sync-free MTP greedy must match plain CUDA greedy identically"
        );

        mtp_gen.reset();
        mtp_gen.set_sampler(Sampler::new(SamplerConfig {
            seed: 42,
            temperature: 0.8,
            top_k: 40,
            top_p: 0.95,
            repeat_penalty: 1.0,
            ..Default::default()
        }));
        let (stoch_out, stoch_stats) = mtp_gen.run(&prompt, 16, None).expect("mtp stochastic");
        assert_eq!(stoch_out.len(), prompt.len() + 16);
        assert!(stoch_stats.spec_rounds > 0);
        assert!(stoch_stats.spec_drafted > 0);
    }
}
