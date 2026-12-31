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

mod attention;
mod audio;
mod budget;
mod cost;
mod decode;
mod dflash2;
mod dspark;
mod dspine2;
mod engram_cache;
mod generate;
mod graphs;
mod host_routed;
mod kv_cache;
mod latent_loop;
mod layer;
mod load;
mod looped;
mod mistral5;
mod mistral5_host;
mod mtp;
mod nextn_mtp;
mod placement;
mod prefill;
mod q8_capture;
mod recurrent;
mod remote_stage;
mod resident;
mod routed;
mod scratch;
mod sidecar;
mod sigma;
mod specache;
mod state;
mod streams;
#[cfg(test)]
mod tests;
mod validate;
mod vision;

use attention::*;
use budget::*;
use decode::*;
pub use engram_cache::EngramCacheStats;
use engram_cache::*;
pub use graphs::GraphStats;
use graphs::*;
use host_routed::*;
pub use kv_cache::DeviceSequenceState;
use kv_cache::*;
pub use layer::LayerShardRange;
use layer::*;
use load::*;
use placement::*;
pub use prefill::PrefillStats;
use recurrent::*;
pub use remote_stage::{RemoteStageBridge, estimate_pipeline_hop_us};
use resident::*;
use routed::*;
use scratch::*;
pub use sidecar::DraftCodebookPlacement;
pub use sigma::{DeviceDenoise, DeviceDenoiseNeed, DeviceSigma};
use specache::*;
use state::*;
pub use state::{
    DEFAULT_PINNED_CHUNK_BYTES, ParkedDeviceSequence, ParkedFootprint, PendingRestore,
    PinnedChunkPool,
};
use streams::{
    DeviceHeadInput, DeviceNgramEmbedding, DeviceResidual, StreamScratch, account_mixer_weights,
    account_ngram_weights, mix_read_maybe_wb, planned_stream_aux_bytes, prepare_ngram_rows,
    run_stream_decoder_layers_inner, stream_dims, upload_mixer, upload_ngram, validate_streams,
};
use validate::*;

use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::path::Path;
use std::rc::Rc;

use mantle_engine::{HFConfig, SidecarArch, SidecarConfig, parse_sidecar_config};

use mantle_engine::forward::{
    MoeScratch, moe_block, moe_block_prerouted, moe_block_seq, moe_routed_rows, moe_scratch_widths,
};
use mantle_engine::kv::KvDtype;
use mantle_engine::loader::{self, LoadError, LoadOptions};
use mantle_engine::model::{Mat, ModelFile};
use mantle_engine::profile::Phase;

use crate::nvtx::{self, nvtx_range};
use crate::profile::{Compute, Cost, Op, Stage, StageGuard, span};
use mantle_engine::runtime::{
    ConvKernel, DeltaNetLayer, GateActivation, HeadInput, Instance, Layer, LoadedVec,
    MoEActivation, MoEExperts, MoELayer, MoEShared, Residual, StackedMat, StackedRows, Weight,
    largest_context_within,
};
use mantle_kernels::gemm::quant::{QuantMat, dequantize_row};
use mantle_kernels::quant::K6_BLOCK_BYTES;
use mcf::DType as ModelDType;

use crate::graph::{CudaGraphExec, capture_graph, capture_graph_no_warmup};
use crate::moe::{
    NativeRoutedBatchScratch, RoutedActivation, TableExpertLayout, TableExpertMatrix,
    TableGateUpLayout, TablePreQuant, TableRoutedBatchScratch, TableRoutedScratch,
    dot_sigmoid_scale_f32, routed_table_ffn_batch, table_mat_regions,
};
use crate::{
    AqSegment, AttentionOutEpilogue, AttentionSplits, Blas, Cuda, CudaError, DECODE_MAX_CHUNKS,
    DType, DeviceBuffer, EmbeddingFormat, EmbeddingTable, GatedActivation, GemmShape, LmHeadScreen,
    PinnedBuffer, QkPrep, QkSide, QuantActivation, QuantK4Segment, QuantSegment, QuantTableSegment,
    QuantTarget, ResidualRmsNorm, StreamEvent, TableFormat, act_mul_quantize, add_vectors,
    add_vectors_n, aq_matvec_f32, aq_matvec_multi_split, argmax_into_n, attention_inner_f16_cache,
    attention_inner_f16_cache_dev, attention_inner_mixed_cache, attention_inner_mixed_cache_dev,
    attn_gate_scale_quant, convert_f32_to_bf16_n, copy_strided_rows, decode_chunks,
    decode_head_warps, deltanet_conv_silu_batch, deltanet_prefill_batch, deltanet_step_gated_quant,
    embed_gather, embed_gather_dev, gelu_mul_n, lm_head_screen_supported_cols,
    lm_head_screen_total_bytes, lm_head_screen_weight_bytes, logit_softcap,
    qk_prep_store_kv_f16_with_rope_slot, qk_prep_store_kv_q8_with_rope_slot,
    qsa_score_blocks_u64_at, qsa_score_blocks_u64_dev, qsa_select_positions,
    qsa_select_positions_dev, qsa_step_tail_compress, qsa_topk_temp_bytes, quant_decode_dp4a,
    quant_decode_dp4a_multi, quant_decode_dp4a_multi_split, quant_decode_k4_dp4a,
    quant_decode_k4_dp4a_multi_split, quant_decode_k6_dp4a, quant_decode_k6_dp4a_multi_split,
    quant_decode_quantize_x, quant_decode_quantize_x_rht64, quant_decode_table_dp4a_multi,
    quant_decode_table_dp4a_multi_split, quant_matvec_int8_blocks, quant_matvec_int8_blocks_multi,
    quant_matvec_k4, quant_matvec_k6, quant_matvec_q4, quant_matvec_table, rmsnorm,
    rmsnorm_gated_heads_quant_opt, rmsnorm_rows, round_bf16_n, scale_by_sigmoid_rows,
    scale_f32_in_place, scale_f32_in_place_n, shortconv_depthwise, shortconv_depthwise_exact,
    shortconv_depthwise_quant, silu_mul_n, small_bf16_matvec_f32_slice, small_bf16_matvec2_f32,
    small_f32_matvec2_f32, split_fused_q_gate, store_kv_pairs_f16, store_kv_pairs_f16_dev,
    store_kv_pairs_q8_row_broadcast, store_kv_pairs_q8_row_broadcast_dev,
    supports_fused_out_gate_quant,
};

fn drop_pending_h2d(event: Option<&StreamEvent>, pending: &mut bool) {
    if *pending {
        if let Some(event) = event {
            let _ = event.synchronize();
        }
        *pending = false;
    }
}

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
    /// The resident set does not fit in the available device memory. `kv` is
    /// for `context` positions (the fitting floor when `fit_context` is set,
    /// otherwise the requested context), and `needed` adds `weights`, `kv`,
    /// `scratch`, and any required fitting headroom. Once weights are uploaded,
    /// `weights` is the larger of the plan and the measured upload.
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
                scratch: _,
                context,
            } => {
                let bytes = |n: &usize| u64::try_from(*n).unwrap_or(u64::MAX).human_count_bytes();
                let overhead = needed.saturating_sub(weights.saturating_add(*kv));
                if overhead > 0 {
                    write!(
                        formatter,
                        "needs {} VRAM (weights {}, KV {} @ {context} ctx, overhead {}), {} free",
                        bytes(needed),
                        bytes(weights),
                        bytes(kv),
                        bytes(&overhead),
                        bytes(free)
                    )
                } else {
                    write!(
                        formatter,
                        "needs {} VRAM (weights {}, KV {} @ {context} ctx), {} free",
                        bytes(needed),
                        bytes(weights),
                        bytes(kv),
                        bytes(free)
                    )
                }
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
    /// Hadamard-rotated FP4 (E2M1) keys and values with per-16 FP8 E4M3 scales (4.5 bits/elem).
    Fp4,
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

/// Configuration for three-tier CUDA SpeCache KV compression and sparse decode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceSpecacheOptions {
    /// Top-K middle positions selected per KV head during decode.
    pub top_k: usize,
    /// Initial attention-sink positions kept pinned in VRAM.
    pub sinks: usize,
    /// Recent sliding-window positions kept pinned in VRAM.
    pub recent: usize,
    /// Per-KV-head CLOCK/LRU hot cache slots in VRAM for middle positions.
    pub hot_cache_slots: usize,
    /// Bit width of the VRAM key proxy (`OneBit` or `TwoBit`).
    pub bits: crate::SpecacheProxyBits,
    /// Whether to apply per-channel mean/RMS calibration to proxy keys.
    pub calibrate_channels: bool,
}

impl Default for DeviceSpecacheOptions {
    fn default() -> Self {
        Self {
            top_k: 128,
            sinks: 4,
            recent: 128,
            hot_cache_slots: 1024,
            bits: crate::SpecacheProxyBits::TwoBit,
            calibrate_channels: true,
        }
    }
}

/// Cumulative runtime telemetry for three-tier CUDA SpeCache.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeviceSpecacheStats {
    /// Decode attention layer invocations that scored the VRAM key proxy.
    pub proxy_steps: u64,
    /// Top-K middle head-row lookups served from the VRAM hot cache.
    pub lru_hits: u64,
    /// Top-K middle head-row misses fetched from paged host KV over PCIe.
    pub lru_misses: u64,
    /// Exact KV bytes transferred host-to-device (LRU misses, prefill tiles, rewind restores).
    pub bytes_fetched_h2d: u64,
    /// Live lazily-allocated host RAM bytes backing Tier-1 paged KV storage.
    pub host_kv_bytes_allocated: usize,
}

/// Strategy for rolling back recurrent/hybrid state when a speculative verify
/// block partially accepts (`0 < keep < len`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VerifyRollbackPolicy {
    /// Use per-row snapshot buffers when free VRAM comfortably fits them;
    /// otherwise fall back to compact replay, device checkpoint, then host
    /// snapshot.
    #[default]
    Auto,
    /// Prefer per-row `[0..B]` state snapshotting for O(1) slot `keep - 1`
    /// restore (falling back cleanly if unsupported or VRAM headroom fails).
    Snapshot,
    /// Force compact pre-conv input replay (skipping per-row state snapshots).
    Replay,
}

/// Rollback mechanism chosen for the most recent verify block.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VerifyRollbackMode {
    #[default]
    None,
    /// Stateless KV rewind (no recurrent, ring-KV, or QSA state).
    KvOnly,
    /// Short-conv device rollback plus ring-KV saved rows.
    DeviceRollback,
    /// Device-resident pre-block checkpoint plus full token/batch replay.
    DeviceCheckpoint,
    /// Host RAM snapshot plus full token/batch replay.
    HostSnapshot,
    /// Device pre-block checkpoint plus compact DeltaNet/n-gram/QSA replay.
    HybridReplay,
    /// Per-row `[0..B]` DeltaNet/n-gram/QSA state snapshots plus O(1) restore.
    HybridSnapshot,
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
    /// VRAM (bytes) reserved for a post-load sidecar drafter. Subtracted from
    /// the planning budget and live free-VRAM checks without enabling manual
    /// `vram_budget` overrides.
    pub sidecar_vram_reserve: usize,
    /// Sidecar architecture to be attached post-load, used to keep auto-QSA
    /// SpeCache enabled for `DFlash2` while skipping it for `DSpine2`.
    pub sidecar_arch: Option<SidecarArch>,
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
    /// When true, `loop_passes` is ignored on non-looped models and clamped to
    /// `1..=max` on looped models (used by `mantle serve` across mixed models).
    pub loop_passes_optional: bool,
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
    /// Optional three-tier CUDA SpeCache configuration (`None` disables SpeCache).
    pub specache: Option<DeviceSpecacheOptions>,
    /// Execute single-token host-routed cold MoE misses on the GPU via PCIe
    /// DMA staging (`Some(true)` forces on, `Some(false)` forces CPU, `None`
    /// reads `MANTLE_COLD_EXPERTS=gpu|cpu`, defaulting to CPU).
    pub cold_experts_gpu: Option<bool>,
    /// Rollback strategy for speculative verify blocks on hybrid models.
    pub draft_verify_rollback: VerifyRollbackPolicy,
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
            sidecar_vram_reserve: 0,
            sidecar_arch: None,
            int8_decode: Int8Decode::Fast,
            kv_type: DeviceKvType::F16,
            graph_replay: true,
            disable_swa: false,
            fit_context: None,
            host_routed_experts: false,
            moe_placement: None,
            loop_passes: None,
            loop_passes_optional: false,
            mma_terms: MmaTerms::One,
            profile: false,
            mtp: false,
            mtp_steps: None,
            specache: None,
            cold_experts_gpu: None,
            draft_verify_rollback: VerifyRollbackPolicy::Auto,
        }
    }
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
    /// Weights left in host memory (offloaded routed experts or offloaded dense
    /// FFN layers); not part of `total_needed`.
    pub host_weight_bytes: usize,
    /// Routed MoE layers whose experts are resident on the device.
    pub device_expert_layers: usize,
    /// Routed MoE layers whose experts remain in host memory.
    pub host_expert_layers: usize,
    /// Host-routed MoE layers equipped with a device-resident expert pool.
    pub host_expert_pool_layers: usize,
    /// Maximum expert capacity across device-resident host-routed expert pools (`0` when none).
    pub host_expert_pool_max_cap: usize,
    /// Pooled host-routed MoE layers backed by pinned host memory.
    pub pinned_host_expert_layers: usize,
    /// Total host RAM bytes pinned across pooled host-routed MoE layers.
    pub pinned_host_expert_bytes: usize,
    /// Dense FFN layers whose weights are resident on the device.
    pub device_dense_ffn_layers: usize,
    /// Dense FFN layers whose weights remain in host memory.
    pub host_dense_ffn_layers: usize,
    pub total_needed: usize,
    /// Device memory the upload took, from the free-memory difference across
    /// weights, scratch and the cuBLAS handle. Compare with
    /// `weight_bytes + scratch_bytes`, which is what the plan counted.
    pub actual_resident_bytes: usize,
    pub free_before: usize,
    /// Free device memory once the KV cache is allocated.
    pub free_after: usize,
    pub total_vram: usize,
    /// VRAM bytes used by SpeCache key proxies and channel calibration (`0` when disabled).
    pub specache_proxy_bytes: usize,
    /// VRAM bytes used by SpeCache head-major exact KV caches (`0` when disabled).
    pub specache_exact_cache_bytes: usize,
    /// Maximum host RAM bytes for Tier-1 paged SpeCache KV at `context` (`0` when disabled).
    pub specache_host_kv_bytes: usize,
    /// `Some(true)` when a vision tower is resident on GPU, `Some(false)` when
    /// kept on host RAM, and `None` when the model has no vision tower.
    pub vision_on_device: Option<bool>,
}

impl ResidencyReport {
    /// Formats a single-line summary of context, FFN/MoE placement, pooling,
    /// pinned host experts, and VRAM footprint.
    pub fn summary(&self) -> String {
        let bytes = |n: usize| u64::try_from(n).unwrap_or(u64::MAX).human_count_bytes();
        let weights = bytes(self.weight_bytes);
        let kv = bytes(self.kv_bytes);
        let free = bytes(self.free_after);
        if self.device_expert_layers + self.host_expert_layers > 0 {
            if self.host_expert_layers == 0 {
                format!(
                    "residency: ctx {}, moe {} dev / 0 host, weights {weights}, kv {kv}, free {free}",
                    self.context, self.device_expert_layers
                )
            } else {
                let pool_detail =
                    match (self.host_expert_pool_layers, self.pinned_host_expert_layers) {
                        (0, 0) => "0 pooled".to_string(),
                        (0, pinned) => format!(
                            "0 pooled, {pinned} pinned {}",
                            bytes(self.pinned_host_expert_bytes)
                        ),
                        (pooled, 0) => format!(
                            "{pooled} pooled cap<={}, 0 pinned",
                            self.host_expert_pool_max_cap
                        ),
                        (pooled, pinned) => format!(
                            "{pooled} pooled cap<={}, {pinned} pinned {}",
                            self.host_expert_pool_max_cap,
                            bytes(self.pinned_host_expert_bytes)
                        ),
                    };
                format!(
                    "residency: ctx {}, moe {} dev / {} host ({pool_detail}), weights {weights}, kv {kv}, free {free}",
                    self.context, self.device_expert_layers, self.host_expert_layers
                )
            }
        } else {
            format!(
                "residency: ctx {}, dense {} dev / {} host, weights {weights}, kv {kv}, free {free}",
                self.context, self.device_dense_ffn_layers, self.host_dense_ffn_layers
            )
        }
    }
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
    max_mamba_proj: usize,
    max_mamba_inner: usize,
    max_mamba_conv_channels: usize,
    max_mamba_heads: usize,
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
            .max(self.max_mamba_inner)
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
    audio: Option<Box<audio::DeviceAudio>>,
    vision: Option<vision::DeviceVision>,
    /// Uploaded once at load (`i32` axis per rotary pair) for 3D MRoPE prefill.
    mrope_axis_map: Option<DeviceBuffer>,
    layers: Vec<DeviceLayer>,
    /// `None` for short-conv layers and shared-KV consumer layers.
    kv: Vec<Option<DeviceKv>>,
    /// Model-wide SpeCache shared scratch, pinned staging, and double-buffered
    /// prefill tiles (`None` when SpeCache is disabled or no layer uses it).
    specache: Option<Box<SpecacheShared>>,
    /// True when loaded with `DeviceOptions::specache.is_some()`.
    specache_enabled: bool,
    scratch: Scratch,
    batch_decode: Option<prefill::DecodeBatchCache>,
    /// The last [`DeviceModel::forward_block`], held until
    /// [`DeviceModel::commit_block`] says how much of it to keep.
    verify_block: Option<prefill::VerifyBlock>,
    verify_device_state: Option<state::VerifyDeviceState>,
    hybrid_rollback: Option<prefill::HybridRollbackState>,
    verify_rollback_policy: VerifyRollbackPolicy,
    last_verify_rollback_mode: VerifyRollbackMode,
    /// Ring-KV rows a verify block overwrote, kept on the device so a partial
    /// accept puts them back without a host snapshot. Grows on first use.
    ring_saved: Vec<prefill::RingRows>,
    /// Three-element device buffer holding `[token_id, kv_pos, rope_pos]` for
    /// captured decode graphs.
    step_meta: DeviceBuffer,
    /// The embedding weight, kept for the per-token host row lookup.
    embedding: Weight,
    /// The table in its stored format when it is resident, so the decode token
    /// is gathered on the device instead of crossing the bus.
    resident_embedding: Option<Resident>,
    /// Optional RMSNorm applied to token embeddings before scaling on
    /// non-looped architectures (such as `muse_glimmer`).
    embedding_norm: Option<DeviceBuffer>,
    per_layer: Option<DevicePerLayerInputs>,
    looped: Option<Box<looped::DeviceLooped>>,
    latent_loop: Option<Box<latent_loop::DeviceLatentLoop>>,
    mistral5: Option<Box<mistral5::DeviceMistral5>>,
    mtp: Option<Box<mtp::DeviceTapDrafter>>,
    nextn_mtp: Option<Box<nextn_mtp::DeviceNextnMtp>>,
    sidecar: Option<Box<dyn sidecar::DeviceSidecarDrafter>>,
    sidecar_capture: Option<SidecarCapture>,
    sidecar_draft_tokens: Option<usize>,
    last_sidecar_drafted: Option<usize>,
    preserve_sidecar_verify: bool,
    last_sidecar_commit: Option<prefill::SidecarCommitRollback>,
    output: Resident,
    /// Optional 2-bit proxy for greedy argmax screening (built when layout,
    /// shape, and spare VRAM allow).
    lm_head_screen: Option<LmHeadScreen>,
    head_input: DeviceHeadInput,
    /// Holds the latest host embedding row until its queued copy completes.
    host_token_row: Vec<f32>,
    /// Holds the latest host per-layer embedding row when `per_layer` is set.
    host_ple_row: Vec<f32>,
    dims: Dims,
    unpadded_vocab_size: usize,
    rms_epsilon: f32,
    post_norm_eps: f32,
    embedding_multiplier: f32,
    mu_p_scale: f32,
    residual_scale: f32,
    lm_head_multiplier: f32,
    final_logit_softcap: f32,
    attn_logit_softcap: f32,
    mamba_cfg: MambaRuntimeConfig,
    /// Cached-int8 decode kernel selected at load.
    int8_decode: Int8Decode,
    /// KV cache storage dtype selected at load.
    kv_type: DeviceKvType,
    pos: usize,
    rope_delta: isize,
    multimodal_prefill_end: usize,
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

pub(super) fn effective_rope_pos(kv_pos: usize, rope_delta: isize) -> Result<usize, DeviceError> {
    if rope_delta == 0 {
        return Ok(kv_pos);
    }
    let pos = (kv_pos as i128) + (rope_delta as i128);
    usize::try_from(pos).map_err(|_| {
        shape(
            "rope_pos",
            format!("effective rope position {kv_pos} + ({rope_delta}) is out of range"),
        )
    })
}

pub(super) fn upload_step_meta(
    cuda: &Cuda,
    step_meta: &DeviceBuffer,
    token: u32,
    kv_pos: usize,
    rope_pos: usize,
) -> Result<(), DeviceError> {
    let tok_i32 = i32::try_from(token)
        .map_err(|_| shape("step_meta", format!("token {token} exceeds i32")))?;
    let kv_pos_i32 = i32::try_from(kv_pos)
        .map_err(|_| shape("step_meta", format!("pos {kv_pos} exceeds i32")))?;
    let rope_pos_i32 = i32::try_from(rope_pos)
        .map_err(|_| shape("step_meta", format!("rope_pos {rope_pos} exceeds i32")))?;
    step_meta.upload_i32_async(cuda, &[tok_i32, kv_pos_i32, rope_pos_i32])?;
    Ok(())
}

impl DeviceModel {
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

    /// Rollback mechanism used by the most recent verify block.
    pub fn last_verify_rollback_mode(&self) -> VerifyRollbackMode {
        self.last_verify_rollback_mode
    }

    /// Override the rollback policy for subsequent verify blocks.
    pub fn set_verify_rollback_policy(&mut self, policy: VerifyRollbackPolicy) {
        self.verify_rollback_policy = policy;
    }

    /// Direct launches, graph launches and replay fallback reasons so far.
    pub fn graph_stats(&self) -> &GraphStats {
        &self.graphs.stats
    }

    /// Decoder layers the model runs.
    pub fn layer_count(&self) -> usize {
        if let Some(ll) = self.latent_loop.as_deref() {
            ll.layer_count()
        } else if let Some(m5) = self.mistral5.as_deref() {
            m5.layer_count()
        } else {
            self.layers.len()
        }
    }

    /// A handle to the per-operation table, when the model was loaded with
    /// [`DeviceOptions::profile`].
    pub fn profile_handle(&self) -> Option<crate::ProfileHandle> {
        self.cuda.profile_handle()
    }

    /// Cumulative three-tier SpeCache statistics across all SpeCache layers, or
    /// `None` when SpeCache is disabled.
    pub fn specache_stats(&self) -> Option<DeviceSpecacheStats> {
        if !self.specache_enabled {
            return None;
        }
        let mut stats = DeviceSpecacheStats::default();
        for cache in self.kv.iter().flatten() {
            if let DeviceKvStorage::Specache(sc) = &cache.storage {
                sc.accumulate_stats(&mut stats);
            }
        }
        Some(stats)
    }

    /// Run one token and return its logits.
    pub fn forward_token(&mut self, token: u32) -> Result<Vec<f32>, DeviceError> {
        let mut logits = Vec::new();
        self.decode_logits_into(token, &mut logits)?;
        Ok(logits)
    }

    fn decode_logits_into(&mut self, token: u32, logits: &mut Vec<f32>) -> Result<(), DeviceError> {
        let _stage = StageGuard::new(&self.cuda, Stage::Decode, 1);
        let start_pos = self.pos;
        self.run_token_step(token, HeadOutput::FullLogits, None)?;
        self.inject_mtp_taps_if_active(start_pos, 1)?;
        // The blocking download is outside graph capture, so the caller's row
        // need not have a stable address between steps.
        logits.resize(self.output_vocab_len(), 0.0);
        self.scratch
            .logits
            .download_f32_prefix(&self.cuda, logits)?;
        if let Some(sc) = self.specache.as_deref_mut() {
            flush_pending_d2h_all(&mut self.kv, sc)?;
        }
        Ok(())
    }

    /// Run one token to advance KV and recurrent state without running the
    /// output head or downloading logits (used during speculative rollback).
    pub(super) fn forward_token_state_only(&mut self, token: u32) -> Result<(), DeviceError> {
        self.run_token_step(token, HeadOutput::None, None)
    }

    /// Run one token and return only the greedy token id, using the device
    /// argmax so the logits vector never crosses the bus.
    pub fn forward_token_argmax(&mut self, token: u32) -> Result<u32, DeviceError> {
        let _stage = StageGuard::new(&self.cuda, Stage::Decode, 1);
        let start_pos = self.pos;
        self.run_token_step(token, HeadOutput::Argmax, None)?;
        self.inject_mtp_taps_if_active(start_pos, 1)?;
        let mut index = [0i32; 1];
        self.scratch
            .argmax_idx
            .download_i32(&self.cuda, &mut index)?;
        if let Some(sc) = self.specache.as_deref_mut() {
            flush_pending_d2h_all(&mut self.kv, sc)?;
        }
        Ok(index[0].max(0) as u32)
    }

    /// True when the 2-bit LM head screen is resident and can serve top-k
    /// candidate screening (up to [`LM_HEAD_SCREEN_MAX_CAND`] exact logits).
    pub fn has_lm_head_screen(&self) -> bool {
        self.lm_head_screen.is_some() && self.looped.as_deref().is_none_or(|l| !l.has_adaptive())
    }

    /// Run one token and return the screened exact `(token_id, logit)` top-k
    /// candidate set (up to [`LM_HEAD_SCREEN_MAX_CAND`] entries) without
    /// downloading the full vocabulary logits. Returns `Ok(None)` when no
    /// 2-bit LM head screen is active.
    pub fn forward_token_screened_topk(
        &mut self,
        token: u32,
    ) -> Result<Option<Vec<(usize, f32)>>, DeviceError> {
        if !self.has_lm_head_screen() {
            return Ok(None);
        }
        let _stage = StageGuard::new(&self.cuda, Stage::Decode, 1);
        let start_pos = self.pos;
        self.run_token_step(token, HeadOutput::ScreenedTopK, None)?;
        self.inject_mtp_taps_if_active(start_pos, 1)?;
        let candidates = self
            .lm_head_screen
            .as_ref()
            .expect("has_lm_head_screen checked above")
            .download_topk(&self.cuda)?;
        if let Some(sc) = self.specache.as_deref_mut() {
            flush_pending_d2h_all(&mut self.kv, sc)?;
        }
        Ok(Some(candidates))
    }

    fn has_host_ffn_layers(&self) -> bool {
        if let Some(ll) = self.latent_loop.as_deref() {
            return ll.has_host_mlp();
        }
        self.layers.iter().any(|layer| {
            matches!(
                layer.ffn,
                DeviceFfn::HostRouted(_) | DeviceFfn::HostDense(_)
            )
        })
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
            && !self.specache_enabled
            && self.nextn_mtp.is_none()
            && self.sidecar.is_none()
            && !self
                .looped
                .as_deref()
                .is_some_and(looped::DeviceLooped::has_adaptive)
            && self
                .mistral5
                .as_deref()
                .is_none_or(|m5| m5.can_graph_token(pos))
            && self.cuda.profile_handle().is_none()
            && !mantle_engine::profile::enabled()
            && !self.has_host_ffn_layers()
            && !self.any_kv_would_overflow_ring(pos)
    }

    /// Configures per-token adaptive loop early-exit for looped models.
    pub fn set_adaptive_loop(
        &mut self,
        config: Option<(
            mantle_engine::inkling::AdaptiveExitRule,
            mantle_engine::inkling::KvSkipPolicy,
        )>,
    ) -> Result<(), DeviceError> {
        let Some(looped) = self.looped.as_deref_mut() else {
            return if config.is_some() {
                Err(unsupported("adaptive loop exit requires a looped model"))
            } else {
                Ok(())
            };
        };
        looped.set_adaptive(&self.cuda, config)
    }

    /// Returns the pass-count histogram collected in adaptive loop mode.
    pub fn adaptive_loop_stats(&self) -> Option<&mantle_engine::inkling::AdaptiveLoopStats> {
        self.looped
            .as_deref()
            .filter(|l| l.has_adaptive())
            .map(looped::DeviceLooped::adaptive_stats)
    }

    /// Clears the adaptive loop pass-count histogram.
    pub fn reset_adaptive_loop_stats(&mut self) {
        if let Some(looped) = self.looped.as_deref_mut() {
            looped.reset_adaptive_stats();
        }
    }

    fn token_graph_key(
        &self,
        pos: usize,
        include_embed: bool,
        head_output: HeadOutput,
    ) -> TokenGraphKey {
        TokenGraphKey {
            mode: self.int8_decode,
            include_embed,
            head_output,
            mtp_taps: self
                .looped
                .as_deref()
                .is_some_and(looped::DeviceLooped::has_taps),
            chunk_counts: if let Some(ll) = self.latent_loop.as_deref() {
                ll.attention_chunk_counts(pos, self.cuda.sm_count())
            } else if let Some(m5) = self.mistral5.as_deref() {
                m5.attention_chunk_counts(pos, self.cuda.sm_count())
            } else {
                attention_chunk_counts(&self.layers, pos, self.cuda.sm_count())
            },
            qsa_cap_blocks: qsa_cap_blocks_for_layers(&self.layers, &self.kv, pos),
        }
    }

    fn run_token_step(
        &mut self,
        token: u32,
        head_output: HeadOutput,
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
        let rope_pos = effective_rope_pos(pos, self.rope_delta)?;
        self.clear_pending_verify();

        if taps.is_none() && self.can_graph_whole_token(pos) {
            let include_embed = self.resident_embedding.is_some() && self.per_layer.is_none();
            upload_step_meta(&self.cuda, &self.step_meta, token, pos, rope_pos)?;

            if !include_embed {
                self.embed_token(token)?;
                self.load_per_layer_inputs(token)?;
            }
            let is_stream = self.head_input.streams().is_some();
            if is_stream {
                prepare_ngram_rows(&self.cuda, &mut self.layers, token)?;
            }

            let key = self.token_graph_key(pos, include_embed, head_output);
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
                embedding_norm,
                per_layer,
                looped,
                latent_loop,
                mistral5,
                output,
                lm_head_screen,
                head_input,
                dims,
                rms_epsilon,
                post_norm_eps,
                residual_scale,
                lm_head_multiplier,
                final_logit_softcap,
                attn_logit_softcap,
                mamba_cfg,
                int8_decode,
                mu_p_scale,
                ..
            } = self;

            graphs.run_token(cuda, key, |cuda| {
                if include_embed {
                    let table = resident_embedding
                        .as_ref()
                        .expect("include_embed requires resident_embedding");
                    if let Some(norm) = embedding_norm.as_ref() {
                        gather_embedding_row_dev(
                            cuda,
                            table,
                            step_meta,
                            &mut scratch.norm,
                            1.0,
                            1.0,
                        )?;
                        rmsnorm(cuda, &mut scratch.x, &scratch.norm, norm, *rms_epsilon)?;
                        if embedding_multiplier != 1.0 {
                            scale_f32_in_place(cuda, &mut scratch.x, embedding_multiplier)?;
                        }
                        if *mu_p_scale != 1.0 {
                            scale_f32_in_place(cuda, &mut scratch.x, *mu_p_scale)?;
                        }
                    } else {
                        gather_embedding_row_dev(
                            cuda,
                            table,
                            step_meta,
                            &mut scratch.x,
                            embedding_multiplier,
                            *mu_p_scale,
                        )?;
                    }
                }
                let screen = match head_output {
                    HeadOutput::FullLogits | HeadOutput::None => None,
                    HeadOutput::Argmax => lm_head_screen.as_ref().map(|s| (s, false)),
                    HeadOutput::ScreenedTopK => lm_head_screen.as_ref().map(|s| (s, true)),
                };
                let screened = if let Some(ll) = latent_loop.as_deref_mut() {
                    let output_norm = head_input.norm().ok_or_else(|| {
                        shape(
                            "output_norm",
                            "latent-loop model requires a single output norm",
                        )
                    })?;
                    latent_loop::run_latent_loop_core_layers(
                        cuda,
                        blas,
                        scratch,
                        output,
                        screen,
                        output_norm,
                        ll,
                        *rms_epsilon,
                        *lm_head_multiplier,
                        *final_logit_softcap,
                        *int8_decode,
                        pos,
                        Some(step_meta),
                    )?
                } else if let Some(m5) = mistral5.as_deref_mut() {
                    let output_norm = head_input.norm().ok_or_else(|| {
                        shape(
                            "output_norm",
                            "mistral5 model requires a single output norm",
                        )
                    })?;
                    mistral5::run_mistral5_core_layers(
                        cuda,
                        blas,
                        scratch,
                        output,
                        screen,
                        output_norm,
                        m5,
                        *rms_epsilon,
                        *lm_head_multiplier,
                        *final_logit_softcap,
                        *int8_decode,
                        pos,
                        Some(step_meta),
                        head_output,
                    )?
                } else if let Some(looped) = looped.as_deref_mut() {
                    let output_norm = head_input.norm().ok_or_else(|| {
                        shape("output_norm", "looped model requires a single output norm")
                    })?;
                    looped::run_looped_core_layers(
                        cuda,
                        blas,
                        layers,
                        scratch,
                        output,
                        screen,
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
                        None,
                    )?
                } else {
                    run_decoder_layers_inner(
                        cuda,
                        blas,
                        layers,
                        kv,
                        None,
                        scratch,
                        step_meta,
                        per_layer.as_ref(),
                        output,
                        screen,
                        head_input,
                        token,
                        pos,
                        rope_pos,
                        0,
                        dims,
                        *rms_epsilon,
                        *post_norm_eps,
                        *residual_scale,
                        *lm_head_multiplier,
                        *final_logit_softcap,
                        *attn_logit_softcap,
                        *mamba_cfg,
                        *int8_decode,
                        Some(step_meta),
                        None,
                        is_stream,
                        None,
                        head_output == HeadOutput::None,
                        None,
                    )?
                };
                if head_output == HeadOutput::Argmax && !screened {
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

        let screened = self.run_core(token, head_output, taps)?;
        if head_output == HeadOutput::Argmax && !screened {
            argmax_into_n(
                &self.cuda,
                &self.scratch.logits,
                self.output_vocab_len(),
                &mut self.scratch.argmax_idx,
            )?;
        }
        Ok(())
    }

    /// Cumulative hit/miss/eviction statistics and VRAM footprint of the
    /// device-side n-gram PLE cache across all stream layers.
    pub fn engram_cache_stats(&self) -> EngramCacheStats {
        aggregate_engram_cache_stats(&self.layers)
    }

    /// Resize (or disable with `0`) the per-layer VRAM engram row cache.
    pub fn set_engram_vram_cache_rows(&mut self, capacity_rows: usize) -> Result<(), DeviceError> {
        for layer in &mut self.layers {
            if let Some(ngram) = layer.ngram_embed.as_deref_mut() {
                ngram.tier.attach_vram_cache(&self.cuda, capacity_rows)?;
            }
        }
        Ok(())
    }

    /// Read-only SSD -> host RAM -> VRAM lookahead prefetch for upcoming
    /// drafted tokens without advancing model position or n-gram history.
    pub fn prefetch_engram_tokens(&mut self, tokens: &[u32]) -> Result<(), DeviceError> {
        prefetch_ngram_layers_to_vram(&self.cuda, &mut self.layers, tokens)
    }

    pub(super) fn has_engram_layers(&self) -> bool {
        self.layers.iter().any(|layer| layer.ngram_embed.is_some())
    }

    /// True when a sidecar speculative drafter (`DFlash 2`, `DSpine2`, or `DSpark`) is attached.
    pub fn has_sidecar(&self) -> bool {
        self.sidecar.is_some()
    }

    /// Resident VRAM footprint in bytes of the attached sidecar drafter and
    /// its capture/boundary buffers (`0` when none is attached).
    pub fn sidecar_residency_bytes(&self) -> usize {
        self.sidecar
            .as_deref()
            .map_or(0, sidecar::DeviceSidecarDrafter::vram_bytes)
            + self
                .sidecar_capture
                .as_ref()
                .map_or(0, SidecarCapture::vram_bytes)
    }

    /// Overrides the maximum draft tokens proposed per round by an attached
    /// sidecar drafter (`None` uses the drafter's default `max_draft_tokens`).
    pub fn set_sidecar_draft_tokens(&mut self, tokens: Option<usize>) -> Result<(), DeviceError> {
        let Some(sidecar) = self.sidecar.as_deref_mut() else {
            return Err(unsupported("no sidecar drafter attached"));
        };
        let max_tokens = sidecar.max_draft_tokens();
        self.sidecar_draft_tokens = match tokens {
            None | Some(0) => None,
            Some(n) if n <= max_tokens => Some(n),
            Some(n) => {
                return Err(unsupported(format!(
                    "sidecar draft_tokens {n} exceeds drafter max_draft_tokens {max_tokens}"
                )));
            }
        };
        sidecar.on_explicit_draft_tokens(self.sidecar_draft_tokens.is_some());
        Ok(())
    }

    /// Sets the sampling-time confidence override (`0.0` disables scoring for
    /// lossless parity) on an attached sidecar drafter.
    pub fn set_sidecar_confidence(&mut self, confidence: f64) -> Result<(), DeviceError> {
        if !(0.0..=1.0).contains(&confidence) {
            return Err(unsupported(format!(
                "draft confidence {confidence} outside [0, 1]"
            )));
        }
        let Some(sidecar) = self.sidecar.as_deref_mut() else {
            return Err(unsupported("no sidecar drafter attached"));
        };
        sidecar.set_confidence(confidence)
    }

    /// Toggle MTP speculative decoding at runtime (no-op if not loaded with `mtp`).
    pub fn set_mtp_enabled(&mut self, enabled: bool) {
        if let Some(mtp) = self.mtp.as_deref_mut() {
            mtp.set_enabled(enabled);
        }
        if let Some(nextn) = self.nextn_mtp.as_deref_mut() {
            nextn.set_enabled(enabled);
        }
    }

    /// Draft tokens per speculative round when MTP is loaded, or `None`.
    pub fn mtp_draft_tokens(&self) -> Option<usize> {
        self.mtp
            .as_deref()
            .map(mtp::DeviceTapDrafter::draft_tokens)
            .or_else(|| {
                self.nextn_mtp
                    .as_deref()
                    .map(nextn_mtp::DeviceNextnMtp::draft_tokens)
            })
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
        self.run_core(token, HeadOutput::FullLogits, Some(&mut taps))?;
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

    /// Compute per-layer inputs: project the scaled embedding into the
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
        head_output: HeadOutput,
        taps: Option<&mut Vec<Vec<f32>>>,
    ) -> Result<bool, DeviceError> {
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
        if self.latent_loop.is_some() {
            if taps.is_some() {
                return Err(unsupported(
                    "latent-loop forward_token_with_taps is not supported on CUDA",
                ));
            }
            return self.run_latent_loop_core(head_output);
        }
        if self.mistral5.is_some() {
            if taps.is_some() {
                return Err(unsupported(
                    "mistral5 forward_token_with_taps is not supported on CUDA",
                ));
            }
            return self.run_mistral5_core(head_output);
        }
        if self.looped.is_some() {
            return self.run_looped_core(head_output, taps);
        }
        self.load_per_layer_inputs(token)?;
        self.run_decoder_layers(token, 0, head_output, taps)
    }

    fn run_embedded_token(&mut self, token: u32, row: &[f32]) -> Result<(), DeviceError> {
        self.scratch.x.upload_f32_at(&self.cuda, 0, row)?;
        self.scale_embedding(branch_scale(self.embedding_multiplier))?;
        self.load_per_layer_inputs(token)?;
        let _ = self.run_decoder_layers(token, 0, HeadOutput::FullLogits, None)?;
        Ok(())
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
            if let Some(norm) = &self.embedding_norm {
                gather_embedding_row(
                    &self.cuda,
                    table,
                    token as usize,
                    &mut self.scratch.norm,
                    1.0,
                    1.0,
                )?;
                rmsnorm(
                    &self.cuda,
                    &mut self.scratch.x,
                    &self.scratch.norm,
                    norm,
                    self.rms_epsilon,
                )?;
                drop(_span);
                return self.scale_embedding(embedding_multiplier);
            }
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
        if let Some(norm) = &self.embedding_norm {
            rmsnorm(
                &self.cuda,
                &mut self.scratch.norm,
                &self.scratch.x,
                norm,
                self.rms_epsilon,
            )?;
            looped::copy_d2d(
                &self.cuda,
                &self.scratch.x,
                0,
                &self.scratch.norm,
                0,
                self.dims.hidden,
            )?;
        }
        self.scale_embedding(embedding_multiplier)
    }

    fn scale_embedding(&mut self, embedding_multiplier: f32) -> Result<(), DeviceError> {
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
        head_output: HeadOutput,
        taps: Option<&mut Vec<Vec<f32>>>,
    ) -> Result<bool, DeviceError> {
        let pos = self.pos;
        let rope_pos = effective_rope_pos(pos, self.rope_delta)?;
        self.clear_pending_verify();

        let DeviceModel {
            graphs,
            blas,
            cuda,
            layers,
            kv,
            specache,
            scratch,
            step_meta,
            embedding,
            resident_embedding,
            head_input,
            host_token_row: _,
            per_layer,
            nextn_mtp,
            output,
            lm_head_screen,
            dims,
            rms_epsilon,
            post_norm_eps,
            embedding_multiplier,
            mu_p_scale,
            residual_scale,
            lm_head_multiplier,
            final_logit_softcap,
            attn_logit_softcap,
            mamba_cfg,
            int8_decode,
            sidecar_capture,
            pos: model_pos,
            ..
        } = self;

        if first == 0
            && let Some(nextn) = nextn_mtp.as_deref_mut()
            && nextn.has_last_h()
            && nextn.position() + 1 == pos
        {
            nextn.step_internal(
                cuda,
                blas,
                scratch,
                nextn_mtp::HiddenSource::SelfPrev,
                token,
                embedding,
                resident_embedding.as_ref(),
                *embedding_multiplier,
                *mu_p_scale,
                *rms_epsilon,
                *attn_logit_softcap,
                *int8_decode,
                output,
                None,
                *lm_head_multiplier,
                *final_logit_softcap,
                false,
                None,
            )?;
        }

        let active_capture = if head_output == HeadOutput::None {
            None
        } else {
            if let Some(cap) = sidecar_capture.as_mut() {
                cap.prepare_slot(cuda, SidecarCaptureSlot::Decode, 1, dims.hidden)?;
            }
            sidecar_capture.as_mut()
        };

        let screen = match head_output {
            HeadOutput::FullLogits | HeadOutput::None => None,
            HeadOutput::Argmax => lm_head_screen.as_ref().map(|s| (s, false)),
            HeadOutput::ScreenedTopK => lm_head_screen.as_ref().map(|s| (s, true)),
        };
        let screened = run_decoder_layers_inner(
            cuda,
            blas,
            layers,
            kv,
            specache.as_deref_mut(),
            scratch,
            step_meta,
            per_layer.as_ref(),
            output,
            screen,
            head_input,
            token,
            pos,
            rope_pos,
            first,
            dims,
            *rms_epsilon,
            *post_norm_eps,
            *residual_scale,
            *lm_head_multiplier,
            *final_logit_softcap,
            *attn_logit_softcap,
            *mamba_cfg,
            *int8_decode,
            None,
            Some(graphs),
            false,
            taps,
            head_output == HeadOutput::None,
            active_capture,
        )?;
        if let Some(nextn) = nextn_mtp.as_deref_mut()
            && let Some(ss) = scratch.streams.as_ref()
        {
            nextn.save_h_prev(cuda, &ss.state, 0)?;
        }
        *model_pos += 1;
        if head_output != HeadOutput::None && self.sidecar.is_some() {
            self.commit_sidecar_taps(pos, 1, SidecarCaptureSlot::Decode, false)?;
        }
        Ok(screened)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::device) enum SidecarCaptureSlot {
    Decode,
    Batch,
    Verify,
}

/// Rolling `[3, target_hidden]` F32 pre-mixer input history for one target GDN layer.
pub(super) struct GdnBoundaryRing {
    pub(super) layer: usize,
    pub(super) buf: DeviceBuffer,
    pub(super) verify_inputs: Option<DeviceBuffer>,
    pub(super) prev_buf: Option<DeviceBuffer>,
    pub(super) valid: [bool; 3],
    pub(super) prev_valid: [bool; 3],
    pub(super) verify_rows: usize,
    pub(super) has_prev: bool,
}

fn push_boundary_rows(
    cuda: &Cuda,
    buf: &DeviceBuffer,
    valid: &mut [bool; 3],
    src: &DeviceBuffer,
    src_row_offset: usize,
    rows: usize,
    hidden: usize,
) -> Result<(), DeviceError> {
    if rows == 0 {
        return Ok(());
    }
    if rows >= 3 {
        let off = (src_row_offset + rows - 3) * hidden;
        looped::copy_d2d(cuda, buf, 0, src, off, 3 * hidden)?;
        *valid = [true, true, true];
    } else if rows == 2 {
        looped::copy_d2d(cuda, buf, 0, buf, 2 * hidden, hidden)?;
        looped::copy_d2d(cuda, buf, hidden, src, src_row_offset * hidden, 2 * hidden)?;
        *valid = [valid[2], true, true];
    } else {
        looped::copy_d2d(cuda, buf, 0, buf, hidden, hidden)?;
        looped::copy_d2d(cuda, buf, hidden, buf, 2 * hidden, hidden)?;
        looped::copy_d2d(cuda, buf, 2 * hidden, src, src_row_offset * hidden, hidden)?;
        *valid = [valid[1], valid[2], true];
    }
    Ok(())
}

impl GdnBoundaryRing {
    pub(super) fn new(cuda: &Cuda, layer: usize, hidden: usize) -> Result<Self, DeviceError> {
        let mut buf = cuda.alloc_f32(3 * hidden)?;
        scale_f32_in_place(cuda, &mut buf, 0.0)?;
        Ok(Self {
            layer,
            buf,
            verify_inputs: None,
            prev_buf: None,
            valid: [false; 3],
            prev_valid: [false; 3],
            verify_rows: 0,
            has_prev: false,
        })
    }

    pub(super) fn reset(&mut self, cuda: &Cuda) -> Result<(), DeviceError> {
        scale_f32_in_place(cuda, &mut self.buf, 0.0)?;
        self.valid = [false; 3];
        self.prev_valid = [false; 3];
        self.verify_rows = 0;
        self.has_prev = false;
        Ok(())
    }

    pub(super) fn push_rows(
        &mut self,
        cuda: &Cuda,
        src: &DeviceBuffer,
        src_row_offset: usize,
        rows: usize,
        hidden: usize,
    ) -> Result<(), DeviceError> {
        push_boundary_rows(
            cuda,
            &self.buf,
            &mut self.valid,
            src,
            src_row_offset,
            rows,
            hidden,
        )
    }

    pub(super) fn record_verify_inputs(
        &mut self,
        cuda: &Cuda,
        src: &DeviceBuffer,
        rows: usize,
        hidden: usize,
    ) -> Result<(), DeviceError> {
        let need = rows * hidden;
        if self.verify_inputs.as_ref().is_none_or(|b| b.len() < need) {
            self.verify_inputs = Some(cuda.alloc_f32(need.max(16 * hidden))?);
        }
        let dst = self
            .verify_inputs
            .as_ref()
            .expect("verify_inputs allocated");
        looped::copy_d2d(cuda, dst, 0, src, 0, need)?;
        self.verify_rows = rows;
        Ok(())
    }

    pub(super) fn commit_verify(
        &mut self,
        cuda: &Cuda,
        keep: usize,
        hidden: usize,
    ) -> Result<(), DeviceError> {
        let recorded = self.verify_rows;
        self.verify_rows = 0;
        if keep == 0 {
            return Ok(());
        }
        if keep > recorded {
            return Err(shape(
                "sidecar gdn boundary",
                format!("keep {keep} exceeds recorded {recorded} verify rows"),
            ));
        }
        let src = self
            .verify_inputs
            .as_ref()
            .ok_or_else(|| shape("sidecar gdn boundary", "missing verify_inputs buffer"))?;
        push_boundary_rows(cuda, &self.buf, &mut self.valid, src, 0, keep, hidden)
    }

    pub(super) fn save_prev(&mut self, cuda: &Cuda, hidden: usize) -> Result<(), DeviceError> {
        let len = 3 * hidden;
        if self.prev_buf.as_ref().is_none_or(|b| b.len() < len) {
            self.prev_buf = Some(cuda.alloc_f32(len)?);
        }
        let dst = self.prev_buf.as_ref().expect("prev_buf allocated");
        looped::copy_d2d(cuda, dst, 0, &self.buf, 0, len)?;
        self.prev_valid = self.valid;
        self.has_prev = true;
        Ok(())
    }

    pub(super) fn restore_prev(&mut self, cuda: &Cuda, hidden: usize) -> Result<(), DeviceError> {
        if !self.has_prev {
            return Err(shape(
                "sidecar gdn boundary",
                "missing saved pre-verify boundary state",
            ));
        }
        let src = self
            .prev_buf
            .as_ref()
            .ok_or_else(|| shape("sidecar gdn boundary", "missing prev_buf"))?;
        looped::copy_d2d(cuda, &self.buf, 0, src, 0, 3 * hidden)?;
        self.valid = self.prev_valid;
        self.verify_rows = 0;
        self.has_prev = false;
        Ok(())
    }

    pub(super) fn byte_len(&self) -> usize {
        self.buf.byte_len()
            + self
                .verify_inputs
                .as_ref()
                .map_or(0, DeviceBuffer::byte_len)
            + self.prev_buf.as_ref().map_or(0, DeviceBuffer::byte_len)
    }
}

pub(in crate::device) struct SidecarTapBuffers {
    pub(super) rows_cap: usize,
    pub(super) hidden_taps: Vec<(usize, DeviceBuffer)>,
    pub(super) aux_prev_taps: Vec<(usize, DeviceBuffer)>,
    pub(super) final_hidden: Option<DeviceBuffer>,
    pub(super) qsa_pool: Vec<(usize, DeviceBuffer)>,
    pub(super) qsa_indices: Vec<(usize, DeviceBuffer, Vec<usize>, usize)>,
}

impl SidecarTapBuffers {
    fn new(
        cuda: &Cuda,
        spec: &sidecar::SidecarTapSpec,
        rows: usize,
        hidden: usize,
        qsa_max_k: &[(usize, usize)],
        qsa_rows: usize,
    ) -> Result<Self, DeviceError> {
        let mut hidden_taps = Vec::with_capacity(spec.hidden_layers.len());
        for &layer in &spec.hidden_layers {
            hidden_taps.push((layer, cuda.alloc_f32(rows * hidden)?));
        }
        let mut aux_prev_taps = Vec::with_capacity(spec.aux_prev_layers.len());
        for &layer in &spec.aux_prev_layers {
            aux_prev_taps.push((layer, cuda.alloc_f32(rows * hidden)?));
        }
        let final_hidden = if spec.needs_final_hidden {
            Some(cuda.alloc_f32(rows * hidden)?)
        } else {
            None
        };
        let mut qsa_pool = Vec::with_capacity(qsa_max_k.len());
        for &(layer, max_k) in qsa_max_k {
            qsa_pool.push((layer, cuda.alloc_i32((qsa_rows * max_k).max(1))?));
        }
        Ok(Self {
            rows_cap: rows,
            hidden_taps,
            aux_prev_taps,
            final_hidden,
            qsa_pool,
            qsa_indices: Vec::with_capacity(qsa_max_k.len()),
        })
    }

    pub(super) fn reclaim_qsa_pool(&mut self) {
        for (layer, buf, _, _) in self.qsa_indices.drain(..) {
            self.qsa_pool.push((layer, buf));
        }
    }

    pub(super) fn take_qsa_buf(&mut self, layer: usize) -> Option<DeviceBuffer> {
        self.qsa_pool
            .iter()
            .position(|(l, _)| *l == layer)
            .map(|idx| self.qsa_pool.swap_remove(idx).1)
    }

    pub(super) fn push_qsa_active(
        &mut self,
        layer: usize,
        buf: DeviceBuffer,
        row_lens: Vec<usize>,
        row_stride: usize,
    ) {
        self.qsa_indices.push((layer, buf, row_lens, row_stride));
    }

    pub(super) fn record_hidden(
        &mut self,
        cuda: &Cuda,
        layer: usize,
        src: &DeviceBuffer,
        rows: usize,
        hidden: usize,
        src_stride: usize,
    ) -> Result<(), DeviceError> {
        let Some((_, dst)) = self.hidden_taps.iter_mut().find(|(l, _)| *l == layer) else {
            return Ok(());
        };
        if src_stride == hidden {
            looped::copy_d2d(cuda, dst, 0, src, 0, rows * hidden)
        } else {
            copy_strided_rows(cuda, dst, src, rows, hidden, src_stride, 0)?;
            Ok(())
        }
    }

    pub(super) fn record_aux_prev(
        &mut self,
        cuda: &Cuda,
        layer: usize,
        src: &DeviceBuffer,
        rows: usize,
        hidden: usize,
    ) -> Result<(), DeviceError> {
        let Some((_, dst)) = self.aux_prev_taps.iter_mut().find(|(l, _)| *l == layer) else {
            return Ok(());
        };
        looped::copy_d2d(cuda, dst, 0, src, 0, rows * hidden)
    }

    pub(super) fn record_final_hidden(
        &mut self,
        cuda: &Cuda,
        src: &DeviceBuffer,
        rows: usize,
        hidden: usize,
    ) -> Result<(), DeviceError> {
        let Some(dst) = self.final_hidden.as_ref() else {
            return Ok(());
        };
        looped::copy_d2d(cuda, dst, 0, src, 0, rows * hidden)
    }

    pub(super) fn byte_len(&self) -> usize {
        self.hidden_taps
            .iter()
            .map(|(_, b)| b.byte_len())
            .sum::<usize>()
            + self
                .aux_prev_taps
                .iter()
                .map(|(_, b)| b.byte_len())
                .sum::<usize>()
            + self.final_hidden.as_ref().map_or(0, DeviceBuffer::byte_len)
            + self
                .qsa_pool
                .iter()
                .map(|(_, b)| b.byte_len())
                .sum::<usize>()
            + self
                .qsa_indices
                .iter()
                .map(|(_, b, _, _)| b.byte_len())
                .sum::<usize>()
    }
}

pub(in crate::device) struct SidecarCapture {
    pub(in crate::device) tap_spec: sidecar::SidecarTapSpec,
    pub(in crate::device) qsa_max_k: Vec<(usize, usize)>,
    pub(in crate::device) decode_taps: Option<SidecarTapBuffers>,
    pub(in crate::device) batch_taps: Option<SidecarTapBuffers>,
    pub(in crate::device) verify_taps: Option<SidecarTapBuffers>,
    pub(in crate::device) gdn_boundaries: Vec<GdnBoundaryRing>,
}

impl SidecarCapture {
    pub(in crate::device) fn new(
        cuda: &Cuda,
        tap_spec: sidecar::SidecarTapSpec,
        layers: &[DeviceLayer],
        effective_target_layers: usize,
        hidden: usize,
    ) -> Result<Self, DeviceError> {
        let mut qsa_max_k = Vec::with_capacity(tap_spec.qsa_layers.len());
        for &layer in &tap_spec.qsa_layers {
            let attn = layers
                .get(layer)
                .and_then(|l| l.attention.as_ref())
                .filter(|a| a.owns_kv)
                .ok_or_else(|| {
                    unsupported(format!(
                        "sidecar tap layer {layer} is not a KV-owning attention layer"
                    ))
                })?;
            let qsa = attn.qsa_indexer.as_ref().ok_or_else(|| {
                unsupported(format!("sidecar tap layer {layer} has no QSA indexer"))
            })?;
            let keep = qsa.budget / qsa.compress_ratio;
            let max_k = (keep + 1) * qsa.compress_ratio - 1;
            qsa_max_k.push((layer, max_k));
        }
        let mut gdn_boundaries = Vec::with_capacity(tap_spec.gdn_layers.len());
        for &layer in &tap_spec.gdn_layers {
            if layers
                .get(layer)
                .and_then(|l| l.delta_net.as_ref())
                .is_none()
            {
                return Err(unsupported(format!(
                    "sidecar GDN tap layer {layer} is not a DeltaNet layer"
                )));
            }
            gdn_boundaries.push(GdnBoundaryRing::new(cuda, layer, hidden)?);
        }
        for &layer in &tap_spec.hidden_layers {
            if layer > effective_target_layers {
                return Err(unsupported(format!(
                    "sidecar tap layer {layer} out of range for {effective_target_layers} target layers"
                )));
            }
        }
        for &layer in &tap_spec.aux_prev_layers {
            if layer >= layers.len() {
                return Err(unsupported(format!(
                    "sidecar aux_prev tap layer {layer} out of range for {} target layers",
                    layers.len()
                )));
            }
        }
        let decode_taps = Some(SidecarTapBuffers::new(
            cuda, &tap_spec, 1, hidden, &qsa_max_k, 1,
        )?);
        Ok(Self {
            tap_spec,
            qsa_max_k,
            decode_taps,
            batch_taps: None,
            verify_taps: None,
            gdn_boundaries,
        })
    }

    pub(in crate::device) fn slot_buffers(
        &self,
        slot: SidecarCaptureSlot,
    ) -> Option<&SidecarTapBuffers> {
        match slot {
            SidecarCaptureSlot::Decode => self.decode_taps.as_ref(),
            SidecarCaptureSlot::Batch => self.batch_taps.as_ref(),
            SidecarCaptureSlot::Verify => self.verify_taps.as_ref(),
        }
    }

    pub(in crate::device) fn slot_buffers_mut(
        &mut self,
        slot: SidecarCaptureSlot,
    ) -> Option<&mut SidecarTapBuffers> {
        match slot {
            SidecarCaptureSlot::Decode => self.decode_taps.as_mut(),
            SidecarCaptureSlot::Batch => self.batch_taps.as_mut(),
            SidecarCaptureSlot::Verify => self.verify_taps.as_mut(),
        }
    }

    pub(in crate::device) fn prepare_slot(
        &mut self,
        cuda: &Cuda,
        slot: SidecarCaptureSlot,
        rows: usize,
        hidden: usize,
    ) -> Result<&mut SidecarTapBuffers, DeviceError> {
        let qsa_rows = rows;
        let target = match slot {
            SidecarCaptureSlot::Decode => &mut self.decode_taps,
            SidecarCaptureSlot::Batch => &mut self.batch_taps,
            SidecarCaptureSlot::Verify => &mut self.verify_taps,
        };
        if target.as_ref().is_none_or(|b| b.rows_cap < rows) {
            *target = Some(SidecarTapBuffers::new(
                cuda,
                &self.tap_spec,
                rows,
                hidden,
                &self.qsa_max_k,
                qsa_rows,
            )?);
        }
        let bufs = target.as_mut().expect("tap slot allocated");
        bufs.reclaim_qsa_pool();
        Ok(bufs)
    }

    pub(in crate::device) fn capture_aux_and_gdn(
        &mut self,
        cuda: &Cuda,
        slot: SidecarCaptureSlot,
        layer: usize,
        normed: &DeviceBuffer,
        rows: usize,
        hidden: usize,
    ) -> Result<(), DeviceError> {
        if let Some(bufs) = self.slot_buffers_mut(slot) {
            bufs.record_aux_prev(cuda, layer, normed, rows, hidden)?;
        }
        if let Some(ring) = self.gdn_boundaries.iter_mut().find(|r| r.layer == layer) {
            if slot == SidecarCaptureSlot::Verify {
                ring.record_verify_inputs(cuda, normed, rows, hidden)?;
            } else {
                ring.push_rows(cuda, normed, 0, rows, hidden)?;
            }
        }
        Ok(())
    }

    pub(in crate::device) fn capture_decode_qsa(
        &mut self,
        cuda: &Cuda,
        layer: usize,
        pos: usize,
        qsa: &DeviceQsaIndexer,
        qs: &QsaScratch,
    ) -> Result<(), DeviceError> {
        if !self.tap_spec.qsa_layers.contains(&layer) {
            return Ok(());
        }
        let complete = (pos + 1) / qsa.compress_ratio;
        let keep = qsa.budget / qsa.compress_ratio;
        if complete <= keep {
            return Ok(());
        }
        let selected_len = keep * qsa.compress_ratio + ((pos + 1) - complete * qsa.compress_ratio);
        if let Some(bufs) = self.slot_buffers_mut(SidecarCaptureSlot::Decode)
            && let Some(dst) = bufs.take_qsa_buf(layer)
        {
            looped::copy_d2d(cuda, &dst, 0, &qs.selected_pos, 0, selected_len)?;
            bufs.push_qsa_active(layer, dst, vec![selected_len], selected_len);
        }
        Ok(())
    }

    pub(super) fn reset(&mut self, cuda: &Cuda) -> Result<(), DeviceError> {
        if let Some(bufs) = self.decode_taps.as_mut() {
            bufs.reclaim_qsa_pool();
        }
        if let Some(bufs) = self.batch_taps.as_mut() {
            bufs.reclaim_qsa_pool();
        }
        if let Some(bufs) = self.verify_taps.as_mut() {
            bufs.reclaim_qsa_pool();
        }
        for ring in &mut self.gdn_boundaries {
            ring.reset(cuda)?;
        }
        Ok(())
    }

    pub(super) fn evict_verify(&mut self) {
        self.verify_taps = None;
        for ring in &mut self.gdn_boundaries {
            ring.verify_inputs = None;
            ring.verify_rows = 0;
            ring.prev_buf = None;
            ring.prev_valid = [false; 3];
            ring.has_prev = false;
        }
    }

    pub(super) fn vram_bytes(&self) -> usize {
        self.decode_taps
            .as_ref()
            .map_or(0, SidecarTapBuffers::byte_len)
            + self
                .batch_taps
                .as_ref()
                .map_or(0, SidecarTapBuffers::byte_len)
            + self
                .verify_taps
                .as_ref()
                .map_or(0, SidecarTapBuffers::byte_len)
            + self
                .gdn_boundaries
                .iter()
                .map(GdnBoundaryRing::byte_len)
                .sum::<usize>()
    }
}

type SidecarGdnRefs<'a> = (
    Vec<(usize, &'a DeviceBuffer)>,
    Vec<(usize, &'a DeviceBuffer, [bool; 3])>,
    Vec<sidecar::TargetGdnView<'a>>,
);

impl DeviceModel {
    pub(in crate::device) fn collect_sidecar_gdn_refs<'a>(
        layers: &'a [DeviceLayer],
        capture: &'a SidecarCapture,
    ) -> SidecarGdnRefs<'a> {
        let mut gdn_states = Vec::with_capacity(capture.gdn_boundaries.len());
        let mut gdn_boundaries = Vec::with_capacity(capture.gdn_boundaries.len());
        let mut gdn_views = Vec::with_capacity(capture.gdn_boundaries.len());
        for ring in &capture.gdn_boundaries {
            if let Some(dn) = layers.get(ring.layer).and_then(|l| l.delta_net.as_ref()) {
                gdn_states.push((ring.layer, &dn.recurrent_state));
                gdn_boundaries.push((ring.layer, &ring.buf, ring.valid));
                gdn_views.push(sidecar::TargetGdnView {
                    layer: ring.layer,
                    rec_state: &dn.recurrent_state,
                    boundary_x: &ring.buf,
                    boundary_valid: ring.valid,
                });
            }
        }
        (gdn_states, gdn_boundaries, gdn_views)
    }

    pub(in crate::device) fn make_sidecar_ctx<'a>(
        &'a self,
        gdn_states: &'a [(usize, &'a DeviceBuffer)],
        gdn_boundaries: &'a [(usize, &'a DeviceBuffer, [bool; 3])],
        target_pos: usize,
    ) -> sidecar::SidecarTargetCtx<'a> {
        sidecar::SidecarTargetCtx {
            cuda: &self.cuda,
            blas: &self.blas,
            mma_terms: self.mma_terms,
            int8_decode: self.int8_decode,
            embedding: &self.embedding,
            resident_embedding: self.resident_embedding.as_ref(),
            embedding_norm: self
                .embedding_norm
                .as_ref()
                .or_else(|| self.looped.as_deref().and_then(|l| l.embedding_norm_buf())),
            output: &self.output,
            lm_head_screen: self.lm_head_screen.as_ref(),
            target_hidden: self.dims.hidden,
            embedding_multiplier: self.embedding_multiplier,
            mu_p_scale: self.mu_p_scale,
            lm_head_multiplier: self.lm_head_multiplier,
            final_logit_softcap: self.final_logit_softcap,
            rms_epsilon: self.rms_epsilon,
            unpadded_vocab_size: self.output_vocab_len(),
            kv_cache: &self.kv,
            gdn_states,
            gdn_boundaries,
            target_pos,
        }
    }

    pub(in crate::device) fn commit_sidecar_taps(
        &mut self,
        start_pos: usize,
        seq_len: usize,
        slot: SidecarCaptureSlot,
        is_verify: bool,
    ) -> Result<(), DeviceError> {
        let (Some(mut sidecar), Some(mut capture)) =
            (self.sidecar.take(), self.sidecar_capture.take())
        else {
            return Ok(());
        };
        let target_pos = if is_verify { start_pos } else { self.pos };
        let res = (|| -> Result<(), DeviceError> {
            let (gdn_states, gdn_boundaries, gdn_views) =
                Self::collect_sidecar_gdn_refs(&self.layers, &capture);
            let ctx = self.make_sidecar_ctx(&gdn_states, &gdn_boundaries, target_pos);
            let bufs = capture
                .slot_buffers(slot)
                .ok_or_else(|| shape("sidecar", "missing captured tap buffers"))?;
            let taps = sidecar::SidecarCapturedTaps {
                start_pos,
                seq_len,
                hidden_taps: &bufs.hidden_taps,
                aux_prev_taps: &bufs.aux_prev_taps,
                final_hidden: bufs.final_hidden.as_ref(),
                gdn_views: &gdn_views,
                qsa_indices: &bufs.qsa_indices,
            };
            if is_verify {
                sidecar.on_verify_taps(&ctx, &taps)
            } else {
                sidecar.on_target_commit(&ctx, &taps)
            }
        })();
        if let Some(bufs) = capture.slot_buffers_mut(slot) {
            bufs.reclaim_qsa_pool();
        }
        self.sidecar = Some(sidecar);
        self.sidecar_capture = Some(capture);
        res
    }

    pub(in crate::device) fn commit_sidecar_block(
        &mut self,
        keep: usize,
    ) -> Result<(), DeviceError> {
        let (Some(mut sidecar), Some(mut capture)) =
            (self.sidecar.take(), self.sidecar_capture.take())
        else {
            return Ok(());
        };
        let target_pos = self.pos;
        let hidden = self.dims.hidden;
        let res = (|| -> Result<(), DeviceError> {
            for ring in &mut capture.gdn_boundaries {
                ring.save_prev(&self.cuda, hidden)?;
                ring.commit_verify(&self.cuda, keep, hidden)?;
            }
            let (gdn_states, gdn_boundaries, _) =
                Self::collect_sidecar_gdn_refs(&self.layers, &capture);
            let ctx = self.make_sidecar_ctx(&gdn_states, &gdn_boundaries, target_pos);
            sidecar.on_commit_block(&ctx, keep)
        })();
        self.sidecar = Some(sidecar);
        self.sidecar_capture = Some(capture);
        res
    }
}
