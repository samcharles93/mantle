//! Per-layer device structures: attention, short-conv, DeltaNet, per-layer inputs and FFN kinds.

use super::*;

/// Per-layer feed-forward (and per-layer-input) gated activation.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(super) enum FfnActivation {
    Silu,
    Gelu,
}

pub(super) fn parse_ffn_activation(raw: &str) -> Result<FfnActivation, DeviceError> {
    let lower = raw.to_ascii_lowercase();
    if lower.is_empty() || lower == "silu" {
        Ok(FfnActivation::Silu)
    } else if lower.contains("gelu") {
        Ok(FfnActivation::Gelu)
    } else {
        Err(unsupported(format!("FFN activation {raw:?}")))
    }
}

pub(super) fn apply_activation_mul(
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
pub(super) struct DeviceAttention {
    pub(super) wq: Resident,
    /// Absent on shared-KV consumer layers.
    pub(super) wk: Option<Resident>,
    /// Absent on shared-KV consumer layers and on `value_from_key` layers that
    /// omit a separate value projection.
    pub(super) wv: Option<Resident>,
    pub(super) wo: Resident,
    /// Standalone output gate (`gate_proj`), applied before `wo`.
    pub(super) gate: Option<Resident>,
    pub(super) gate_per_head: bool,
    /// Query projection packs `[q_0 | gate_0 | q_1 | gate_1 ...]`.
    pub(super) fused_q_gate: bool,
    /// Per-head Q/K norm weights (`head_dim` elements, shared across heads via
    /// `rmsnorm_rows` / `rmsnorm_rows_pair`).
    pub(super) q_norm: Option<DeviceBuffer>,
    pub(super) k_norm: Option<DeviceBuffer>,
    /// All-ones `head_dim` weight vector for weightless per-head V RMSNorm on
    /// non-consumer layers with `apply_v_norm`.
    pub(super) v_ones: Option<Rc<DeviceBuffer>>,
    pub(super) q_bias: Option<DeviceBuffer>,
    pub(super) k_bias: Option<DeviceBuffer>,
    pub(super) v_bias: Option<DeviceBuffer>,
    pub(super) rope_inv_freq: Rc<DeviceBuffer>,
    pub(super) rope_half: usize,
    pub(super) rope_scale: f32,
    pub(super) apply_rope: bool,
    pub(super) head_count: usize,
    pub(super) head_dim: usize,
    pub(super) q_dim: usize,
    pub(super) kv_heads: usize,
    pub(super) kv_stride: usize,
    pub(super) window: usize,
    pub(super) scale: f32,
    pub(super) value_from_key: bool,
    /// The layer whose KV cache this layer reads.
    pub(super) kv_source: usize,
    /// False on a shared-KV consumer layer, which reads `kv_source`'s cache and
    /// writes nothing.
    pub(super) owns_kv: bool,
    /// Why the batched prefill gate refuses this layer's RoPE setup, if it
    /// does (the reference's `batchedLayerEligible` NoRoPE and table checks).
    pub(super) prefill_blocker: Option<String>,
    /// Query-selected attention indexer weights and config, when present.
    pub(super) qsa_indexer: Option<Box<DeviceQsaIndexer>>,
    /// Llama 4 long-context query scale `(beta, original_max)`, when configured.
    pub(super) llama4_query_scale: Option<(f64, i64)>,
    /// Key multiplier (Falcon-H1 MuP `key_multiplier`, 1.0 otherwise).
    pub(super) key_scale: f32,
}

/// Llama 4 position-dependent query scale factor:
/// `1 + beta * ln(1 + floor(pos / original_max))`.
pub(super) fn llama4_scale_at(beta: f64, original_max: i64, pos: usize) -> f32 {
    if (pos as i64) < original_max {
        return 1.0;
    }
    let blocks = (pos as f64 / original_max as f64).floor();
    (1.0 + beta * (1.0 + blocks).ln()) as f32
}

/// Static device weights and metadata for one attention layer's QSA indexer.
pub(super) struct DeviceQsaIndexer {
    pub(super) qk_proj: Resident,
    pub(super) q_norm: DeviceBuffer,
    pub(super) k_norm: DeviceBuffer,
    pub(super) heads: usize,
    pub(super) head_dim: usize,
    pub(super) budget: usize,
    pub(super) compress_ratio: usize,
    pub(super) apply_rope: bool,
}

/// The LFM2/LFM3 short-conv block of one recurrent layer.
///
/// The short-conv fast path is quantized-only: a dense BF16/F32 in- or
/// out-projection runs the depthwise stage with separate multiply and add
/// (matching the host fallback). The ordinary CUDA kernel contracts those into
/// FMA, a different rounding, so `exact` selects the non-contracting kernel for
/// the dense case. Both stay on device.
pub(super) struct DeviceShortConv {
    /// Row-major `[embd, klen]` f32, uploaded once.
    pub(super) kernel: DeviceBuffer,
    /// `embd * (klen - 1)` f32, oldest-first; updated in place per token.
    pub(super) state: DeviceBuffer,
    pub(super) in_proj: Resident,
    pub(super) out_proj: Resident,
    pub(super) embd: usize,
    pub(super) klen: usize,
    pub(super) exact: bool,
    /// What a verify block needs to rebuild `state` after any kept prefix
    /// without rerunning the layer. `None` until the first such block.
    pub(super) rollback: Option<ShortConvRollback>,
}

/// The state before a verify block and the block's gated conv inputs. The
/// state after keeping `k` rows is the state rotate over the first `k` rows,
/// so a partial accept costs one small kernel instead of a second prefill.
pub(super) struct ShortConvRollback {
    pub(super) before: DeviceBuffer,
    /// `[cap, embd]`; rows `..rows` hold the last recorded block.
    pub(super) bx: DeviceBuffer,
    pub(super) cap: usize,
    /// Rows the last recorded block held. 0 when nothing is recorded.
    pub(super) rows: usize,
    /// Record the next batched pass. Cleared once it has.
    pub(super) armed: bool,
}

/// Model-level per-layer inputs.
///
/// `embeddings` remains on the host and is decoded row by row per token so the
/// large `[vocab, layers * hidden_size]` table does not consume device VRAM.
pub(super) struct DevicePerLayerInputs {
    pub(super) embeddings: Weight,
    pub(super) projection: Resident,
    pub(super) projection_norm: DeviceBuffer,
    pub(super) hidden_size: usize,
    pub(super) layer_count: usize,
    pub(super) embedding_scale: f32,
    pub(super) projection_scale: f32,
    pub(super) input_scale: f32,
}

impl DevicePerLayerInputs {
    pub(super) fn total_size(&self) -> usize {
        self.layer_count * self.hidden_size
    }
}

/// One layer's per-layer input (PLE) gated residual weights.
pub(super) struct DevicePleLayer {
    pub(super) input_gate: Resident,
    pub(super) projection: Resident,
    pub(super) post_norm: DeviceBuffer,
}

/// Saved pre-conv verify-block inputs for one DeltaNet layer so a partial
/// accept replays `keep` steps of conv + recurrence without re-running MoE or
/// attention.
pub(super) struct DeltaNetReplay {
    pub(super) qkv: DeviceBuffer,
    pub(super) a: DeviceBuffer,
    pub(super) b: DeviceBuffer,
    pub(super) cap: usize,
    pub(super) rows: usize,
    pub(super) armed: bool,
}

/// One layer's Gated DeltaNet linear-attention block (Qwen3.5).
pub(super) struct DeviceDeltaNet {
    pub(super) qkv_proj: Resident,
    pub(super) a_proj: Resident,
    pub(super) b_proj: Resident,
    pub(super) z_proj: Resident,
    pub(super) out_proj: Resident,
    pub(super) conv_kernel: DeviceBuffer,
    pub(super) conv_state: DeviceBuffer,
    pub(super) norm: DeviceBuffer,
    pub(super) a_log: DeviceBuffer,
    pub(super) dt_bias: DeviceBuffer,
    pub(super) recurrent_state: DeviceBuffer,
    pub(super) num_key_heads: usize,
    pub(super) num_value_heads: usize,
    pub(super) head_key_dim: usize,
    pub(super) head_value_dim: usize,
    pub(super) value_dim: usize,
    pub(super) conv_dim: usize,
    pub(super) conv_klen: usize,
    pub(super) output_gate: GateActivation,
    pub(super) replay: Option<DeltaNetReplay>,
}

/// Model-level attention/SSM multipliers and Mamba runtime parameters
/// (Falcon-H1 / Granite-MoE-Hybrid).
#[derive(Clone, Copy, Debug)]
pub(super) struct MambaRuntimeConfig {
    pub(super) attn_in_scale: f32,
    pub(super) attn_out_scale: f32,
    pub(super) ssm_in_scale: f32,
    pub(super) ssm_out_scale: f32,
    pub(super) rms_norm: bool,
    pub(super) norm_before_gate: bool,
}

impl MambaRuntimeConfig {
    pub(super) fn from_config(config: &mantle_engine::runtime::ModelConfig) -> Self {
        Self {
            attn_in_scale: config.attention_in_multiplier,
            attn_out_scale: config.attention_out_multiplier,
            ssm_in_scale: config.ssm_in_multiplier,
            ssm_out_scale: config.ssm_out_multiplier,
            rms_norm: config.mamba_rms_norm,
            norm_before_gate: config.mamba_norm_before_gate,
        }
    }

    pub(super) fn has_attn_in_scale(self) -> bool {
        self.attn_in_scale != 0.0 && self.attn_in_scale != 1.0
    }

    pub(super) fn has_attn_out_scale(self) -> bool {
        self.attn_out_scale != 0.0 && self.attn_out_scale != 1.0
    }

    pub(super) fn has_ssm_in_scale(self) -> bool {
        self.ssm_in_scale != 0.0 && self.ssm_in_scale != 1.0
    }

    pub(super) fn has_ssm_out_scale(self) -> bool {
        self.ssm_out_scale != 0.0 && self.ssm_out_scale != 1.0
    }
}

/// One layer's Falcon-H1 / Granite-MoE-Hybrid Mamba selective state-space block.
pub(super) struct DeviceMamba {
    pub(super) in_proj: Resident,
    pub(super) out_proj: Resident,
    pub(super) conv_kernel: DeviceBuffer,
    pub(super) conv_bias: Option<DeviceBuffer>,
    pub(super) a_log: DeviceBuffer,
    pub(super) d: DeviceBuffer,
    pub(super) dt_bias: DeviceBuffer,
    pub(super) norm: Option<DeviceBuffer>,
    pub(super) conv_state: DeviceBuffer,
    pub(super) ssm_state: DeviceBuffer,
    pub(super) inner: usize,
    pub(super) head_count: usize,
    pub(super) head_dim: usize,
    pub(super) d_state: usize,
    pub(super) groups: usize,
    pub(super) group_size: usize,
    pub(super) conv_channels: usize,
    pub(super) conv_klen: usize,
    pub(super) d_in_proj: usize,
    pub(super) controls: mantle_engine::runtime::MixerControls,
}

/// Per-layer resident parameters.
pub(super) struct DeviceLayer {
    pub(super) residual: DeviceResidual,
    pub(super) post_attn_norm: Option<DeviceBuffer>,
    pub(super) post_ffn_norm: Option<DeviceBuffer>,
    pub(super) attention: Option<DeviceAttention>,
    pub(super) short_conv: Option<DeviceShortConv>,
    pub(super) delta_net: Option<DeviceDeltaNet>,
    pub(super) mamba: Option<DeviceMamba>,
    pub(super) ngram_embed: Option<Box<DeviceNgramEmbedding>>,
    pub(super) ffn: DeviceFfn,
    pub(super) ffn_activation: FfnActivation,
    pub(super) round_bf16: bool,
    pub(super) layer_scale: f32,
    pub(super) ple: Option<DevicePleLayer>,
    pub(super) block: Option<Box<looped::DeviceBlockLayer>>,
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
pub(super) enum DeviceFfn {
    /// A gated FFN resident on the device.
    Dense(Box<DenseFfn>),
    /// A dense gated FFN kept in host memory and evaluated on the CPU when the
    /// full model exceeds device VRAM.
    HostDense(Box<HostDenseFfn>),
    /// Routed experts left in host memory and run on the CPU. See
    /// [`HostRoutedFfn`].
    HostRouted(Box<HostRoutedFfn>),
    /// Routed experts resident on the device (`NVFP4`/`MXFP8` or level-table
    /// `nq4`/`tq`).
    DeviceRouted(Box<DeviceRoutedFfn>),
}

/// A dense gated FFN resident on the device.
pub(super) struct DenseFfn {
    pub(super) up: Resident,
    pub(super) gate: Resident,
    pub(super) down: Resident,
    pub(super) width: usize,
}

struct HostDenseBufs {
    pinned_in: PinnedBuffer,
    pinned_out: PinnedBuffer,
    d2h_event: StreamEvent,
    h2d_event: StreamEvent,
    h2d_pending: bool,
    host_in: Vec<f32>,
    host_out: Vec<f32>,
    scratch: mantle_engine::forward::DenseFfnHostScratch,
}

impl Drop for HostDenseBufs {
    fn drop(&mut self) {
        drop_pending_h2d(Some(&self.h2d_event), &mut self.h2d_pending);
    }
}

/// A dense gated FFN kept in host memory and evaluated on CPU threads.
pub(super) struct HostDenseFfn {
    pub(super) up: Weight,
    pub(super) gate: Weight,
    pub(super) down: Weight,
    pub(super) hidden: usize,
    bufs: std::cell::RefCell<HostDenseBufs>,
}

impl HostDenseFfn {
    pub(super) fn new(
        cuda: &Cuda,
        up: Weight,
        gate: Weight,
        down: Weight,
        hidden: usize,
    ) -> Result<Self, DeviceError> {
        let width = up.rows();
        Ok(Self {
            up,
            gate,
            down,
            hidden,
            bufs: std::cell::RefCell::new(HostDenseBufs {
                pinned_in: cuda.alloc_pinned_f32(hidden)?,
                pinned_out: cuda.alloc_pinned_f32(hidden)?,
                d2h_event: StreamEvent::new(cuda)?,
                h2d_event: StreamEvent::new(cuda)?,
                h2d_pending: false,
                host_in: Vec::new(),
                host_out: Vec::new(),
                scratch: mantle_engine::forward::DenseFfnHostScratch::new(hidden, width),
            }),
        })
    }

    pub(super) fn weight_bytes(&self) -> usize {
        self.up
            .raw()
            .len()
            .saturating_add(self.gate.raw().len())
            .saturating_add(self.down.raw().len())
    }

    pub(super) fn run_single(
        &self,
        cuda: &Cuda,
        x_dev: &DeviceBuffer,
        y_dev: &mut DeviceBuffer,
        activation: FfnActivation,
        round_bf16: bool,
    ) -> Result<(), DeviceError> {
        let hidden = self.hidden;
        let mut bufs = self.bufs.borrow_mut();
        let HostDenseBufs {
            pinned_in,
            pinned_out,
            d2h_event,
            h2d_event,
            h2d_pending,
            scratch,
            ..
        } = &mut *bufs;
        x_dev.download_f32_into_pinned(cuda, pinned_in, hidden)?;
        d2h_event.record(cuda)?;
        d2h_event.synchronize()?;
        if *h2d_pending {
            h2d_event.synchronize()?;
            *h2d_pending = false;
        }
        mantle_engine::forward::dense_ffn_host(
            &mut pinned_out.as_mut_slice()[..hidden],
            &self.up,
            &self.gate,
            &self.down,
            &pinned_in.as_slice()[..hidden],
            activation == FfnActivation::Gelu,
            round_bf16,
            scratch,
        )
        .map_err(|err| unsupported(format!("host dense FFN: {err}")))?;
        y_dev.upload_f32_from_pinned(cuda, pinned_out, hidden)?;
        h2d_event.record(cuda)?;
        *h2d_pending = true;
        Ok(())
    }

    pub(super) fn run_batch(
        &self,
        cuda: &Cuda,
        x_dev: &DeviceBuffer,
        y_dev: &mut DeviceBuffer,
        n: usize,
        activation: FfnActivation,
        round_bf16: bool,
    ) -> Result<(), DeviceError> {
        if n == 0 {
            return Ok(());
        }
        if n == 1 {
            return self.run_single(cuda, x_dev, y_dev, activation, round_bf16);
        }
        let elems = n * self.hidden;
        let mut bufs = self.bufs.borrow_mut();
        if bufs.host_in.len() < elems {
            bufs.host_in.resize(elems, 0.0);
        }
        if bufs.host_out.len() < elems {
            bufs.host_out.resize(elems, 0.0);
        }
        let HostDenseBufs {
            host_in,
            host_out,
            scratch,
            ..
        } = &mut *bufs;
        x_dev.download_f32_prefix(cuda, &mut host_in[..elems])?;
        mantle_engine::prefill::dense_ffn_host_batch(
            &mut host_out[..elems],
            &self.up,
            &self.gate,
            &self.down,
            &host_in[..elems],
            n,
            activation == FfnActivation::Gelu,
            round_bf16,
            scratch,
        )
        .map_err(|err| unsupported(format!("host dense FFN batch: {err}")))?;
        y_dev.upload_f32_at(cuda, 0, &host_out[..elems])?;
        Ok(())
    }
}

impl DeviceFfn {
    pub(super) fn dense(&self) -> Option<&DenseFfn> {
        match self {
            Self::Dense(ffn) => Some(ffn),
            Self::HostDense(_) | Self::HostRouted(_) | Self::DeviceRouted(_) => None,
        }
    }
}
