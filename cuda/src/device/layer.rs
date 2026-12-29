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
    /// A dense gated FFN kept in host memory when the full model exceeds
    /// device VRAM; single-token decode and small/fallback batches run on the
    /// CPU while batched prefill streams matrices over PCIe to GPU Tensor Cores.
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::prefill::{
        Gemm, GemmScratch, HOST_DENSE_STREAM_MIN_N, HostDenseStreamState, QuantReuse,
        host_dense_stream_env_enabled, try_run_host_dense_streamed,
    };

    fn seeded_values(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let unit = ((state >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
                unit * scale
            })
            .collect()
    }

    fn make_aq4_256_weight(name: &str, rows: usize, cols: usize, seed: u64) -> Weight {
        let vals = seeded_values(rows * cols, seed, 0.14);
        let dtype = mcf::aq_dtype(mcf::AqForm::Offset);
        let raw = mcf::encode_aq_tensor(&vals, rows, cols, dtype).expect("encode aq4-256");
        let mat = Mat::from_owned_raw(rows, cols, dtype, raw).expect("aq4 mat");
        Weight::QuantRaw {
            name: name.to_string(),
            mat,
        }
    }

    fn make_nq4_weight(name: &str, rows: usize, cols: usize, seed: u64) -> Weight {
        let vals = seeded_values(rows * cols, seed, 0.14);
        let (dtype, raw) = mcf::encode_nq_tensor(&vals, rows, cols, 32).expect("encode nq4");
        let mat = Mat::from_owned_raw(rows, cols, dtype, raw).expect("nq4 mat");
        Weight::QuantRaw {
            name: name.to_string(),
            mat,
        }
    }

    fn make_f16_weight(name: &str, rows: usize, cols: usize, seed: u64) -> Weight {
        let vals = seeded_values(rows * cols, seed, 0.14);
        let mut raw = Vec::with_capacity(vals.len() * 2);
        for v in vals {
            raw.extend_from_slice(&mcf::float32_to_fp16(v).to_le_bytes());
        }
        let mat = Mat::from_owned(rows, cols, ModelDType::F16, raw).expect("f16 mat");
        Weight::Dense {
            name: name.to_string(),
            mat,
        }
    }

    fn make_gemm_scratch(cuda: &Cuda, n: usize, hidden: usize, width: usize) -> GemmScratch {
        let widest = hidden.max(width);
        let blocks = widest.div_ceil(32);
        GemmScratch {
            bf16: vec![
                cuda.alloc_bf16(n * hidden).expect("bf16 hidden"),
                cuda.alloc_bf16(n * width).expect("bf16 width"),
            ],
            xq: cuda.alloc_i8(n * blocks * 32).expect("xq"),
            xsc: cuda.alloc_f32(n * blocks).expect("xsc"),
            xq2: cuda.alloc_i8(n * blocks * 32).expect("xq2"),
            xsc2: cuda.alloc_f32(n * blocks).expect("xsc2"),
            reuse: QuantReuse::default(),
        }
    }

    #[test]
    fn host_dense_stream_env_switch_parses_disable_values() {
        assert!(host_dense_stream_env_enabled(None));
        assert!(host_dense_stream_env_enabled(Some("1")));
        assert!(host_dense_stream_env_enabled(Some("true")));
        assert!(!host_dense_stream_env_enabled(Some("0")));
        assert!(!host_dense_stream_env_enabled(Some("false")));
        assert!(!host_dense_stream_env_enabled(Some("OFF")));
        assert!(!host_dense_stream_env_enabled(Some("no")));
    }

    #[test]
    fn host_dense_streamed_prefill_matches_cpu_reference() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let blas = Blas::new(&cuda).expect("blas");
        let gemm = Gemm::new(&cuda, &blas, MmaTerms::One);

        let hidden = 256usize;
        let width = 512usize;
        let max_n = 32usize;
        let mut gemm_scratch = make_gemm_scratch(&cuda, max_n, hidden, width);
        let mut stream_state = HostDenseStreamState::Uninitialized;

        let x_dev = cuda.alloc_f32(max_n * hidden).expect("x_dev");
        let mut up_buf = cuda.alloc_f32(max_n * width).expect("up_buf");
        let mut gate_buf = cuda.alloc_f32(max_n * width).expect("gate_buf");
        let mut act_buf = cuda.alloc_f32(max_n * width).expect("act_buf");
        let mut down_buf = cuda.alloc_f32(max_n * hidden).expect("down_buf");

        let cases: [(&str, HostDenseFfn, f32, f32); 3] = [
            (
                "aq4-256",
                HostDenseFfn::new(
                    &cuda,
                    make_aq4_256_weight("l0.ffn_up", width, hidden, 101),
                    make_aq4_256_weight("l0.ffn_gate", width, hidden, 202),
                    make_aq4_256_weight("l0.ffn_down", hidden, width, 303),
                    hidden,
                )
                .expect("aq4 host dense"),
                0.05,
                0.03,
            ),
            (
                "nq4-32",
                HostDenseFfn::new(
                    &cuda,
                    make_nq4_weight("l1.ffn_up", width, hidden, 404),
                    make_nq4_weight("l1.ffn_gate", width, hidden, 505),
                    make_nq4_weight("l1.ffn_down", hidden, width, 606),
                    hidden,
                )
                .expect("nq4 host dense"),
                0.05,
                0.03,
            ),
            (
                "f16",
                HostDenseFfn::new(
                    &cuda,
                    make_f16_weight("l2.ffn_up", width, hidden, 707),
                    make_f16_weight("l2.ffn_gate", width, hidden, 808),
                    make_f16_weight("l2.ffn_down", hidden, width, 909),
                    hidden,
                )
                .expect("f16 host dense"),
                1e-3,
                1e-3,
            ),
        ];

        // Below `HOST_DENSE_STREAM_MIN_N`, streaming declines so callers stay on
        // the CPU path.
        let small_n = HOST_DENSE_STREAM_MIN_N - 1;
        let declined = try_run_host_dense_streamed(
            &gemm,
            &mut gemm_scratch,
            &mut stream_state,
            &cases[0].1,
            &x_dev,
            &mut up_buf,
            &mut gate_buf,
            &mut act_buf,
            &mut down_buf,
            small_n,
            0,
            FfnActivation::Silu,
            false,
            1.0,
            1.0,
        )
        .expect("small-n gate");
        assert!(!declined, "n={small_n} must fall back to CPU");

        let mut cpu_scratch = mantle_engine::forward::DenseFfnHostScratch::new(hidden, width);

        for (layer_idx, (label, host, max_abs_tol, rel_l2_tol)) in cases.iter().enumerate() {
            for &n in &[8usize, 32usize] {
                let x_host =
                    seeded_values(n * hidden, 1000 + layer_idx as u64 * 37 + n as u64, 0.5);
                x_dev.upload_f32_at(&cuda, 0, &x_host).expect("upload x");
                cuda.synchronize().expect("sync x upload");

                for &activation in &[FfnActivation::Silu, FfnActivation::Gelu] {
                    let streamed = try_run_host_dense_streamed(
                        &gemm,
                        &mut gemm_scratch,
                        &mut stream_state,
                        host,
                        &x_dev,
                        &mut up_buf,
                        &mut gate_buf,
                        &mut act_buf,
                        &mut down_buf,
                        n,
                        layer_idx,
                        activation,
                        false,
                        1.0,
                        1.0,
                    )
                    .expect("streamed host dense FFN");
                    assert!(
                        streamed,
                        "{label} n={n} {activation:?}: expected GPU streamed path"
                    );

                    let mut got = vec![0.0f32; n * hidden];
                    down_buf
                        .download_f32_prefix(&cuda, &mut got)
                        .expect("download gpu output");

                    let mut expected = vec![0.0f32; n * hidden];
                    mantle_engine::prefill::dense_ffn_host_batch(
                        &mut expected,
                        &host.up,
                        &host.gate,
                        &host.down,
                        &x_host,
                        n,
                        activation == FfnActivation::Gelu,
                        false,
                        &mut cpu_scratch,
                    )
                    .expect("cpu reference");

                    let mut max_abs_err = 0.0f32;
                    let mut max_ref = 0.0f32;
                    let mut sq_err = 0.0f64;
                    let mut sq_ref = 0.0f64;
                    for (&g, &e) in got.iter().zip(expected.iter()) {
                        assert!(
                            g.is_finite() && e.is_finite(),
                            "{label} n={n} {activation:?}: non-finite value got={g} ref={e}"
                        );
                        max_abs_err = max_abs_err.max((g - e).abs());
                        max_ref = max_ref.max(e.abs());
                        let diff = f64::from(g - e);
                        let rv = f64::from(e);
                        sq_err += diff * diff;
                        sq_ref += rv * rv;
                    }
                    assert!(
                        max_ref > 1e-2,
                        "{label} n={n} {activation:?}: degenerate reference max={max_ref}"
                    );
                    let rel_l2 = (sq_err / sq_ref).sqrt() as f32;
                    assert!(
                        max_abs_err <= max_abs_tol * max_ref.max(1.0) && rel_l2 <= *rel_l2_tol,
                        "{label} n={n} {activation:?}: max_abs_err={max_abs_err} (max_ref={max_ref}), rel_l2={rel_l2}"
                    );
                }
            }
        }
    }
}
