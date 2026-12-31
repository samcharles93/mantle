//! Per-token scratch buffers and their planned sizes.

use super::*;

/// Mode controlling whether cold MoE misses execute on GPU staging or CPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ColdStageMode {
    ForceOn,
    ForceOff,
    Auto,
}

/// Calibration state machine for [`ColdStageMode::Auto`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ColdStageCalib {
    WarmupCpu(u32),
    ProbeCpu {
        rem: u32,
        total_ns: u64,
    },
    WarmupGpu {
        rem: u32,
        cpu_total_ns: u64,
    },
    ProbeGpu {
        rem: u32,
        cpu_total_ns: u64,
        gpu_total_ns: u64,
    },
    Locked(bool),
}

/// Execution path chosen by [`ColdExpertStageSlot::next_action`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ColdStageAction {
    /// Run cold experts on CPU without timing.
    Cpu,
    /// Run cold experts on CPU and record elapsed nanoseconds via `record_cpu`.
    CpuProbe,
    /// Run cold experts on GPU cold-stage without timing.
    Gpu,
    /// Run cold experts on GPU cold-stage with device sync and record elapsed
    /// nanoseconds via `record_gpu`.
    GpuProbe,
}

fn parse_cold_stage_mode(val: Option<&str>) -> ColdStageMode {
    match val.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "t" | "true" | "on" | "yes" | "y") => ColdStageMode::ForceOn,
        Some("0" | "f" | "false" | "off" | "no" | "n") => ColdStageMode::ForceOff,
        _ => ColdStageMode::Auto,
    }
}

fn cold_stage_mode_from_env() -> ColdStageMode {
    let val = std::env::var("MANTLE_CUDA_COLD_STAGE").ok();
    parse_cold_stage_mode(val.as_deref())
}

/// Per-token QSA indexer scoring and Top-K selection scratch.
pub(super) struct QsaScratch {
    pub(super) qk: DeviceBuffer,
    pub(super) q_normed: DeviceBuffer,
    pub(super) key_avg: DeviceBuffer,
    pub(super) key_normed: DeviceBuffer,
    pub(super) keys: DeviceBuffer,
    pub(super) topk_keys: DeviceBuffer,
    pub(super) kept_unsorted: DeviceBuffer,
    pub(super) kept_sorted: DeviceBuffer,
    pub(super) selected_pos: DeviceBuffer,
    pub(super) topk_temp: DeviceBuffer,
}

impl QsaScratch {
    pub(super) fn new(cuda: &Cuda, dims: &Dims) -> Result<Self, DeviceError> {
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

    pub(super) fn planned_bytes(dims: &Dims) -> Result<usize, DeviceError> {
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

    pub(super) fn byte_len(&self) -> usize {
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
pub(super) struct DeltaScratch {
    pub(super) qkv: DeviceBuffer,
    pub(super) conv: DeviceBuffer,
    pub(super) q: DeviceBuffer,
    pub(super) k: DeviceBuffer,
    pub(super) v: DeviceBuffer,
    pub(super) a: DeviceBuffer,
    pub(super) b: DeviceBuffer,
    pub(super) z: DeviceBuffer,
    pub(super) out: DeviceBuffer,
}

impl DeltaScratch {
    pub(super) fn new(cuda: &Cuda, dims: &Dims) -> Result<Self, CudaError> {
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

    pub(super) fn byte_len(&self) -> usize {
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

/// Per-token Mamba scratch buffers, allocated only when the model has at
/// least one Mamba layer.
pub(super) struct MambaScratch {
    pub(super) input: DeviceBuffer,
    pub(super) proj: DeviceBuffer,
    pub(super) conv_out: DeviceBuffer,
    pub(super) y: DeviceBuffer,
    pub(super) y_gated: DeviceBuffer,
    pub(super) out: DeviceBuffer,
}

impl MambaScratch {
    pub(super) fn new(cuda: &Cuda, dims: &Dims) -> Result<Self, CudaError> {
        Ok(Self {
            input: cuda.alloc_f32(dims.hidden)?,
            proj: cuda.alloc_f32(dims.max_mamba_proj)?,
            conv_out: cuda.alloc_f32(dims.max_mamba_conv_channels)?,
            y: cuda.alloc_f32(dims.max_mamba_inner)?,
            y_gated: cuda.alloc_f32(dims.max_mamba_inner)?,
            out: cuda.alloc_f32(dims.hidden)?,
        })
    }

    pub(super) fn byte_len(&self) -> usize {
        self.input.byte_len()
            + self.proj.byte_len()
            + self.conv_out.byte_len()
            + self.y.byte_len()
            + self.y_gated.byte_len()
            + self.out.byte_len()
    }
}

/// Optional shared GPU staging pool for executing single-token cold MoE
/// misses over PCIe DMA instead of host CPU matvecs.
pub(super) struct ColdExpertStageSlot {
    pub(super) enabled: bool,
    pub(super) failed: bool,
    pub(super) stage: Option<crate::moe::TableColdExpertStage>,
    pub(super) mode: ColdStageMode,
    pub(super) calib: ColdStageCalib,
}

impl ColdExpertStageSlot {
    pub(super) const WARMUP_CALLS: u32 = 2;
    pub(super) const PROBE_CALLS: u32 = 8;

    #[cfg(test)]
    pub(super) fn new(enabled: bool) -> Self {
        let mode = if enabled {
            ColdStageMode::ForceOn
        } else {
            ColdStageMode::ForceOff
        };
        Self {
            enabled,
            failed: false,
            stage: None,
            mode,
            calib: ColdStageCalib::Locked(enabled),
        }
    }

    pub(super) fn from_env() -> Self {
        let mode = cold_stage_mode_from_env();
        let (enabled, calib) = match mode {
            ColdStageMode::ForceOn => (true, ColdStageCalib::Locked(true)),
            ColdStageMode::ForceOff => (false, ColdStageCalib::Locked(false)),
            ColdStageMode::Auto => (false, ColdStageCalib::WarmupCpu(Self::WARMUP_CALLS)),
        };
        Self {
            enabled,
            failed: false,
            stage: None,
            mode,
            calib,
        }
    }

    /// Resolves the effective mode, preserving explicit `MANTLE_COLD_EXPERTS`
    /// opt-in set via `enabled` after construction while ignoring its default
    /// `false` when `mode` is `Auto` or `ForceOn`.
    pub(super) fn effective_mode(&self) -> ColdStageMode {
        match self.mode {
            ColdStageMode::ForceOn => ColdStageMode::ForceOn,
            ColdStageMode::ForceOff => ColdStageMode::ForceOff,
            ColdStageMode::Auto if self.enabled => ColdStageMode::ForceOn,
            ColdStageMode::Auto => ColdStageMode::Auto,
        }
    }

    pub(super) fn next_action(&mut self) -> ColdStageAction {
        if self.failed {
            self.stage = None;
            self.calib = ColdStageCalib::Locked(false);
            return ColdStageAction::Cpu;
        }
        match self.effective_mode() {
            ColdStageMode::ForceOn => ColdStageAction::Gpu,
            ColdStageMode::ForceOff => ColdStageAction::Cpu,
            ColdStageMode::Auto => match self.calib {
                ColdStageCalib::WarmupCpu(_) => ColdStageAction::Cpu,
                ColdStageCalib::ProbeCpu { .. } => ColdStageAction::CpuProbe,
                ColdStageCalib::WarmupGpu { .. } => ColdStageAction::Gpu,
                ColdStageCalib::ProbeGpu { .. } => ColdStageAction::GpuProbe,
                ColdStageCalib::Locked(true) => ColdStageAction::Gpu,
                ColdStageCalib::Locked(false) => ColdStageAction::Cpu,
            },
        }
    }

    /// Advances the calibration state after one CPU cold-expert execution.
    pub(super) fn record_cpu(&mut self, elapsed_ns: u64) {
        if self.effective_mode() != ColdStageMode::Auto {
            return;
        }
        self.calib = match self.calib {
            ColdStageCalib::WarmupCpu(rem) => {
                if rem <= 1 {
                    ColdStageCalib::ProbeCpu {
                        rem: Self::PROBE_CALLS,
                        total_ns: 0,
                    }
                } else {
                    ColdStageCalib::WarmupCpu(rem - 1)
                }
            }
            ColdStageCalib::ProbeCpu { rem, total_ns } => {
                let next_total = total_ns.saturating_add(elapsed_ns);
                if rem <= 1 {
                    ColdStageCalib::WarmupGpu {
                        rem: Self::WARMUP_CALLS,
                        cpu_total_ns: next_total,
                    }
                } else {
                    ColdStageCalib::ProbeCpu {
                        rem: rem - 1,
                        total_ns: next_total,
                    }
                }
            }
            other => other,
        };
    }

    /// Advances the calibration state after one GPU cold-stage execution.
    pub(super) fn record_gpu(&mut self, elapsed_ns: u64) {
        if self.effective_mode() != ColdStageMode::Auto {
            return;
        }
        let next = match self.calib {
            ColdStageCalib::WarmupGpu { rem, cpu_total_ns } => {
                if rem <= 1 {
                    ColdStageCalib::ProbeGpu {
                        rem: Self::PROBE_CALLS,
                        cpu_total_ns,
                        gpu_total_ns: 0,
                    }
                } else {
                    ColdStageCalib::WarmupGpu {
                        rem: rem - 1,
                        cpu_total_ns,
                    }
                }
            }
            ColdStageCalib::ProbeGpu {
                rem,
                cpu_total_ns,
                gpu_total_ns,
            } => {
                let next_total = gpu_total_ns.saturating_add(elapsed_ns);
                if rem <= 1 {
                    // Require GPU to beat CPU by at least 5% so borderline
                    // ties stay on CPU without holding staging VRAM.
                    let use_gpu = u128::from(next_total) * 100 < u128::from(cpu_total_ns) * 95;
                    if !use_gpu {
                        self.stage = None;
                    }
                    ColdStageCalib::Locked(use_gpu)
                } else {
                    ColdStageCalib::ProbeGpu {
                        rem: rem - 1,
                        cpu_total_ns,
                        gpu_total_ns: next_total,
                    }
                }
            }
            other => other,
        };
        self.calib = next;
    }

    pub(super) fn record_gpu_failed(&mut self) {
        self.failed = true;
        self.stage = None;
        self.calib = ColdStageCalib::Locked(false);
    }
}

/// Reusable per-token device buffers. Sized once from the model's maximum
/// layer width; every layer must fit inside them.
pub(super) struct Scratch {
    pub(super) x: DeviceBuffer,
    pub(super) norm: DeviceBuffer,
    pub(super) norm2: DeviceBuffer,
    pub(super) q: DeviceBuffer,
    pub(super) q_fused: Option<DeviceBuffer>,
    pub(super) k: DeviceBuffer,
    pub(super) v: DeviceBuffer,
    /// Post-head-norm Q, K, and optional V. Kept separate from the projection
    /// buffers so the batched norm can run without aliasing its input.
    pub(super) q_normed: DeviceBuffer,
    pub(super) k_normed: DeviceBuffer,
    pub(super) v_normed: Option<DeviceBuffer>,
    pub(super) attn_out: DeviceBuffer,
    /// Per-chunk partials of the split decode attention, reused by every layer.
    pub(super) attn_splits: AttentionSplits,
    pub(super) gate: DeviceBuffer,
    pub(super) proj: DeviceBuffer,
    pub(super) ffn_up: DeviceBuffer,
    pub(super) ffn_gate: DeviceBuffer,
    pub(super) ffn_act: DeviceBuffer,
    pub(super) sc_proj: DeviceBuffer,
    pub(super) sc_conv: DeviceBuffer,
    pub(super) delta: Option<DeltaScratch>,
    pub(super) mamba: Option<MambaScratch>,
    pub(super) streams: Option<StreamScratch>,
    pub(super) qsa: Option<QsaScratch>,
    /// Gemma 4 per-layer inputs, `[layer_count * ple_hidden]` each.
    /// `ple_input` holds the per-layer inputs across the layer loop,
    /// `ple_proj` the projection output, `ple_tok` the token row, and
    /// `ple_slice` stages one layer's segment for the activation kernel.
    pub(super) ple_input: Option<DeviceBuffer>,
    pub(super) ple_proj: Option<DeviceBuffer>,
    pub(super) ple_tok: Option<DeviceBuffer>,
    pub(super) ple_slice: Option<DeviceBuffer>,
    pub(super) logits: DeviceBuffer,
    /// Quantized activation for the fast cached-int8 path: one int8 block of
    /// 32 per weight block, plus one f32 scale per block.
    pub(super) x_quant: DeviceBuffer,
    pub(super) x_scale: DeviceBuffer,
    /// The activation-kernel output for the down projection. Apart from
    /// `x_quant` so a replayed FFN graph, whose first and second runs both see
    /// the norm's blocks, never finds them overwritten.
    pub(super) act_quant: DeviceBuffer,
    pub(super) act_scale: DeviceBuffer,
    /// BF16 activation staging sized to the widest matrix input across the
    /// model (`hidden`, `max_q_dim`, `max_ffn`, `ple_hidden`).
    pub(super) bf16_act: DeviceBuffer,
    pub(super) argmax_idx: DeviceBuffer,
    pub(super) host_logits: Vec<f32>,
    pub(super) cold_stage: ColdExpertStageSlot,
    pub(super) host_dense_decode: HostDenseDecodePrefetchState,
}

impl Scratch {
    pub(super) fn new(cuda: &Cuda, dims: &Dims) -> Result<Self, DeviceError> {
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
        let mamba = if dims.max_mamba_proj > 0 {
            Some(MambaScratch::new(cuda, dims)?)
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
            mamba,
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
            cold_stage: ColdExpertStageSlot::from_env(),
            host_dense_decode: HostDenseDecodePrefetchState::Uninitialized,
        })
    }

    /// Quantized-activation block count the fast decode path is sized for.
    pub(super) fn quant_blocks(dims: &Dims) -> usize {
        dims.max_activation().div_ceil(32)
    }

    /// Bytes the scratch buffers hold; the residency report is checked against
    /// it at load.
    pub(super) fn byte_len(&self) -> usize {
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
        total += self.mamba.as_ref().map_or(0, MambaScratch::byte_len);
        total += self.streams.as_ref().map_or(0, StreamScratch::byte_len);
        total += self.qsa.as_ref().map_or(0, QsaScratch::byte_len);
        total + self.attn_splits.byte_len()
    }
}

pub(super) fn scratch_bytes(dims: &Dims) -> Result<usize, DeviceError> {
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
    if dims.max_mamba_proj > 0 {
        f32_elems += 2 * dims.hidden
            + dims.max_mamba_proj
            + dims.max_mamba_conv_channels
            + 2 * dims.max_mamba_inner;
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
    let i32_elems = 4;
    let i8_elems = 2 * Scratch::quant_blocks(dims) * 32;
    let qsa_bytes = QsaScratch::planned_bytes(dims)?;
    Ok(f32_elems * 4 + bf16_elems * 2 + i32_elems * 4 + i8_elems + qsa_bytes)
}

// ---------------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------------
