//! Batched prompt prefill on the device.
//!
//! Supports dense attention layers with a SiLU or GELU feed-forward (bf16, f32,
//! q8, q4, k4 weights), the LFM2/LFM3 short-conv block and Gemma 4: per-layer
//! inputs, BF16 activation rounding at the per-token path's points, a value
//! stream taken from the key, the weightless V head norm, per-layer widths and
//! shared-KV layers.
//!
//! # Shared-KV layers
//!
//! A shared-KV layer writes no cache and reads an owning layer's, and only the
//! last prompt row's output is observable past the last owning layer. The
//! owning layers therefore run batched over every row, and the shared layers
//! run once, token by token, on the last row, against the caches the batch has
//! just filled.
//!
//! # Chunks
//!
//! A prompt whose scratch allocates runs as one `[n, hidden]` batch. A
//! projection's kernel choice depends on `n` (`n >= 16` selects the tensor-core
//! quant GEMM, and cuBLAS picks its algorithm from the shape), so one batch is
//! the only chunk-independent result.
//!
//! A prompt whose scratch does not allocate is split into chunks of the largest
//! row count that does, found by halving because the scratch is linear in rows.
//! Each chunk is one batch starting at the position the previous one ended at,
//! so the KV cache, the short-conv state and RoPE all carry across; the logits
//! are the last chunk's. [`PrefillStats`] reports both the chunk count and the
//! row count. A prompt that continues an earlier one (`position > 0`) is
//! likewise a batch starting at that position, which is what the reference does
//! for a second `PrefillTokens`.
//!
//! Splitting changes bits, but only within the reassociation the projections
//! already make on shape: the chunked result matches the single-shot one to the
//! tolerance the tiled and per-row attention paths are held to.
//!
//! # Gate and fallback
//!
//! The reference refuses the batch before it writes any KV and runs the prompt
//! token by token instead. This port refuses on the same conditions that can
//! occur here and records the reason in [`PrefillStats`]; nothing degrades
//! silently:
//!
//! - fewer than two tokens;
//! - shared-KV layers that are not a suffix reading owning layers;
//! - a layer whose KV row is not a multiple of the 32-element quant block;
//! - a layer the batched RoPE path cannot take (`NoRoPE`, or a table longer
//!   than half the head dimension);
//! - the batch scratch does not fit in device memory.
//!
//! A prompt that would pass the context length is an error up front instead of
//! the reference's fall-back-then-fail, and so is an out-of-range token id;
//! neither mutates state.
//!
//! # Order
//!
//! Everything is queued on the one stream. Attention follows the reference's
//! three-way choice: the tiled prefill kernel (on an f16 cache followed by
//! `store_kv_f16_rows`, which must follow it; on a q8 cache preceded by
//! `store_kv_q8_rows`, or through `attention_prefill_q8_ring` when the chunk
//! wraps a sliding-window ring), the
//! per-row batch kernel after storing all chunk rows when the chunk does not
//! wrap the ring (using the mixed-cache kernel for Q8), and a per-row
//! store-and-attend loop when it wraps the ring. The only host
//! synchronisation is the logits download.

use crate::{
    Blas, Cuda, CudaError, DeviceBuffer, Fp4ChunkStaging, GemmShape, Int8Decode, PrefillBias,
    Q8ChunkStaging, QkPrep, QkSide, QsaCompressBatchArgs, QuantActivation, QuantTarget,
    ResidualRmsNorm, SigmaBlockAttnArgs, SigmaBlockAttnExtArgs, SigmaPrefixKv, TableFormat,
    add_bias_rows, add_vectors, add_vectors_n, apply_mrope_rows, apply_rope_rows,
    aq_matvec_batch_raw, attention_batch_fp4_biased, attention_inner_f16_cache,
    attention_inner_f16_cache_batch, attention_inner_mixed_cache,
    attention_inner_mixed_cache_batch, attention_prefill_f16, attention_prefill_f16_supported,
    attention_prefill_fp4, attention_prefill_fp4_ring, attention_prefill_q8,
    attention_prefill_q8_ring, attn_gate_scale, convert_f32_to_bf16_n, copy_strided_rows,
    deltanet_conv_silu_batch, deltanet_conv_silu_batch_snaps, deltanet_conv_silu_decode_batch_ptrs,
    deltanet_decode_batch_ptrs, deltanet_prefill_batch, deltanet_prefill_batch_snaps,
    deltanet_prefill_chunked, deltanet_step_gated_quant_batch_ptrs, hadamard_heads, logit_softcap,
    mamba_conv_silu_dt_decode_batch_ptrs, mamba_conv_silu_dt_prefill,
    mamba_ssm_scan_decode_batch_ptrs, mamba_ssm_scan_prefill, qsa_compress_blocks_batch,
    qsa_prep_queries_batch, qsa_snapshot_tail_batch, qsa_update_tail_batch,
    quant_batch_mma_supported, quant_decode_quantize_x_batch, quant_matvec_aq4_batch_mma_hilo,
    quant_matvec_aq4_gate_up_act_batch_mma, quant_matvec_cached_batch,
    quant_matvec_cached_batch_mma_hilo, quant_matvec_k4_batch, quant_matvec_k4_batch_mma_hilo,
    quant_matvec_k4_gate_up_act_batch_mma, quant_matvec_k6_batch, quant_matvec_k6_batch_mma_hilo,
    quant_matvec_q4_batch, quant_matvec_q4_batch_mma_hilo, quant_matvec_q4_gate_up_act_batch_mma,
    quant_matvec_table_batch, quant_matvec_table_batch_mma_hilo,
    quant_matvec_table_gate_up_act_batch_mma, quant_reuse_next, repeat_streams_rows, rmsnorm,
    rmsnorm_gated_heads, rmsnorm_gated_heads_quant_opt, rmsnorm_rows, round_bf16_n, scale_add,
    scale_f32_in_place, scale_f32_in_place_n, scale_rows_llama4, scale_rows_llama4_dev,
    shortconv_depthwise_batch, shortconv_depthwise_decode_batch_ptrs, shortconv_state_rotate,
    sigma_block_attention, sigma_block_attention_ext, silu_mul_n, small_bf16_matmul2_f32,
    small_f32_matmul2_f32, split_fused_q_gate, store_kv_f16_row, store_kv_f16_rows,
    store_kv_fp4_rows, store_kv_pairs_fp4, store_kv_pairs_q8_row_broadcast, store_kv_q8_rows,
    stream_write_back_rows, upload_device_ptrs,
};

use super::cost;
use super::engram_cache::prefetch_ngram_layers_madvise;
use super::looped::copy_d2d;
use super::streams::{
    DeviceResidual, StreamScratch, mix_read_batch_maybe_wb, run_ngram_embed_batch,
    run_ngram_embed_batch_decode,
};
use super::{
    DeviceAttention, DeviceDeltaNet, DeviceError, DeviceFfn, DeviceHeadInput, DeviceKv,
    DeviceKvStorage, DeviceKvType, DeviceLayer, DeviceMamba, DeviceModel, DevicePerLayerInputs,
    DeviceQsaIndexer, DeviceSequenceState, DeviceShortConv, HostDenseFfn, MambaRuntimeConfig,
    MmaTerms, MoeBatchScratch, QsaScratch, Resident, ResidentLayout, Scratch, ShortConvRollback,
    SidecarCapture, SidecarCaptureSlot, SpecacheShared, StagedWeightSlot, StagedWeightSpec,
    VerifyRollbackMode, VerifyRollbackPolicy, apply_activation_mul, branch_scale,
    flush_pending_d2h_all, host_embedding_row, llama4_scale_at, lm_head_quantised_width,
    matvec_selected_ready, run_specache_prefill_attention, run_specache_prefill_dense_tiles, shape,
    unsupported,
};
use crate::host_transfer::{AsyncEvent, CopyStream, PinnedByteBuffer};
use crate::nvtx::{self, nvtx_range};
use crate::profile::{Compute, Cost, Op, Stage, StageGuard, span};

/// What the last [`DeviceModel::prefill`] call did.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PrefillStats {
    /// True when the prompt ran as one batched pass.
    pub batched: bool,
    /// Prompt positions processed.
    pub prompt_tokens: usize,
    /// Batches the prompt ran as: 1 when batched, 0 when it fell back.
    pub chunks: usize,
    /// Rows each chunk was allocated for; 0 when it fell back.
    pub chunk_rows: usize,
    /// Why the batched path was refused; `None` when it ran.
    pub fallback_reason: Option<String>,
}

/// Largest hidden width handled by `df_residual_rmsnorm_kernel` (256 threads * K=64).
const FUSED_NORM_MAX_WIDTH: usize = 16384;

/// Whether the first batched projection consuming `normed` can skip its own
/// quantise launch by consuming the int8 blocks written by `ResidualRmsNorm`.
fn prefill_quant_ready(
    gemm: &Gemm,
    weight: &Resident,
    scratch: &GemmScratch,
    n: usize,
    hidden: usize,
) -> bool {
    gemm.single_term_mma()
        && n >= QUANT_MMA_MIN_ROWS
        && hidden.is_multiple_of(32)
        && weight.cols == hidden
        && scratch.xq.len() >= n * hidden
        && scratch.xsc.len() >= n * (hidden / 32)
        && matches!(
            weight.layout,
            ResidentLayout::CachedInt8 { .. }
                | ResidentLayout::RawK4 { .. }
                | ResidentLayout::RawK6 { .. }
                | ResidentLayout::RawQ4 { .. }
                | ResidentLayout::RawAq4 { .. }
                | ResidentLayout::RawTable {
                    format: TableFormat::Nq4 { .. } | TableFormat::Tq { .. },
                    ..
                }
        )
}

fn first_attn_weight(layer: &DeviceLayer) -> Option<&Resident> {
    if let Some(conv) = &layer.short_conv {
        Some(&conv.in_proj)
    } else if let Some(dn) = &layer.delta_net {
        Some(&dn.qkv_proj)
    } else if let Some(m) = &layer.mamba {
        Some(&m.in_proj)
    } else {
        layer.attention.as_ref().map(|a| &a.wq)
    }
}

fn first_ffn_weight(layer: &DeviceLayer) -> Option<&Resident> {
    layer.ffn.dense().map(|f| &f.up)
}

/// Smallest batch the tensor-core quant GEMM takes (`quant_matmul_few_kernel`
/// and `BN=32` MMA handle any `n >= 2` far faster than the f32-activation path).
pub(super) const QUANT_MMA_MIN_ROWS: usize = 2;

/// Minimum batch row count at which `HostDenseFfn` streams weights over PCIe
/// to GPU Tensor Cores instead of evaluating on CPU threads.
pub(super) const HOST_DENSE_STREAM_MIN_N: usize = 4;

/// Parses `MANTLE_HOST_DENSE_STREAM`, enabled by default and disabled for
/// `0`/`false`/`off`/`no`.
pub(super) fn host_dense_stream_env_enabled(value: Option<&str>) -> bool {
    value.map(str::trim).is_none_or(|v| {
        !v.eq_ignore_ascii_case("0")
            && !v.eq_ignore_ascii_case("false")
            && !v.eq_ignore_ascii_case("off")
            && !v.eq_ignore_ascii_case("no")
    })
}

fn host_dense_stream_enabled() -> bool {
    host_dense_stream_env_enabled(std::env::var("MANTLE_HOST_DENSE_STREAM").ok().as_deref())
}

fn max_host_dense_matrix_bytes(layers: &[DeviceLayer]) -> usize {
    layers
        .iter()
        .filter_map(|layer| match &layer.ffn {
            DeviceFfn::HostDense(host) => Some(host),
            _ => None,
        })
        .flat_map(|host| [&host.up, &host.gate, &host.down])
        .filter_map(|w| StagedWeightSpec::from_weight(w).and_then(|s| s.device_bytes()))
        .max()
        .unwrap_or(0)
}

/// Reusable two-slot double-buffered PCIe staging for streaming `HostDenseFfn`
/// weights (`up`, `gate`, `down`) onto GPU Tensor Cores during prefill.
pub(super) struct HostDenseStreamScratch {
    copy_stream: CopyStream,
    slots: [StagedWeightSlot; 2],
    pinned_stages: [Option<PinnedByteBuffer>; 2],
    h2d_done: [AsyncEvent; 2],
    h2d_pending: [bool; 2],
    compute_done: [AsyncEvent; 2],
    compute_pending: [bool; 2],
    next_slot: usize,
}

impl HostDenseStreamScratch {
    /// Lazily allocates two device staging slots and pinned host buffers when
    /// free VRAM exceeds `2 * max_matrix_bytes + PREFILL_WORKSPACE_HEADROOM`.
    /// Returns `Ok(None)` when headroom is insufficient or allocation fails so
    /// the caller falls back cleanly to CPU evaluation.
    pub(super) fn try_new(
        cuda: &Cuda,
        specs: &[&StagedWeightSpec<'_>],
    ) -> Result<Option<Self>, CudaError> {
        let max_device_bytes = specs
            .iter()
            .filter_map(|s| s.device_bytes())
            .max()
            .unwrap_or(0);
        let max_pinned_bytes = specs
            .iter()
            .filter_map(|s| s.pinned_layout().map(|(_, _, _, total)| total))
            .max()
            .unwrap_or(0);
        if max_device_bytes == 0 || max_pinned_bytes == 0 {
            return Ok(None);
        }
        let needed = max_device_bytes
            .saturating_mul(2)
            .saturating_add(super::PREFILL_WORKSPACE_HEADROOM);
        let (free, _) = cuda.mem_info()?;
        if free < needed {
            return Ok(None);
        }
        let Ok(copy_stream) = CopyStream::new() else {
            return Ok(None);
        };
        let (Ok(h0), Ok(h1), Ok(c0), Ok(c1)) = (
            AsyncEvent::new(),
            AsyncEvent::new(),
            AsyncEvent::new(),
            AsyncEvent::new(),
        ) else {
            return Ok(None);
        };
        let mut slot0 = StagedWeightSlot::default();
        let mut slot1 = StagedWeightSlot::default();
        if slot0.preallocate_for_specs(cuda, specs).is_err()
            || slot1.preallocate_for_specs(cuda, specs).is_err()
        {
            return Ok(None);
        }
        let (Ok(p0), Ok(p1)) = (
            PinnedByteBuffer::alloc(max_pinned_bytes),
            PinnedByteBuffer::alloc(max_pinned_bytes),
        ) else {
            return Ok(None);
        };
        Ok(Some(Self {
            copy_stream,
            slots: [slot0, slot1],
            pinned_stages: [Some(p0), Some(p1)],
            h2d_done: [h0, h1],
            h2d_pending: [false, false],
            compute_done: [c0, c1],
            compute_pending: [false, false],
            next_slot: 0,
        }))
    }

    fn stage_async(
        &mut self,
        cuda: &Cuda,
        spec: &StagedWeightSpec<'_>,
    ) -> Result<(usize, Resident), CudaError> {
        let (_, _, _, total_pinned) = spec
            .pinned_layout()
            .ok_or_else(|| CudaError::invalid("stage_async", "staged weight layout overflows"))?;
        let slot = self.next_slot;
        self.next_slot ^= 1;

        // Wait for any previous H2D reading `pinned_stages[slot]` before the
        // host overwrites it.
        if self.h2d_pending[slot] {
            self.h2d_done[slot].synchronize()?;
            self.h2d_pending[slot] = false;
        }

        // If a heterogeneous layer needs a larger or different-dtype device
        // slot, drain any compute reading the old allocation before freeing it.
        if !self.slots[slot].fits(spec) {
            if self.compute_pending[slot] {
                self.compute_done[slot].synchronize()?;
                self.compute_pending[slot] = false;
            }
            self.slots[slot].ensure_capacity(cuda, spec)?;
        }

        if self.pinned_stages[slot]
            .as_ref()
            .is_none_or(|buf| buf.len < total_pinned)
        {
            self.pinned_stages[slot] = None;
            self.pinned_stages[slot] = Some(PinnedByteBuffer::alloc(total_pinned)?);
        }

        // Order the H2D overwrite after any in-flight GEMM still reading
        // `slots[slot]` on the compute stream.
        if self.compute_pending[slot] {
            self.compute_done[slot].wait_on(self.copy_stream.raw)?;
        }

        let pinned = self.pinned_stages[slot]
            .as_mut()
            .ok_or_else(|| CudaError::invalid("stage_async", "missing pinned stage"))?;
        let resident = self.slots[slot].upload_async(&self.copy_stream, pinned, spec)?;
        self.h2d_done[slot].record(self.copy_stream.raw)?;
        self.h2d_pending[slot] = true;
        Ok((slot, resident))
    }

    fn wait_h2d_on_compute(
        &self,
        slot: usize,
        compute_stream: crate::ffi::CudaStream,
    ) -> Result<(), CudaError> {
        if self.h2d_pending[slot] {
            self.h2d_done[slot].wait_on(compute_stream)?;
        }
        Ok(())
    }

    fn record_compute_done(
        &mut self,
        slot: usize,
        compute_stream: crate::ffi::CudaStream,
    ) -> Result<(), CudaError> {
        self.compute_done[slot].record(compute_stream)?;
        self.compute_pending[slot] = true;
        Ok(())
    }
}

impl Drop for HostDenseStreamScratch {
    fn drop(&mut self) {
        // Ensure no asynchronous H2D DMA still reads `pinned_stages` and no
        // GPU GEMM still reads `slots` before their backing memory is freed.
        for slot in 0..2 {
            if self.h2d_pending[slot] {
                let _ = self.h2d_done[slot].synchronize();
                self.h2d_pending[slot] = false;
            }
            if self.compute_pending[slot] {
                let _ = self.compute_done[slot].synchronize();
                self.compute_pending[slot] = false;
            }
        }
    }
}

/// Lifecycle state of double-buffered PCIe streaming for `HostDenseFfn` layers
/// within one [`Batch`].
pub(super) enum HostDenseStreamState {
    /// Lazily allocates on the first eligible `HostDenseFfn` call.
    Uninitialized,
    /// Active reusable double-buffered streamer.
    Active(Box<HostDenseStreamScratch>),
    /// Disabled (env opt-out, insufficient VRAM, or allocation failure).
    Disabled,
}

/// Extra free-VRAM cushion kept beyond `PREFILL_WORKSPACE_HEADROOM` when
/// `VerifyRollbackPolicy::Auto` chooses per-row snapshot buffers over compact
/// replay.
const AUTO_SNAPSHOT_MARGIN: usize = super::FIT_HEADROOM;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum HybridRollbackKind {
    Replay,
    Snapshot,
}

pub(super) enum DeltaNetBufs {
    Replay {
        qkv: DeviceBuffer,
        a: DeviceBuffer,
        b: DeviceBuffer,
    },
    Snapshot {
        conv_snaps: DeviceBuffer,
        state_snaps: DeviceBuffer,
    },
}

pub(super) struct DeltaNetRollback {
    pub(super) layer: usize,
    pub(super) cap: usize,
    pub(super) rows: usize,
    pub(super) armed: bool,
    pub(super) bufs: DeltaNetBufs,
}

pub(super) enum NgramBufs {
    Replay { normed: DeviceBuffer },
    Snapshot { conv_snaps: DeviceBuffer },
}

pub(super) struct NgramRollback {
    pub(super) layer: usize,
    pub(super) cap: usize,
    pub(super) rows: usize,
    pub(super) armed: bool,
    pub(super) bufs: NgramBufs,
}

pub(super) enum QsaBufs {
    Replay { qk: DeviceBuffer },
    Snapshot { tail_snaps: DeviceBuffer },
}

pub(super) struct QsaRollback {
    pub(super) layer: usize,
    pub(super) cap: usize,
    pub(super) rows: usize,
    pub(super) armed: bool,
    pub(super) bufs: QsaBufs,
}

/// Model-owned verify-block rollback buffers for DeltaNet, n-gram PLE, and QSA
/// layers. Kept off `DeviceKv` and `DeviceLayer` so sequence swaps never leak
/// single-session verify scratch into parked or batched sequences.
pub(super) struct HybridRollbackState {
    pub(super) kind: HybridRollbackKind,
    pub(super) armed: bool,
    pub(super) delta_net: Vec<DeltaNetRollback>,
    pub(super) ngram: Vec<NgramRollback>,
    pub(super) qsa: Vec<QsaRollback>,
}

/// Smallest speculative verify block worthwhile over graphed single-token decode.
pub(super) const VERIFY_MIN_BLOCK: usize = 4;

/// Cutoff below which fused `small_*_matmul2_f32` beats two cuBLAS GEMMs for
/// narrow DeltaNet `a_proj` + `b_proj` batches.
const SMALL_AB_MATMUL_MAX_ROWS: usize = 16;

impl DeviceSequenceState {
    /// Move the live single-sequence state out of `model` into a fresh
    /// sequence state, leaving `model` at position 0 with fresh buffers.
    ///
    /// This is the device counterpart of the CPU batcher's
    /// `SequenceState::take_from`: the session keeps prefix reuse and graph
    /// replay while a request runs alone, and hands its state to a batch the
    /// moment a second request joins. State a swap cannot carry (anything
    /// [`DeviceModel::supports_continuous_batch`] excludes, or a loaded MTP
    /// drafter) is refused before any allocation or swap, so `model` is
    /// untouched on error.
    pub fn take_from(model: &mut DeviceModel) -> Result<Self, DeviceError> {
        if !model.supports_continuous_batch() || model.mtp.is_some() || model.has_sidecar() {
            return Err(unsupported(
                "this model's state cannot move into continuous batching",
            ));
        }
        let mut seq = Self::new(model)?;
        model.clear_pending_verify();
        model.swap_sequence_state(&mut seq);
        seq.pos = model.pos;
        model.graphs.invalidate_state_graphs();
        model.reset()?;
        Ok(seq)
    }
}

pub(super) fn planned_prefill_rows(n: usize, cap: usize) -> usize {
    // Sigmoid gating and quantisation use grid.y (65,535 rows). Stay below
    // that limit and bound linear scratch even when the GPU has room for more.
    let rows = n.min(16_384);
    if cap == 0 { rows } else { rows.min(cap) }
}

impl DeviceModel {
    /// Runs `tokens` as one batched prefill and returns the logits of the last
    /// position.
    ///
    /// Advances the position by `tokens.len()`. Falls back to token-by-token
    /// forwards when the reference's gate refuses the batch; the reason is in
    /// [`DeviceModel::last_prefill`].
    ///
    /// # Errors
    /// An empty prompt, a token id outside the vocabulary, a prompt that would
    /// pass the cache length (all checked before any state changes), or a
    /// CUDA failure.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, DeviceError> {
        self.prefill_rows(tokens, None)
    }

    /// Prefill a pre-expanded multimodal prompt, applying 3D MRoPE positions
    /// when present and recording `rope_delta` for subsequent 1D decode steps.
    pub fn prefill_multimodal(
        &mut self,
        prompt: &mantle_engine::multimodal::ExpandedPrompt,
    ) -> Result<Vec<f32>, DeviceError> {
        if prompt.bidirectional_image_attn {
            return Err(unsupported(
                "bidirectional image attention is not supported on CUDA",
            ));
        }
        let n = prompt.tokens.len();
        if prompt.embeds.len() != n
            || prompt
                .embeds
                .iter()
                .flatten()
                .any(|row| row.len() != self.dims.hidden)
        {
            return Err(shape(
                "input embed",
                format!("expected {n} rows of width {}", self.dims.hidden),
            ));
        }
        if let Some(pos3d) = &prompt.positions_3d {
            if pos3d.len() != n {
                return Err(shape(
                    "prompt positions_3d",
                    format!("{} position(s) for {n} token(s)", pos3d.len()),
                ));
            }
            if self.mrope_axis_map.is_none() {
                return Err(unsupported(
                    "prompt carries 3D MRoPE positions, but the loaded model has no mrope_section",
                ));
            }
            if self.pos != 0 {
                return Err(unsupported(
                    "3D MRoPE multimodal prefill must start at position 0",
                ));
            }
        }
        let tokens = prompt
            .tokens
            .iter()
            .copied()
            .map(|id| {
                u32::try_from(id)
                    .map_err(|_| shape("prefill", format!("token id {id} is negative")))
            })
            .collect::<Result<Vec<u32>, DeviceError>>()?;
        let logits = self.prefill_rows_mrope(
            &tokens,
            Some(&prompt.embeds),
            prompt.positions_3d.as_deref(),
            false,
            true,
        )?;
        if prompt.positions_3d.is_some() || prompt.rope_delta != 0 {
            self.rope_delta = prompt.rope_delta;
            self.multimodal_prefill_end = self.pos;
        }
        Ok(logits)
    }

    pub(super) fn prefill_rows(
        &mut self,
        tokens: &[u32],
        embeds: Option<&[Option<Vec<f32>>]>,
    ) -> Result<Vec<f32>, DeviceError> {
        self.prefill_rows_mrope(tokens, embeds, None, false, true)
    }

    /// Prefill `tokens` without computing or returning final-token logits,
    /// while still capturing and committing active sidecar and MTP taps.
    pub(super) fn prefill_no_logits_impl(&mut self, tokens: &[u32]) -> Result<(), DeviceError> {
        self.prefill_rows_mrope(tokens, None, None, false, false)
            .map(|_| ())
    }

    pub(super) fn prefill_state_only(&mut self, tokens: &[u32]) -> Result<(), DeviceError> {
        self.prefill_rows_mrope(tokens, None, None, true, false)
            .map(|_| ())
    }

    fn prefill_rows_mrope(
        &mut self,
        tokens: &[u32],
        embeds: Option<&[Option<Vec<f32>>]>,
        positions_3d: Option<&[[usize; 3]]>,
        suppress_sidecar: bool,
        compute_logits: bool,
    ) -> Result<Vec<f32>, DeviceError> {
        let n = tokens.len();
        if n == 0 {
            return Err(shape("prefill", "no tokens to prefill"));
        }
        if let Some(rows) = embeds {
            if rows.len() != n
                || rows
                    .iter()
                    .flatten()
                    .any(|row| row.len() != self.dims.hidden)
            {
                return Err(shape(
                    "input embed",
                    format!("expected {n} rows of width {}", self.dims.hidden),
                ));
            }
            if (self.looped.is_some() || self.latent_loop.is_some() || self.mistral5.is_some())
                && rows.iter().any(Option::is_some)
            {
                return Err(unsupported(
                    "looped decoder does not support input embeddings",
                ));
            }
        }
        if self.pos + n > self.dims.max_context {
            return Err(DeviceError::ContextExceeded {
                pos: self.pos + n - 1,
                max: self.dims.max_context,
            });
        }
        let vocab = self.embedding.rows();
        if let Some(&token) = tokens.iter().find(|&&token| token as usize >= vocab) {
            return Err(DeviceError::TokenOutOfRange { token, vocab });
        }
        let _stage = StageGuard::new(&self.cuda, Stage::Prefill, n);
        self.clear_pending_verify();
        if let Some(sc) = self.specache.as_deref_mut() {
            flush_pending_d2h_all(&mut self.kv, sc)?;
        }
        if self.latent_loop.is_some() {
            if positions_3d.is_some() {
                return Err(unsupported("latent-loop decoder does not support 3D MRoPE"));
            }
            if mantle_engine::taps::is_active() {
                return Err(unsupported(
                    "latent-loop activation capture requires --backend cpu",
                ));
            }
            return self.prefill_latent_loop(tokens);
        }
        if self.mistral5.is_some() {
            if positions_3d.is_some() {
                return Err(unsupported("mistral5 decoder does not support 3D MRoPE"));
            }
            if mantle_engine::taps::is_active() {
                return Err(unsupported(
                    "mistral5 activation capture requires --backend cpu",
                ));
            }
            return self.prefill_mistral5(tokens);
        }
        if self.looped.is_some() {
            if positions_3d.is_some() {
                return Err(unsupported("looped decoder does not support 3D MRoPE"));
            }
            if mantle_engine::taps::is_active() {
                return Err(unsupported(
                    "looped activation capture requires --backend cpu",
                ));
            }
            return self.prefill_looped(tokens, suppress_sidecar, compute_logits);
        }
        if positions_3d.is_some() {
            if let Some(reason) = self.prefill_gate(n.max(2)) {
                return Err(unsupported(format!(
                    "3D MRoPE prefill requires batched prefill support: {reason}"
                )));
            }
        } else if let Some(reason) = self.prefill_gate(n) {
            return self.prefill_serial(tokens, embeds, reason, suppress_sidecar, compute_logits);
        }
        // Start within the launch and scratch limits, then fall back to the
        // largest chunk that does. The scratch is linear in rows, so halving
        // finds it in a few steps; at the tensor-core GEMM's 16-row minimum a
        // batch has nothing left to win over the token-by-token path.
        if n >= HOST_DENSE_STREAM_MIN_N && max_host_dense_matrix_bytes(&self.layers) > 0 {
            self.scratch.host_dense_decode.release_device_slot();
        }
        let mut rows = planned_prefill_rows(n, self.prefill_batch_rows_cap).max(1);
        let mut evicted_verify = false;
        let mut batch = loop {
            let attempt = self
                .prepare_sidecar_batch_slot(suppress_sidecar, rows)
                .and_then(|()| {
                    Batch::new(&self.cuda, self, rows, false).map_err(DeviceError::from)
                });
            match attempt {
                Ok(batch) => break batch,
                Err(_)
                    if !evicted_verify
                        && !self.inject_batch_alloc_failure
                        && self.evict_idle_verify_buffers() =>
                {
                    self.release_sidecar_batch_slot();
                    evicted_verify = true;
                }
                Err(_) if rows > QUANT_MMA_MIN_ROWS => {
                    self.release_sidecar_batch_slot();
                    rows = (rows / 2).max(QUANT_MMA_MIN_ROWS);
                }
                Err(error) => {
                    self.release_sidecar_batch_slot();
                    if positions_3d.is_some() {
                        return Err(error);
                    }
                    // Not even the smallest chunk worth running allocates. No KV
                    // has been written yet, and the failed allocation has already
                    // cleared the CUDA error it raised, so the per-token path
                    // reports its own failures; `error` is the smallest attempt's.
                    let reason = format!("batch scratch for {n} rows did not allocate: {error}");
                    return self.prefill_serial(
                        tokens,
                        embeds,
                        reason,
                        suppress_sidecar,
                        compute_logits,
                    );
                }
            }
        };
        let rows = batch.n;
        let mut chunks = 0;
        let chunk_count = n.div_ceil(rows);
        let run_result = (|| -> Result<Vec<f32>, DeviceError> {
            let mut logits = Vec::new();
            for (index, chunk) in tokens.chunks(rows).enumerate() {
                // The scratch is allocated for `rows`; `n` is what this pass runs.
                batch.n = chunk.len();
                let start = index * rows;
                // Issue SSD -> host RAM `madvise(MADV_WILLNEED)` ahead of layer 0:
                // chunk 0 prefetches itself plus the next chunk; subsequent chunks
                // prefetch only the next chunk (since their own pages were already
                // requested while the previous chunk ran on the GPU).
                let next_start = start + chunk.len();
                let next_end = (next_start + rows).min(n);
                if index == 0 {
                    prefetch_ngram_layers_madvise(&mut self.layers, tokens, start, next_end);
                } else if next_start < next_end {
                    prefetch_ngram_layers_madvise(&mut self.layers, tokens, next_start, next_end);
                }
                let overrides = embeds.map(|input| &input[start..start + chunk.len()]);
                let pos_thw_dev = if let Some(pos3d) = positions_3d {
                    let slice = &pos3d[start..start + chunk.len()];
                    let mut flat = Vec::with_capacity(slice.len() * 3);
                    for &[t, h, w] in slice {
                        for v in [t, h, w] {
                            flat.push(
                                i32::try_from(v)
                                    .map_err(|_| shape("positions_3d", "position overflows i32"))?,
                            );
                        }
                    }
                    let buf = self.cuda.alloc_i32(flat.len())?;
                    buf.upload_i32(&self.cuda, &flat)?;
                    Some(buf)
                } else {
                    None
                };
                logits = self.prefill_batched(
                    chunk,
                    overrides,
                    pos_thw_dev.as_ref(),
                    &mut batch,
                    index + 1 == chunk_count,
                    suppress_sidecar,
                    compute_logits,
                )?;
                chunks += 1;
            }
            Ok(logits)
        })();
        self.release_sidecar_batch_slot();
        let logits = run_result?;
        self.prefill_stats = PrefillStats {
            batched: true,
            prompt_tokens: n,
            chunks,
            chunk_rows: rows,
            fallback_reason: None,
        };
        Ok(logits)
    }

    /// `true` when this device model supports GPU continuous batching
    /// (`step_batch` across attention, shared-KV suffix, QSA, n-gram,
    /// short-conv, DeltaNet, looped, and latent-loop layers).
    pub fn supports_continuous_batch(&self) -> bool {
        if self.specache_enabled
            || self.nextn_mtp.is_some()
            || self.has_sidecar()
            || self.rope_delta != 0
        {
            return false;
        }
        if let Some(looped) = self.looped.as_deref() {
            return !looped.has_adaptive();
        }
        if self.latent_loop.is_some() || self.mistral5.is_some() {
            return true;
        }
        self.prefill_gate(2).is_none()
    }

    fn validate_sequence_state(
        &self,
        op: &str,
        seq: &DeviceSequenceState,
    ) -> Result<(), DeviceError> {
        if seq.kv.len() != self.kv.len() {
            return Err(shape(
                op,
                format!("expected {} KV slots, got {}", self.kv.len(), seq.kv.len()),
            ));
        }
        if seq.short_conv.len() != self.layers.len()
            || seq.delta_net.len() != self.layers.len()
            || seq.mamba.len() != self.layers.len()
            || seq.ngram.len() != self.layers.len()
        {
            return Err(shape(
                op,
                format!(
                    "expected {} recurrent slots, got {} short-conv, {} DeltaNet, {} Mamba and {} n-gram",
                    self.layers.len(),
                    seq.short_conv.len(),
                    seq.delta_net.len(),
                    seq.mamba.len(),
                    seq.ngram.len()
                ),
            ));
        }
        for (i, (model_kv, seq_kv)) in self.kv.iter().zip(seq.kv.iter()).enumerate() {
            match (model_kv, seq_kv) {
                (None, None) => {}
                (Some(model_kv), Some(seq_kv)) => {
                    for (name, want, got) in [
                        ("qsa_tail", &model_kv.qsa_tail, &seq_kv.qsa_tail),
                        ("qsa_blocks", &model_kv.qsa_blocks, &seq_kv.qsa_blocks),
                    ] {
                        match (want, got) {
                            (Some(want), Some(got)) if want.len() == got.len() => {}
                            (Some(want), Some(got)) => {
                                return Err(shape(
                                    op,
                                    format!(
                                        "layer {i}: sequence {name} holds {} elements, expected {}",
                                        got.len(),
                                        want.len()
                                    ),
                                ));
                            }
                            (Some(_), None) => {
                                return Err(shape(
                                    op,
                                    format!("layer {i}: missing sequence {name}"),
                                ));
                            }
                            (None, Some(_)) => {
                                return Err(shape(
                                    op,
                                    format!("layer {i}: unexpected sequence {name}"),
                                ));
                            }
                            (None, None) => {}
                        }
                    }
                }
                (Some(_), None) => {
                    return Err(shape(op, format!("layer {i}: missing sequence KV slot")));
                }
                (None, Some(_)) => {
                    return Err(shape(op, format!("layer {i}: unexpected sequence KV slot")));
                }
            }
        }
        for (i, layer) in self.layers.iter().enumerate() {
            if let Some(conv) = &layer.short_conv {
                let buf = seq.short_conv[i]
                    .as_ref()
                    .ok_or_else(|| shape(op, format!("layer {i}: missing short-conv state")))?;
                if buf.len() < conv.state.len() {
                    return Err(shape(
                        op,
                        format!(
                            "layer {i}: short-conv state holds {} elements, expected {}",
                            buf.len(),
                            conv.state.len()
                        ),
                    ));
                }
            }
            if let Some(dn) = &layer.delta_net {
                let state = seq.delta_net[i]
                    .as_ref()
                    .ok_or_else(|| shape(op, format!("layer {i}: missing DeltaNet state")))?;
                if state.conv_state.len() < dn.conv_state.len()
                    || state.recurrent_state.len() < dn.recurrent_state.len()
                {
                    return Err(shape(
                        op,
                        format!("layer {i}: DeltaNet sequence state buffer too small"),
                    ));
                }
            }
            if let Some(m) = &layer.mamba {
                let state = seq.mamba[i]
                    .as_ref()
                    .ok_or_else(|| shape(op, format!("layer {i}: missing Mamba state")))?;
                if state.conv_state.len() < m.conv_state.len()
                    || state.ssm_state.len() < m.ssm_state.len()
                {
                    return Err(shape(
                        op,
                        format!("layer {i}: Mamba sequence state buffer too small"),
                    ));
                }
            }
            if let Some(ngram) = &layer.ngram_embed {
                let state = seq.ngram[i]
                    .as_ref()
                    .ok_or_else(|| shape(op, format!("layer {i}: missing n-gram state")))?;
                if state.history.len() != ngram.inner.history.len()
                    || state.conv_state.len() != ngram.conv_state.len()
                {
                    return Err(shape(
                        op,
                        format!("layer {i}: n-gram sequence state has the wrong shape"),
                    ));
                }
            }
        }
        match (self.looped.as_deref(), seq.looped.as_ref()) {
            (Some(looped), Some(seq_looped)) => looped.validate_sequence_state(op, seq_looped)?,
            (None, None) => {}
            _ => return Err(shape(op, "looped sequence state mismatch")),
        }
        match (self.latent_loop.as_deref(), seq.latent_loop.as_ref()) {
            (Some(ll), Some(seq_ll)) => ll.validate_sequence_state(op, seq_ll)?,
            (None, None) => {}
            _ => return Err(shape(op, "latent-loop sequence state mismatch")),
        }
        match (self.mistral5.as_deref(), seq.mistral5.as_ref()) {
            (Some(m5), Some(seq_m5)) => m5.validate_sequence_state(op, seq_m5)?,
            (None, None) => {}
            _ => return Err(shape(op, "mistral5 sequence state mismatch")),
        }
        Ok(())
    }

    fn swap_sequence_state(&mut self, seq: &mut DeviceSequenceState) {
        std::mem::swap(&mut self.kv, &mut seq.kv);
        for (layer, (((sc_slot, dn_slot), mamba_slot), ngram_slot)) in self.layers.iter_mut().zip(
            seq.short_conv
                .iter_mut()
                .zip(seq.delta_net.iter_mut())
                .zip(seq.mamba.iter_mut())
                .zip(seq.ngram.iter_mut()),
        ) {
            if let (Some(conv), Some(seq_state)) = (&mut layer.short_conv, sc_slot) {
                std::mem::swap(&mut conv.state, seq_state);
            }
            if let (Some(dn), Some(seq_dn)) = (&mut layer.delta_net, dn_slot) {
                std::mem::swap(&mut dn.conv_state, &mut seq_dn.conv_state);
                std::mem::swap(&mut dn.recurrent_state, &mut seq_dn.recurrent_state);
            }
            if let (Some(m), Some(seq_m)) = (&mut layer.mamba, mamba_slot) {
                std::mem::swap(&mut m.conv_state, &mut seq_m.conv_state);
                std::mem::swap(&mut m.ssm_state, &mut seq_m.ssm_state);
            }
            if let (Some(ngram), Some(seq_ngram)) = (&mut layer.ngram_embed, ngram_slot) {
                std::mem::swap(&mut ngram.inner.history, &mut seq_ngram.history);
                std::mem::swap(&mut ngram.conv_state, &mut seq_ngram.conv_state);
            }
        }
        if let (Some(looped), Some(seq_looped)) = (self.looped.as_deref_mut(), seq.looped.as_mut())
        {
            looped.swap_sequence_state(seq_looped);
        }
        if let (Some(ll), Some(seq_ll)) =
            (self.latent_loop.as_deref_mut(), seq.latent_loop.as_mut())
        {
            ll.swap_sequence_state(seq_ll);
        }
        if let (Some(m5), Some(seq_m5)) = (self.mistral5.as_deref_mut(), seq.mistral5.as_mut()) {
            m5.swap_sequence_state(seq_m5);
        }
    }

    fn with_sequence_state<T>(
        &mut self,
        op: &str,
        seq: &mut DeviceSequenceState,
        f: impl FnOnce(&mut Self) -> Result<T, DeviceError>,
    ) -> Result<T, DeviceError> {
        self.validate_sequence_state(op, seq)?;
        seq.ensure_clean(&self.cuda)?;
        let saved_graphs = (
            self.graphs.enabled,
            self.graphs.token_enabled,
            self.graphs.segment_enabled,
        );
        // Graphs capture fixed KV and recurrent buffer addresses; disable them
        // while running against a swapped per-sequence state.
        self.graphs.enabled = false;
        self.graphs.token_enabled = false;
        self.graphs.segment_enabled = false;
        self.swap_sequence_state(seq);
        let saved_pos = self.pos;
        self.pos = seq.pos;
        let res = f(self);
        seq.pos = self.pos;
        self.pos = saved_pos;
        self.swap_sequence_state(seq);
        (
            self.graphs.enabled,
            self.graphs.token_enabled,
            self.graphs.segment_enabled,
        ) = saved_graphs;
        if res.is_err() {
            let _ = self.cuda.synchronize();
        }
        res
    }

    /// Prefill `tokens` into `seq`'s device KV and recurrent state, returning
    /// the final token's logits.
    pub fn prefill_sequence(
        &mut self,
        seq: &mut DeviceSequenceState,
        tokens: &[u32],
    ) -> Result<Vec<f32>, DeviceError> {
        self.with_sequence_state("prefill_sequence", seq, |model| model.prefill(tokens))
    }

    /// Advance `seqs` by one token each (`tokens[r]` at `seqs[r].pos`) in a
    /// single batched GPU forward pass, returning one logits vector per sequence.
    pub fn step_batch(
        &mut self,
        seqs: &mut [&mut DeviceSequenceState],
        tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>, DeviceError> {
        if tokens.is_empty() || seqs.len() != tokens.len() {
            return Err(shape(
                "step_batch",
                format!(
                    "sequence count ({}) must match non-empty token count ({})",
                    seqs.len(),
                    tokens.len()
                ),
            ));
        }
        let n = tokens.len();
        if n == 1 {
            return self
                .with_sequence_state("step_batch", seqs[0], |model| {
                    model.forward_token(tokens[0])
                })
                .map(|logits| vec![logits]);
        }

        if !self.supports_continuous_batch() {
            return Err(unsupported(
                "this model does not support GPU continuous batching",
            ));
        }
        let vocab = self.embedding.rows();
        if let Some(&token) = tokens.iter().find(|&&token| token as usize >= vocab) {
            return Err(DeviceError::TokenOutOfRange { token, vocab });
        }
        for seq in seqs.iter_mut() {
            self.validate_sequence_state("step_batch", seq)?;
            if seq.pos >= self.dims.max_context {
                return Err(DeviceError::ContextExceeded {
                    pos: seq.pos,
                    max: self.dims.max_context,
                });
            }
            seq.ensure_clean(&self.cuda)?;
        }

        self.clear_pending_verify();
        if self.looped.is_some() {
            return self.step_batch_looped(seqs, tokens);
        }
        if self.latent_loop.is_some() {
            return self.step_batch_latent_loop(seqs, tokens);
        }
        if self.mistral5.is_some() {
            return self.step_batch_mistral5(seqs, tokens);
        }

        let mut decode_cache = self.take_decode_batch(n)?;
        let _stage = StageGuard::new(&self.cuda, Stage::Decode, n);
        let run_res = (|| -> Result<Vec<Vec<f32>>, DeviceError> {
            let layer_end = self.layers.len();
            let mut target = CudaBatchTarget::Decode { seqs };
            self.prefill_owned_layers_target(
                BatchInput::Tokens {
                    tokens,
                    embeds: None,
                },
                &mut decode_cache.batch,
                layer_end,
                target.reborrow(),
                false,
                true,
                None,
                None,
                None,
            )?;
            self.decode_head_all(&mut decode_cache)
        })();
        self.batch_decode = Some(decode_cache);
        if run_res.is_err() {
            let _ = self.cuda.synchronize();
        }
        let logits_batch = run_res?;
        for seq in seqs.iter_mut() {
            seq.pos += 1;
        }
        Ok(logits_batch)
    }

    /// Continuous decode and block verification share the same growing scratch.
    fn take_decode_batch(&mut self, n: usize) -> Result<DecodeBatchCache, DeviceError> {
        if self.batch_decode.as_ref().is_none_or(|cache| cache.cap < n) {
            self.batch_decode = None;
            let cap = n.next_power_of_two().max(4);
            if n >= HOST_DENSE_STREAM_MIN_N && max_host_dense_matrix_bytes(&self.layers) > 0 {
                self.scratch.host_dense_decode.release_device_slot();
            }
            self.batch_decode = Some(DecodeBatchCache {
                cap,
                batch: Batch::new(&self.cuda, self, cap, true)?,
                logits: self.cuda.alloc_f32(cap * self.output.rows)?,
                argmax: self.cuda.alloc_i32(cap)?,
                host_logits: Vec::new(),
            });
        }
        let mut cache = self
            .batch_decode
            .take()
            .expect("decode batch cache allocated");
        cache.batch.n = n;
        Ok(cache)
    }

    /// Run `tokens` from the current position as one causal batch and return
    /// every position's logits, keeping what [`Self::commit_block`] needs to
    /// keep any prefix. `None` when this block cannot take the batched path,
    /// so the caller should step plainly: below [`QUANT_MMA_MIN_ROWS`] rows
    /// the projections leave the tensor cores and a block costs many plain
    /// steps; looped models and an enabled MTP
    /// head verify through their own drafters, and a block the batched prefill refuses
    /// or a shared-KV suffix has no all-rows head.
    pub fn forward_block(&mut self, tokens: &[u32]) -> Option<Result<Vec<Vec<f32>>, DeviceError>> {
        let n = tokens.len();
        if n < VERIFY_MIN_BLOCK
            || self.pos + n > self.dims.max_context
            || self.looped.is_some()
            || self.mtp.as_deref().is_some_and(|m| m.is_enabled())
            || self.nextn_mtp.as_deref().is_some_and(|m| m.is_enabled())
            || self.owned_layer_end() != self.layers.len()
            || self.prefill_gate(n).is_some()
        {
            return None;
        }
        Some(self.run_verify_block(tokens))
    }

    pub(super) fn run_verify_block_capturing_streams(
        &mut self,
        tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>, DeviceError> {
        let mut out = Vec::new();
        self.run_verify_block_inner(tokens, true, Some(&mut out), None)?;
        Ok(out)
    }

    pub(super) fn run_verify_block_capturing_streams_argmax(
        &mut self,
        tokens: &[u32],
    ) -> Result<Vec<i32>, DeviceError> {
        let mut out = Vec::new();
        self.run_verify_block_inner(tokens, true, None, Some(&mut out))?;
        Ok(out)
    }

    pub(super) fn run_verify_block(
        &mut self,
        tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>, DeviceError> {
        let mut out = Vec::new();
        self.run_verify_block_inner(tokens, false, Some(&mut out), None)?;
        Ok(out)
    }

    pub(super) fn run_verify_block_argmax(
        &mut self,
        tokens: &[u32],
    ) -> Result<Vec<i32>, DeviceError> {
        let mut out = Vec::new();
        self.run_verify_block_inner(tokens, false, None, Some(&mut out))?;
        Ok(out)
    }

    fn run_verify_block_inner(
        &mut self,
        tokens: &[u32],
        capture_nextn_streams: bool,
        logits_out: Option<&mut Vec<Vec<f32>>>,
        argmax_out: Option<&mut Vec<i32>>,
    ) -> Result<(), DeviceError> {
        if self.looped.is_some() {
            if capture_nextn_streams {
                return Err(unsupported(
                    "nextn stream capture is not supported on looped decoders",
                ));
            }
            return self.run_verify_block_looped(tokens, logits_out, argmax_out);
        }
        let n = tokens.len();
        let vocab = self.embedding.rows();
        if let Some(&token) = tokens.iter().find(|&&token| token as usize >= vocab) {
            return Err(DeviceError::TokenOutOfRange { token, vocab });
        }
        self.clear_pending_verify();
        if let Some(sc) = self.specache.as_deref_mut() {
            flush_pending_d2h_all(&mut self.kv, sc)?;
        }
        // Allocate/take the mandatory decode batch scratch before any optional
        // checkpoint or rollback buffers so tight VRAM falls back to host RAM
        // cleanly and errors never leave rollback flags armed.
        let mut cache = self.take_decode_batch(n)?;
        let start = self.pos;
        let run_res = (|| -> Result<(VerifyBlock, bool), DeviceError> {
            // Moving the position back undoes KV writes, because later stores
            // overwrite them. It cannot undo a recurrent update or a ring row
            // overwritten inside the window, so those are copied first.
            let device_rollback = self.needs_checkpoint() && self.device_rollback_covers(n);
            let mut device_state_checkpoint = false;
            let mut hybrid_mode = None;
            let mut rollback_mode = VerifyRollbackMode::KvOnly;
            let before = if device_rollback {
                self.arm_conv_rollback(n)?;
                self.save_ring_rows(self.pos, n)?;
                rollback_mode = VerifyRollbackMode::DeviceRollback;
                None
            } else if self.needs_checkpoint() {
                if self.can_use_verify_device_state() && self.save_verify_device_state().is_ok() {
                    device_state_checkpoint = true;
                    rollback_mode = VerifyRollbackMode::DeviceCheckpoint;
                    if self.can_use_hybrid_rollback(n)
                        && let Some(kind) = self.try_arm_hybrid_rollback(n)
                    {
                        hybrid_mode = Some(kind);
                        rollback_mode = match kind {
                            HybridRollbackKind::Replay => VerifyRollbackMode::HybridReplay,
                            HybridRollbackKind::Snapshot => VerifyRollbackMode::HybridSnapshot,
                        };
                    }
                    None
                } else {
                    // Allocation failed on tight VRAM (or unsupported state):
                    // drop any partial device checkpoint and fall back to host RAM.
                    self.verify_device_state = None;
                    self.hybrid_rollback = None;
                    rollback_mode = VerifyRollbackMode::HostSnapshot;
                    if capture_nextn_streams {
                        // Keep target-only snapshots so `commit_block` never rewinds `nextn_mtp`.
                        let saved = self.nextn_mtp.take();
                        let snap = self.snapshot();
                        self.nextn_mtp = saved;
                        Some(snap?)
                    } else {
                        Some(self.snapshot()?)
                    }
                }
            } else {
                None
            };
            let sidecar_slot = if let Some(cap) = self.sidecar_capture.as_mut() {
                cap.prepare_slot(&self.cuda, SidecarCaptureSlot::Verify, n, self.dims.hidden)?;
                Some(SidecarCaptureSlot::Verify)
            } else {
                None
            };
            let owned_end = self.owned_layer_end();
            self.prefill_owned_layers_target(
                BatchInput::Tokens {
                    tokens,
                    embeds: None,
                },
                &mut cache.batch,
                owned_end,
                CudaBatchTarget::Prefill { start_pos: start },
                false,
                true,
                None,
                None,
                sidecar_slot,
            )?;
            if capture_nextn_streams
                && let Some(nextn) = self.nextn_mtp.as_deref_mut()
                && let Some(bs) = cache.batch.streams.as_ref()
            {
                let copy_elems = n * nextn.stream_width();
                let dst = nextn.ensure_verify_h_buf(&self.cuda, n)?;
                super::looped::copy_d2d(&self.cuda, dst, 0, &bs.state, 0, copy_elems)?;
            }
            if let Some(out) = logits_out {
                *out = self.decode_head_all(&mut cache)?;
            } else if let Some(out) = argmax_out {
                *out = self.decode_head_all_argmax(
                    &mut cache.batch,
                    &mut cache.logits,
                    &mut cache.argmax,
                )?;
            }
            if sidecar_slot.is_some()
                && let Some(cap) = self.sidecar_capture.as_mut()
                && let Some(bufs) = cap.slot_buffers_mut(SidecarCaptureSlot::Verify)
            {
                bufs.record_final_hidden(&self.cuda, &cache.batch.normed, n, self.dims.hidden)?;
            }
            self.last_verify_rollback_mode = rollback_mode;
            Ok((
                VerifyBlock {
                    start,
                    tokens: tokens.to_vec(),
                    before,
                    device_rollback,
                    device_state_checkpoint,
                    hybrid_mode,
                    looped_verify: false,
                },
                sidecar_slot.is_some(),
            ))
        })();
        self.batch_decode = Some(cache);
        if run_res.is_err() {
            self.clear_pending_verify();
        }
        let (block, has_sidecar_taps) = run_res?;
        if has_sidecar_taps
            && let Err(err) = self.commit_sidecar_taps(start, n, SidecarCaptureSlot::Verify, true)
        {
            self.clear_pending_verify();
            return Err(err);
        }
        self.pos = start + n;
        self.verify_block = Some(block);
        Ok(())
    }

    fn run_verify_block_looped(
        &mut self,
        tokens: &[u32],
        logits_out: Option<&mut Vec<Vec<f32>>>,
        argmax_out: Option<&mut Vec<i32>>,
    ) -> Result<(), DeviceError> {
        let n = tokens.len();
        let vocab = self.embedding.rows();
        if let Some(&token) = tokens.iter().find(|&&token| token as usize >= vocab) {
            return Err(DeviceError::TokenOutOfRange { token, vocab });
        }
        self.clear_pending_verify();
        if n == 0 {
            if let Some(out) = logits_out {
                out.clear();
            }
            if let Some(out) = argmax_out {
                out.clear();
            }
            return Ok(());
        }
        let start = self.pos;
        let sidecar_slot = if let Some(cap) = self.sidecar_capture.as_mut() {
            cap.prepare_slot(&self.cuda, SidecarCaptureSlot::Verify, n, self.dims.hidden)?;
            Some(SidecarCaptureSlot::Verify)
        } else {
            None
        };
        let logits_mode = if logits_out.is_some() {
            super::looped::LoopedLogitsMode::AllRows
        } else if argmax_out.is_some() {
            super::looped::LoopedLogitsMode::AllRowsArgmax
        } else {
            super::looped::LoopedLogitsMode::None
        };
        let (rows, ids) =
            match self.verify_tokens_looped_with_sidecar(tokens, logits_mode, sidecar_slot) {
                Ok(res) => res,
                Err(err) => {
                    self.clear_pending_verify();
                    return Err(err);
                }
            };
        if let Some(out) = logits_out {
            *out = rows;
        }
        if let Some(out) = argmax_out {
            *out = ids;
        }
        if sidecar_slot.is_some()
            && let Err(err) = self.commit_sidecar_taps(start, n, SidecarCaptureSlot::Verify, true)
        {
            self.clear_pending_verify();
            return Err(err);
        }
        self.verify_block = Some(VerifyBlock {
            start,
            tokens: tokens.to_vec(),
            before: None,
            device_rollback: false,
            device_state_checkpoint: false,
            hybrid_mode: None,
            looped_verify: true,
        });
        Ok(())
    }

    fn replay_kept_state_only(&mut self, tokens: &[u32]) -> Result<(), DeviceError> {
        if tokens.is_empty() {
            return Ok(());
        }
        // Caller manages `nextn_mtp` state directly from captured verify streams.
        let saved = self.nextn_mtp.take();
        let res = if tokens.len() == 1 {
            self.forward_token_state_only(tokens[0])
        } else {
            self.prefill_state_only(tokens)
        };
        self.nextn_mtp = saved;
        res
    }

    fn save_sidecar_commit_rollback(
        &mut self,
        start: usize,
        kept_tokens: Vec<u32>,
        has_vds: bool,
        host_ckpt: Option<super::state::DeviceCheckpoint>,
    ) {
        if self.has_sidecar()
            && (self.has_non_kv_state() || self.has_wrapped_cache())
            && (has_vds || host_ckpt.is_some())
        {
            self.last_sidecar_commit = Some(SidecarCommitRollback {
                start,
                end: start + kept_tokens.len(),
                tokens: kept_tokens,
                has_vds,
                host_ckpt,
            });
        } else {
            self.last_sidecar_commit = None;
        }
    }

    /// Keep the first `keep` tokens of the last [`Self::forward_block`], so
    /// the next token runs at the block start plus `keep`.
    ///
    /// With recurrent or ring state the snapshot is restored and the kept
    /// tokens run again, since the state after a prefix was never stored.
    pub fn commit_block(&mut self, keep: usize) -> Result<(), DeviceError> {
        let mut block = self
            .verify_block
            .take()
            .ok_or_else(|| shape("commit_block", "no pending verify block"))?;
        let len = block.tokens.len();
        if keep > len || self.pos != block.start + len {
            return Err(shape(
                "commit_block",
                format!(
                    "keep {keep} of a {len}-token block at {}, model now at {}",
                    block.start, self.pos
                ),
            ));
        }
        if keep == len {
            self.disarm_verify_device_state();
            if block.hybrid_mode.is_some() {
                self.disarm_hybrid_rollback();
            }
            self.commit_sidecar_block(keep)?;
            self.save_sidecar_commit_rollback(
                block.start,
                block.tokens,
                block.device_state_checkpoint,
                block.before,
            );
            return Ok(());
        }
        self.preserve_sidecar_verify = true;
        let rollback_res = (|| -> Result<(), DeviceError> {
            if block.looped_verify {
                self.rollback_verify_looped(keep)?;
                return Ok(());
            }
            if block.device_rollback {
                self.roll_back_short_conv(keep, len)?;
                self.restore_ring_rows(block.start, keep, len)?;
            }
            if let Some(kind) = block.hybrid_mode {
                let check = self.check_hybrid_rollback_recorded(len, kind);
                if let Err(err) = check {
                    self.disarm_verify_device_state();
                    self.disarm_hybrid_rollback();
                    return Err(err);
                }
                let res = match kind {
                    HybridRollbackKind::Replay => (|| -> Result<(), DeviceError> {
                        self.restore_verify_device_state(Some(block.start + keep))?;
                        if keep > 0 {
                            self.replay_hybrid_state(&block.tokens[..keep], block.start, keep)?;
                        }
                        Ok(())
                    })(),
                    HybridRollbackKind::Snapshot => {
                        if keep == 0 {
                            self.restore_verify_device_state(Some(block.start))
                                .map(|_| ())
                        } else {
                            self.restore_hybrid_snapshot(&block.tokens[..keep], block.start, keep)
                        }
                    }
                };
                self.disarm_verify_device_state();
                self.disarm_hybrid_rollback();
                res?;
            } else if block.device_state_checkpoint {
                self.restore_verify_device_state(None)?;
                self.replay_kept_state_only(&block.tokens[..keep])?;
            } else {
                match &block.before {
                    None => self.rewind_kv_only_preserving_sidecar(block.start + keep),
                    Some(before) => {
                        self.restore_snapshot_preserving_sidecar(before)?;
                        self.replay_kept_state_only(&block.tokens[..keep])?;
                    }
                }
            }
            Ok(())
        })();
        self.preserve_sidecar_verify = false;
        if let Err(err) = rollback_res {
            self.clear_pending_verify();
            return Err(err);
        }
        self.commit_sidecar_block(keep)?;
        self.save_sidecar_commit_rollback(
            block.start,
            block.tokens[..keep].to_vec(),
            block.device_state_checkpoint,
            block.before.take(),
        );
        Ok(())
    }

    /// Whether every state moving the position back does not undo is
    /// short-conv or ring KV, so an `n`-row verify block can roll back on the
    /// device without a snapshot. A block longer than a ring would overwrite
    /// its own rows.
    fn device_rollback_covers(&self, n: usize) -> bool {
        self.looped.is_none()
            && self.mtp.is_none()
            && self.nextn_mtp.is_none()
            && (!self.has_sidecar()
                || self
                    .kv
                    .iter()
                    .flatten()
                    .all(|c| !c.ring || self.pos + n <= c.cache_len))
            && self
                .kv
                .iter()
                .flatten()
                .all(|c| c.qsa_tail.is_none() && (!c.ring || n <= c.cache_len))
            && self.layers.iter().all(|l| {
                l.delta_net.is_none()
                    && l.mamba.is_none()
                    && l.ngram_embed.is_none()
                    && l.attention.as_ref().is_none_or(|a| a.qsa_indexer.is_none())
            })
    }

    /// Whether `n`-row verify blocks can record hybrid rollback state for
    /// DeltaNet, n-gram PLE, and QSA layers so partial accepts skip attention
    /// and MoE replay.
    ///
    /// Capped at 16 rows so the verify pass stays on `deltanet_prefill_batch`
    /// rather than `deltanet_prefill_chunked`, ensuring bit-exact rollback.
    fn can_use_hybrid_rollback(&self, n: usize) -> bool {
        n <= 16
            && self.can_use_verify_device_state()
            && self
                .layers
                .iter()
                .all(|l| l.short_conv.is_none() && l.mamba.is_none())
            && self.layers.iter().any(|l| {
                l.delta_net.is_some()
                    || l.ngram_embed.is_some()
                    || l.attention
                        .as_ref()
                        .is_some_and(|a| a.owns_kv && a.qsa_indexer.is_some())
            })
    }

    fn hybrid_rollback_bytes(&self, cap: usize, kind: HybridRollbackKind) -> usize {
        let mut bytes = 0usize;
        let f32_bytes = std::mem::size_of::<f32>();
        for (index, layer) in self.layers.iter().enumerate() {
            if let Some(dn) = &layer.delta_net {
                let elems = match kind {
                    HybridRollbackKind::Replay => cap
                        .saturating_mul(dn.conv_dim)
                        .saturating_add(cap.saturating_mul(dn.num_value_heads))
                        .saturating_add(cap.saturating_mul(dn.num_value_heads)),
                    HybridRollbackKind::Snapshot => {
                        let conv_elems = dn.conv_dim.saturating_mul(dn.conv_klen.saturating_sub(1));
                        cap.saturating_mul(conv_elems.max(1))
                            .saturating_add(cap.saturating_mul(dn.recurrent_state.len()))
                    }
                };
                bytes = bytes.saturating_add(elems.saturating_mul(f32_bytes));
            }
            if let Some(ngram) = &layer.ngram_embed {
                let elems = match kind {
                    HybridRollbackKind::Replay => {
                        cap.saturating_mul(ngram.streams.saturating_mul(self.dims.hidden))
                    }
                    HybridRollbackKind::Snapshot => {
                        cap.saturating_mul(ngram.conv_state.len().max(1))
                    }
                };
                bytes = bytes.saturating_add(elems.saturating_mul(f32_bytes));
            }
            if let Some(attn) = &layer.attention
                && attn.owns_kv
                && let Some(qsa) = &attn.qsa_indexer
                && self
                    .kv
                    .get(index)
                    .and_then(Option::as_ref)
                    .is_some_and(|c| c.qsa_tail.is_some())
            {
                let elems = match kind {
                    HybridRollbackKind::Replay => {
                        cap.saturating_mul((qsa.heads + 1).saturating_mul(qsa.head_dim))
                    }
                    HybridRollbackKind::Snapshot => {
                        cap.saturating_mul(qsa.compress_ratio.saturating_mul(qsa.head_dim))
                    }
                };
                bytes = bytes.saturating_add(elems.saturating_mul(f32_bytes));
            }
        }
        bytes
    }

    fn try_arm_hybrid_rollback(&mut self, n: usize) -> Option<HybridRollbackKind> {
        let cap = n.next_power_of_two().max(4);
        match self.verify_rollback_policy {
            VerifyRollbackPolicy::Replay => self
                .arm_hybrid_rollback(n, cap, HybridRollbackKind::Replay, 0)
                .ok()
                .map(|()| HybridRollbackKind::Replay),
            VerifyRollbackPolicy::Snapshot => {
                if self
                    .arm_hybrid_rollback(n, cap, HybridRollbackKind::Snapshot, 0)
                    .is_ok()
                {
                    Some(HybridRollbackKind::Snapshot)
                } else {
                    self.arm_hybrid_rollback(n, cap, HybridRollbackKind::Replay, 0)
                        .ok()
                        .map(|()| HybridRollbackKind::Replay)
                }
            }
            VerifyRollbackPolicy::Auto => {
                if self
                    .arm_hybrid_rollback(n, cap, HybridRollbackKind::Snapshot, AUTO_SNAPSHOT_MARGIN)
                    .is_ok()
                {
                    Some(HybridRollbackKind::Snapshot)
                } else {
                    self.arm_hybrid_rollback(n, cap, HybridRollbackKind::Replay, 0)
                        .ok()
                        .map(|()| HybridRollbackKind::Replay)
                }
            }
        }
    }

    pub(super) fn arm_hybrid_rollback(
        &mut self,
        n: usize,
        cap: usize,
        kind: HybridRollbackKind,
        extra_margin: usize,
    ) -> Result<(), DeviceError> {
        let reusable = self.hybrid_rollback.as_ref().is_some_and(|hr| {
            hr.kind == kind
                && hr.delta_net.iter().all(|rb| rb.cap >= n)
                && hr.ngram.iter().all(|rb| rb.cap >= n)
                && hr.qsa.iter().all(|rb| rb.cap >= n)
        });
        if !reusable {
            // Free any mismatched or undersized rollback buffers before
            // checking available VRAM for the replacement allocation.
            self.hybrid_rollback = None;
            let needed = self.hybrid_rollback_bytes(cap, kind);
            let floor = needed
                .saturating_add(super::PREFILL_WORKSPACE_HEADROOM)
                .saturating_add(extra_margin);
            let (free, _) = self.cuda.mem_info()?;
            if free < floor {
                return Err(CudaError::invalid(
                    "hybrid_rollback",
                    format!("insufficient free VRAM for {kind:?} rollback ({free} B < {floor} B)"),
                )
                .into());
            }
            let alloc_res = (|| -> Result<HybridRollbackState, DeviceError> {
                let mut delta_net = Vec::new();
                let mut ngram_list = Vec::new();
                let mut qsa_list = Vec::new();
                for (index, layer) in self.layers.iter().enumerate() {
                    if let Some(dn) = &layer.delta_net {
                        let bufs = match kind {
                            HybridRollbackKind::Replay => DeltaNetBufs::Replay {
                                qkv: self.cuda.alloc_f32(cap * dn.conv_dim)?,
                                a: self.cuda.alloc_f32(cap * dn.num_value_heads)?,
                                b: self.cuda.alloc_f32(cap * dn.num_value_heads)?,
                            },
                            HybridRollbackKind::Snapshot => {
                                let conv_elems = dn.conv_dim * dn.conv_klen.saturating_sub(1);
                                DeltaNetBufs::Snapshot {
                                    conv_snaps: self.cuda.alloc_f32((cap * conv_elems).max(1))?,
                                    state_snaps: self
                                        .cuda
                                        .alloc_f32(cap * dn.recurrent_state.len())?,
                                }
                            }
                        };
                        delta_net.push(DeltaNetRollback {
                            layer: index,
                            cap,
                            rows: 0,
                            armed: false,
                            bufs,
                        });
                    }
                    if let Some(ngram) = &layer.ngram_embed {
                        let width = ngram.streams * self.dims.hidden;
                        let bufs = match kind {
                            HybridRollbackKind::Replay => NgramBufs::Replay {
                                normed: self.cuda.alloc_f32(cap * width)?,
                            },
                            HybridRollbackKind::Snapshot => NgramBufs::Snapshot {
                                conv_snaps: self
                                    .cuda
                                    .alloc_f32((cap * ngram.conv_state.len()).max(1))?,
                            },
                        };
                        ngram_list.push(NgramRollback {
                            layer: index,
                            cap,
                            rows: 0,
                            armed: false,
                            bufs,
                        });
                    }
                    if let Some(attn) = &layer.attention
                        && attn.owns_kv
                        && let Some(qsa) = &attn.qsa_indexer
                        && self
                            .kv
                            .get(index)
                            .and_then(Option::as_ref)
                            .is_some_and(|c| c.qsa_tail.is_some())
                    {
                        let bufs = match kind {
                            HybridRollbackKind::Replay => QsaBufs::Replay {
                                qk: self.cuda.alloc_f32(cap * (qsa.heads + 1) * qsa.head_dim)?,
                            },
                            HybridRollbackKind::Snapshot => QsaBufs::Snapshot {
                                tail_snaps: self
                                    .cuda
                                    .alloc_f32(cap * qsa.compress_ratio * qsa.head_dim)?,
                            },
                        };
                        qsa_list.push(QsaRollback {
                            layer: index,
                            cap,
                            rows: 0,
                            armed: false,
                            bufs,
                        });
                    }
                }
                super::ensure_prefill_headroom(&self.cuda)?;
                Ok(HybridRollbackState {
                    kind,
                    armed: false,
                    delta_net,
                    ngram: ngram_list,
                    qsa: qsa_list,
                })
            })();
            match alloc_res {
                Ok(state) => self.hybrid_rollback = Some(state),
                Err(err) => {
                    self.hybrid_rollback = None;
                    return Err(err);
                }
            }
        }
        let hr = self
            .hybrid_rollback
            .as_mut()
            .expect("hybrid_rollback allocated");
        hr.armed = true;
        for rb in &mut hr.delta_net {
            rb.rows = 0;
            rb.armed = true;
        }
        for rb in &mut hr.ngram {
            rb.rows = 0;
            rb.armed = true;
        }
        for rb in &mut hr.qsa {
            rb.rows = 0;
            rb.armed = true;
        }
        Ok(())
    }

    pub(super) fn disarm_hybrid_rollback(&mut self) {
        if let Some(hr) = &mut self.hybrid_rollback {
            hr.armed = false;
            for rb in &mut hr.delta_net {
                rb.rows = 0;
                rb.armed = false;
            }
            for rb in &mut hr.ngram {
                rb.rows = 0;
                rb.armed = false;
            }
            for rb in &mut hr.qsa {
                rb.rows = 0;
                rb.armed = false;
            }
        }
    }

    /// Frees cached decode and verify scratch (`batch_decode`,
    /// `verify_device_state`, `hybrid_rollback`, `ring_saved`, and looped
    /// verify/decode batches) when a batched prompt prefill needs their VRAM
    /// headroom.
    pub(super) fn evict_idle_verify_buffers(&mut self) -> bool {
        let freed_host_dense = self.scratch.host_dense_decode.release_device_slot();
        let freed_looped = self
            .looped
            .as_deref_mut()
            .is_some_and(super::looped::DeviceLooped::evict_idle_batches);
        let had_any = freed_host_dense
            || freed_looped
            || self.batch_decode.is_some()
            || self.verify_device_state.is_some()
            || self.hybrid_rollback.is_some()
            || !self.ring_saved.is_empty()
            || self
                .sidecar_capture
                .as_ref()
                .is_some_and(|c| c.verify_taps.is_some());
        self.batch_decode = None;
        self.verify_device_state = None;
        self.hybrid_rollback = None;
        self.ring_saved.clear();
        if let Some(cap) = self.sidecar_capture.as_mut() {
            if self.preserve_sidecar_verify {
                cap.verify_taps = None;
            } else {
                cap.evict_verify();
            }
        }
        had_any
    }

    /// Releases the prefill-scoped sidecar capture tap buffers once a prefill
    /// probe fails or a batched prefill completes so decode/verify keeps full
    /// VRAM headroom.
    pub(super) fn release_sidecar_batch_slot(&mut self) {
        if let Some(cap) = self.sidecar_capture.as_mut() {
            cap.batch_taps = None;
        }
    }

    /// Allocates the sidecar prefill tap slot for `rows` tokens inside the
    /// prefill chunk-probing loop so batch scratch and headroom checks account
    /// for its VRAM before the chunk loop starts.
    pub(super) fn prepare_sidecar_batch_slot(
        &mut self,
        suppress_sidecar: bool,
        rows: usize,
    ) -> Result<(), DeviceError> {
        self.release_sidecar_batch_slot();
        if suppress_sidecar || self.inject_batch_alloc_failure {
            return Ok(());
        }
        if let Some(cap) = self.sidecar_capture.as_mut() {
            cap.prepare_slot(
                &self.cuda,
                SidecarCaptureSlot::Batch,
                rows,
                self.dims.hidden,
            )?;
        }
        Ok(())
    }

    fn check_hybrid_rollback_recorded(
        &self,
        len: usize,
        kind: HybridRollbackKind,
    ) -> Result<(), DeviceError> {
        let hr = self
            .hybrid_rollback
            .as_ref()
            .ok_or_else(|| shape("commit_block", "missing hybrid rollback state"))?;
        if hr.kind != kind {
            return Err(shape("commit_block", "hybrid rollback mode mismatch"));
        }
        for rb in &hr.delta_net {
            if rb.rows != len {
                return Err(shape(
                    "commit_block",
                    format!(
                        "layer {}: DeltaNet rollback did not record {len} rows",
                        rb.layer
                    ),
                ));
            }
        }
        for rb in &hr.ngram {
            if rb.rows != len {
                return Err(shape(
                    "commit_block",
                    format!(
                        "layer {}: n-gram rollback did not record {len} rows",
                        rb.layer
                    ),
                ));
            }
        }
        for rb in &hr.qsa {
            if rb.rows != len {
                return Err(shape(
                    "commit_block",
                    format!("layer {}: QSA rollback did not record {len} rows", rb.layer),
                ));
            }
        }
        Ok(())
    }

    /// Restores the post-step `keep - 1` snapshot directly into live DeltaNet,
    /// n-gram PLE, and QSA-tail buffers via async D2D copies (zero replay
    /// compute kernels).
    fn restore_hybrid_snapshot(
        &mut self,
        kept_tokens: &[u32],
        start: usize,
        keep: usize,
    ) -> Result<(), DeviceError> {
        let slot = keep - 1;
        let Self {
            cuda,
            layers,
            kv,
            specache,
            verify_device_state,
            hybrid_rollback,
            pos,
            rope_delta,
            multimodal_prefill_end,
            ..
        } = self;
        let vds = verify_device_state
            .as_mut()
            .filter(|s| s.valid)
            .ok_or_else(|| shape("commit_block", "missing saved verify metadata"))?;
        vds.valid = false;
        let hr = hybrid_rollback
            .as_ref()
            .ok_or_else(|| shape("commit_block", "missing hybrid snapshot state"))?;
        for rb in &hr.ngram {
            let Some(ngram) = &mut layers[rb.layer].ngram_embed else {
                return Err(shape("commit_block", "missing n-gram layer for snapshot"));
            };
            let NgramBufs::Snapshot { conv_snaps } = &rb.bufs else {
                return Err(shape("commit_block", "expected n-gram snapshot buffer"));
            };
            let saved_hist = vds
                .ngram_embed
                .iter()
                .find(|(idx, _, _)| *idx == rb.layer)
                .map(|(_, h, _)| h.as_slice())
                .ok_or_else(|| shape("commit_block", "missing saved n-gram history"))?;
            ngram.inner.history.copy_from_slice(saved_hist);
            for &tok in kept_tokens {
                ngram.inner.advance_history(i64::from(tok));
            }
            let conv_len = ngram.conv_state.len();
            if conv_len > 0 {
                copy_d2d(
                    cuda,
                    &ngram.conv_state,
                    0,
                    conv_snaps,
                    slot * conv_len,
                    conv_len,
                )?;
            }
        }
        for rb in &hr.delta_net {
            let Some(dn) = &layers[rb.layer].delta_net else {
                return Err(shape("commit_block", "missing DeltaNet layer for snapshot"));
            };
            let DeltaNetBufs::Snapshot {
                conv_snaps,
                state_snaps,
            } = &rb.bufs
            else {
                return Err(shape("commit_block", "expected DeltaNet snapshot buffers"));
            };
            let conv_len = dn.conv_dim * dn.conv_klen.saturating_sub(1);
            if conv_len > 0 {
                copy_d2d(
                    cuda,
                    &dn.conv_state,
                    0,
                    conv_snaps,
                    slot * conv_len,
                    conv_len,
                )?;
            }
            let rec_len = dn.recurrent_state.len();
            copy_d2d(
                cuda,
                &dn.recurrent_state,
                0,
                state_snaps,
                slot * rec_len,
                rec_len,
            )?;
        }
        for rb in &hr.qsa {
            let Some(attn) = &layers[rb.layer].attention else {
                return Err(shape("commit_block", "missing QSA layer for snapshot"));
            };
            let Some(qsa) = &attn.qsa_indexer else {
                return Err(shape("commit_block", "missing QSA indexer for snapshot"));
            };
            let Some(cache) = kv.get(rb.layer).and_then(Option::as_ref) else {
                return Err(shape("commit_block", "missing QSA KV cache for snapshot"));
            };
            let Some(tail) = &cache.qsa_tail else {
                return Err(shape("commit_block", "missing QSA tail for snapshot"));
            };
            let QsaBufs::Snapshot { tail_snaps } = &rb.bufs else {
                return Err(shape("commit_block", "expected QSA snapshot buffer"));
            };
            let tail_len = qsa.compress_ratio * qsa.head_dim;
            copy_d2d(cuda, tail, 0, tail_snaps, slot * tail_len, tail_len)?;
        }
        if let Some(sc) = specache.as_deref_mut() {
            super::rewind_specache_layers(cuda, kv, sc, start + keep)?;
        }
        *pos = start + keep;
        *rope_delta = vds.rope_delta;
        *multimodal_prefill_end = vds.multimodal_prefill_end;
        Ok(())
    }

    /// Replays `keep` verified steps on DeltaNet, n-gram PLE conv/history, and
    /// QSA tails using the inputs captured during the verify pass, leaving
    /// attention, MoE, and host-routed experts untouched.
    fn replay_hybrid_state(
        &mut self,
        kept_tokens: &[u32],
        start: usize,
        keep: usize,
    ) -> Result<(), DeviceError> {
        let mut cache = self.take_decode_batch(keep)?;
        let cuda = &self.cuda;
        let hidden = self.dims.hidden;
        let replay_res = (|| -> Result<(), DeviceError> {
            let hr = self
                .hybrid_rollback
                .as_ref()
                .ok_or_else(|| shape("commit_block", "missing hybrid replay state"))?;
            for rb in &hr.ngram {
                let Some(ngram) = &mut self.layers[rb.layer].ngram_embed else {
                    return Err(shape("commit_block", "missing n-gram layer"));
                };
                let NgramBufs::Replay { normed } = &rb.bufs else {
                    return Err(shape("commit_block", "expected n-gram replay buffer"));
                };
                let ss = cache
                    .batch
                    .streams
                    .as_mut()
                    .ok_or_else(|| shape("commit_block", "missing stream scratch"))?;
                let ngram_conv = ss
                    .ngram_conv
                    .as_mut()
                    .ok_or_else(|| shape("commit_block", "missing n-gram conv scratch"))?;
                let width = ngram.streams * hidden;
                for &tok in kept_tokens {
                    ngram.inner.advance_history(i64::from(tok));
                }
                crate::causal_conv_dilated_batch(
                    cuda,
                    normed,
                    &ngram.conv_kernel,
                    &mut ngram.conv_state,
                    ngram_conv,
                    width,
                    ngram.conv_klen,
                    ngram.conv_dilation,
                    keep,
                )?;
            }
            for rb in &hr.delta_net {
                let Some(dn) = &mut self.layers[rb.layer].delta_net else {
                    return Err(shape("commit_block", "missing DeltaNet layer"));
                };
                let DeltaNetBufs::Replay { qkv, a, b } = &rb.bufs else {
                    return Err(shape("commit_block", "expected DeltaNet replay buffers"));
                };
                let delta = cache
                    .batch
                    .delta
                    .as_mut()
                    .ok_or_else(|| shape("commit_block", "missing DeltaNet scratch"))?;
                deltanet_conv_silu_batch(
                    cuda,
                    qkv,
                    &dn.conv_kernel,
                    &mut dn.conv_state,
                    &mut delta.conv,
                    keep,
                    dn.conv_dim,
                    dn.conv_klen,
                )?;
                let scale = (1.0f64 / (dn.head_key_dim as f64).sqrt()) as f32;
                let group_size = if dn.num_key_heads > 0 && dn.num_value_heads > dn.num_key_heads {
                    dn.num_value_heads / dn.num_key_heads
                } else {
                    1
                };
                deltanet_prefill_batch(
                    cuda,
                    &mut dn.recurrent_state,
                    &delta.conv,
                    &dn.a_log,
                    a,
                    b,
                    &dn.dt_bias,
                    &mut delta.out,
                    scale,
                    keep,
                    dn.head_key_dim,
                    dn.head_value_dim,
                    dn.num_value_heads,
                    dn.num_key_heads,
                    group_size,
                )?;
            }
            for rb in &hr.qsa {
                if let Some(attn) = &self.layers[rb.layer].attention
                    && attn.owns_kv
                    && let Some(qsa) = &attn.qsa_indexer
                    && let Some(kv) = self.kv.get_mut(rb.layer).and_then(Option::as_mut)
                    && let Some(tail) = &mut kv.qsa_tail
                    && let QsaBufs::Replay { qk } = &rb.bufs
                {
                    qsa_update_tail_batch(
                        cuda,
                        tail,
                        qk,
                        start,
                        keep,
                        qsa.heads,
                        qsa.head_dim,
                        qsa.compress_ratio,
                    )?;
                }
            }
            Ok(())
        })();
        self.batch_decode = Some(cache);
        replay_res?;
        self.pos = start + keep;
        Ok(())
    }

    /// Have every short-conv layer record the next `n`-row batched pass.
    fn arm_conv_rollback(&mut self, n: usize) -> Result<(), DeviceError> {
        for layer in &mut self.layers {
            let Some(conv) = &mut layer.short_conv else {
                continue;
            };
            if conv.klen <= 1 {
                continue;
            }
            if conv.rollback.as_ref().is_none_or(|rb| rb.cap < n) {
                let cap = n.next_power_of_two().max(4);
                conv.rollback = Some(ShortConvRollback {
                    before: self.cuda.alloc_f32(conv.embd * (conv.klen - 1))?,
                    bx: self.cuda.alloc_f32(cap * conv.embd)?,
                    cap,
                    rows: 0,
                    armed: false,
                });
            }
            let rb = conv.rollback.as_mut().expect("rollback allocated");
            rb.rows = 0;
            rb.armed = true;
        }
        Ok(())
    }

    /// Rebuild each short-conv state as if only the first `keep` of the
    /// `len` recorded rows had run.
    fn roll_back_short_conv(&mut self, keep: usize, len: usize) -> Result<(), DeviceError> {
        for (index, layer) in self.layers.iter_mut().enumerate() {
            let Some(conv) = &mut layer.short_conv else {
                continue;
            };
            if conv.klen <= 1 {
                continue;
            }
            let rb = conv
                .rollback
                .as_ref()
                .filter(|rb| rb.rows == len)
                .ok_or_else(|| {
                    shape(
                        "commit_block",
                        format!("layer {index}: short-conv rollback did not record the block"),
                    )
                })?;
            let (embd, klen) = (conv.embd, conv.klen);
            if keep == 0 {
                copy_d2d(&self.cuda, &conv.state, 0, &rb.before, 0, embd * (klen - 1))?;
            } else {
                shortconv_state_rotate(
                    &self.cuda,
                    &rb.before,
                    &rb.bx,
                    &mut conv.state,
                    keep,
                    embd,
                    klen,
                )?;
            }
        }
        Ok(())
    }

    /// Copy the ring slots positions `start..start + n` will be written to,
    /// before the block writes them.
    fn save_ring_rows(&mut self, start: usize, n: usize) -> Result<(), DeviceError> {
        let mut saved = std::mem::take(&mut self.ring_saved);
        let result = (|| {
            for (layer, cache) in self.kv.iter().enumerate() {
                let Some(cache) = cache.as_ref().filter(|c| c.ring) else {
                    continue;
                };
                save_cache_ring_rows(&self.cuda, &mut saved, layer, 0, cache, start, n)?;
            }
            Ok(())
        })();
        self.ring_saved = saved;
        result
    }

    /// Put back the ring slots of block rows `keep..len` saved by
    /// [`Self::save_ring_rows`] for the block at `start`.
    fn restore_ring_rows(
        &mut self,
        start: usize,
        keep: usize,
        len: usize,
    ) -> Result<(), DeviceError> {
        for rows in &self.ring_saved {
            let Some(cache) = self.kv[rows.layer].as_ref().filter(|c| c.ring) else {
                continue;
            };
            restore_cache_ring_rows(&self.cuda, cache, rows, start, keep, len)?;
        }
        Ok(())
    }

    /// What the last [`DeviceModel::prefill`] call did and why.
    pub fn last_prefill(&self) -> &PrefillStats {
        &self.prefill_stats
    }

    /// Test hook: take the per-row attention paths the reference uses when the
    /// tiled kernel is unavailable, so they can be checked against it.
    #[doc(hidden)]
    pub fn force_untiled_prefill_attention(&mut self, on: bool) {
        self.untiled_prefill_attention = on;
    }

    /// Test hook: cap the rows one batched pass allocates for, so the chunk loop
    /// runs without a real allocation failure. 0 removes the cap.
    #[doc(hidden)]
    pub fn cap_prefill_batch_rows(&mut self, rows: usize) {
        self.prefill_batch_rows_cap = rows;
    }

    /// Test hook: make the batch scratch allocation fail for real, so the
    /// token-by-token fallback runs after a genuine CUDA error.
    #[doc(hidden)]
    pub fn inject_batch_alloc_failure(&mut self, on: bool) {
        self.inject_batch_alloc_failure = on;
    }

    /// The reference's `batchedPrefillEligible`, restricted to the conditions
    /// that can fail for a model the device loader accepted.
    fn prefill_gate(&self, n: usize) -> Option<String> {
        if n < 2 {
            return Some("fewer than two tokens: the reference needs at least two rows".into());
        }
        // `prefill()` dispatches `self.looped.is_some()` and `self.latent_loop.is_some()`
        // ahead of `prefill_gate`; keep this defensive guard here too.
        if self.looped.is_some() || self.latent_loop.is_some() || self.mistral5.is_some() {
            return Some(format!(
                "architecture {} runs the exact token-by-token path",
                self.arch
            ));
        }
        // Shared-KV consumer layers write nothing and only the last row's
        // output matters past them, so they run per token on that row after the
        // owning layers. That needs them to be a suffix whose sources are
        // owning layers.
        let owned_end = self.owned_layer_end();
        for (index, layer) in self.layers.iter().enumerate().skip(owned_end) {
            let Some(attention) = &layer.attention else {
                return Some(format!(
                    "layer {index}: a layer without attention follows shared-KV layers"
                ));
            };
            if attention.owns_kv {
                return Some(format!(
                    "layer {index}: an owning layer follows shared-KV layers"
                ));
            }
            if attention.kv_source >= owned_end || self.kv[attention.kv_source].is_none() {
                return Some(format!(
                    "layer {index}: its KV source {} is not an owning layer",
                    attention.kv_source
                ));
            }
            if let Some(reason) = &attention.prefill_blocker {
                return Some(reason.clone());
            }
        }
        if owned_end < self.layers.len() && mantle_engine::taps::is_active() {
            return Some("activation capture needs every shared-KV row".into());
        }
        if owned_end < self.layers.len() && self.sidecar.is_some() {
            return Some("sidecar activation capture needs every shared-KV row".into());
        }
        if owned_end < self.layers.len() && self.head_input.streams().is_some() {
            return Some("residual streams with shared-KV suffix run token by token".into());
        }
        let dims = &self.dims;
        for (index, layer) in self.layers.iter().enumerate().take(owned_end) {
            if let Some(dn) = &layer.delta_net
                && (dn.value_dim != dims.max_delta_value_dim
                    || dn.conv_dim != dims.max_delta_conv_dim
                    || dn.num_value_heads != dims.max_delta_value_heads)
            {
                return Some(format!(
                    "layer {index}: DeltaNet widths differ from the model maximum"
                ));
            }
            let Some(attention) = &layer.attention else {
                continue;
            };
            if let Some(qsa) = &attention.qsa_indexer
                && let Some(Some(cache)) = self.kv.get(index)
            {
                let end_complete = (self.pos + n) / qsa.compress_ratio;
                let keep = qsa.budget / qsa.compress_ratio;
                if cache.ring && end_complete > keep {
                    return Some(format!(
                        "layer {index}: QSA sparse selection requires non-ring KV cache"
                    ));
                }
            }
            if let Some(reason) = &attention.prefill_blocker {
                return Some(reason.clone());
            }
            if !attention.owns_kv {
                return Some(format!(
                    "layer {index}: an owning-layer prefix holds a shared-KV layer"
                ));
            }
            if !attention.kv_stride.is_multiple_of(32) {
                return Some(format!(
                    "layer {index}: KV row of {} elements is not a multiple of the 32-element block",
                    attention.kv_stride
                ));
            }
        }
        None
    }

    pub(super) fn prefill_serial(
        &mut self,
        tokens: &[u32],
        embeds: Option<&[Option<Vec<f32>>]>,
        reason: String,
        suppress_sidecar: bool,
        compute_logits: bool,
    ) -> Result<Vec<f32>, DeviceError> {
        let (last, head) = tokens
            .split_last()
            .ok_or_else(|| shape("prefill", "no tokens to prefill"))?;
        // Intermediate positions skip the logits download, like the reference's
        // device-greedy stepping. Each still feeds its taps to an active
        // drafter, which accepts positions only in order.
        let lookahead_window = 64usize;
        let head_out = if suppress_sidecar || !self.has_sidecar() {
            super::HeadOutput::None
        } else {
            super::HeadOutput::FullLogits
        };
        for (index, &token) in head.iter().enumerate() {
            if tokens.len() > 1 && index.is_multiple_of(lookahead_window) {
                let end = (index + lookahead_window).min(tokens.len());
                prefetch_ngram_layers_madvise(&mut self.layers, tokens, index, end);
            }
            let start_pos = self.pos;
            if let Some(row) = embeds.and_then(|rows| rows[index].as_deref()) {
                self.run_embedded_token(token, row)?;
            } else {
                let _ = self.run_core(token, head_out, None)?;
            }
            self.inject_mtp_taps_if_active(start_pos, 1)?;
        }
        let logits = if let Some(row) = embeds.and_then(|rows| rows[head.len()].as_deref()) {
            self.run_embedded_token(*last, row)?;
            if compute_logits {
                self.scratch
                    .logits
                    .download(&self.cuda, &mut self.scratch.host_logits)?;
                self.scratch.host_logits[..self.output_vocab_len()].to_vec()
            } else {
                Vec::new()
            }
        } else if suppress_sidecar {
            self.forward_token_state_only(*last)?;
            Vec::new()
        } else if !compute_logits {
            if self.has_sidecar() || self.mtp.is_some() || self.nextn_mtp.is_some() {
                let _ = self.forward_token(*last)?;
            } else {
                self.forward_token_state_only(*last)?;
            }
            Vec::new()
        } else {
            self.forward_token(*last)?
        };
        self.prefill_stats = PrefillStats {
            batched: false,
            prompt_tokens: tokens.len(),
            chunks: 0,
            chunk_rows: 0,
            fallback_reason: Some(reason),
        };
        Ok(logits)
    }

    /// First layer of the shared-KV suffix, or the layer count when every layer
    /// owns its KV.
    pub(super) fn owned_layer_end(&self) -> usize {
        self.layers
            .iter()
            .position(|layer| layer.attention.as_ref().is_some_and(|a| !a.owns_kv))
            .unwrap_or(self.layers.len())
    }

    /// One chunk. Only the last chunk of a prompt produces logits; the earlier
    /// ones exist to fill the caches and carried state.
    #[allow(clippy::too_many_arguments)]
    fn prefill_batched(
        &mut self,
        tokens: &[u32],
        embeds: Option<&[Option<Vec<f32>>]>,
        mrope_pos_thw: Option<&DeviceBuffer>,
        batch: &mut Batch,
        last: bool,
        suppress_sidecar: bool,
        compute_logits: bool,
    ) -> Result<Vec<f32>, DeviceError> {
        let n = tokens.len();
        let owned_end = self.owned_layer_end();
        let start_pos = self.pos;
        let sidecar_slot = if !suppress_sidecar && let Some(cap) = self.sidecar_capture.as_mut() {
            cap.prepare_slot(&self.cuda, SidecarCaptureSlot::Batch, n, self.dims.hidden)?;
            Some(SidecarCaptureSlot::Batch)
        } else {
            None
        };
        self.prefill_owned_layers_target(
            BatchInput::Tokens { tokens, embeds },
            batch,
            owned_end,
            CudaBatchTarget::Prefill { start_pos },
            true,
            false,
            None,
            mrope_pos_thw,
            sidecar_slot,
        )?;
        // Ordinary prefill only projects the last row. Calibration needs the others too,
        // and sidecar drafters can request all `n` final normed hidden rows.
        let need_logits = last && compute_logits;
        let prefix = n - usize::from(need_logits);
        let need_output_taps = prefix > 0 && mantle_engine::taps::is_wanted(&self.output.name);
        let need_sidecar_final = sidecar_slot.is_some()
            && self
                .sidecar_capture
                .as_ref()
                .is_some_and(|c| c.tap_spec.needs_final_hidden);
        if need_output_taps || need_sidecar_final {
            let norm_rows = if need_sidecar_final { n } else { prefix };
            let hidden = self.dims.hidden;
            match &self.head_input {
                DeviceHeadInput::Norm(norm) => rmsnorm_rows(
                    &self.cuda,
                    &mut batch.normed,
                    &batch.x,
                    norm,
                    self.rms_epsilon,
                    hidden,
                    norm_rows,
                )?,
                DeviceHeadInput::Streams(mixer) => mix_read_batch_maybe_wb(
                    &Gemm::new(&self.cuda, &self.blas, self.mma_terms),
                    &mut batch.gemm,
                    mixer,
                    batch
                        .streams
                        .as_mut()
                        .ok_or_else(|| shape("streams", "missing batch stream scratch"))?,
                    &mut batch.normed,
                    hidden,
                    self.rms_epsilon,
                    norm_rows,
                    None,
                )?,
            }
            if need_output_taps {
                self.output
                    .capture_input(&self.cuda, &batch.normed, prefix)?;
            }
            if need_sidecar_final
                && let (Some(slot), Some(cap)) = (sidecar_slot, self.sidecar_capture.as_mut())
                && let Some(bufs) = cap.slot_buffers_mut(slot)
            {
                bufs.record_final_hidden(&self.cuda, &batch.normed, n, hidden)?;
            }
        }
        if !last || (!compute_logits && owned_end == self.layers.len()) {
            self.prefill_nextn_mtp_chunk(tokens, start_pos, batch)?;
            self.pos += n;
            if let Some(slot) = sidecar_slot {
                self.commit_sidecar_taps(start_pos, n, slot, false)?;
            }
            return Ok(Vec::new());
        }
        if owned_end == self.layers.len() {
            let logits = self.prefill_head(batch)?;
            self.prefill_nextn_mtp_chunk(tokens, start_pos, batch)?;
            if let Some(slot) = sidecar_slot {
                self.commit_sidecar_taps(start_pos, n, slot, false)?;
            }
            return Ok(logits);
        }
        self.prefill_nextn_mtp_chunk(tokens, start_pos, batch)?;
        // The shared layers see only the last row, at its own position, with
        // that token's per-layer inputs.
        let hidden = self.dims.hidden;
        let last_token = tokens[n - 1];
        self.embed_token(last_token)?;
        self.load_per_layer_inputs(last_token)?;
        self.scratch.x.copy_device_range(
            &self.cuda,
            &self.scratch.x,
            0,
            &batch.x,
            (n - 1) * hidden,
            hidden,
        )?;
        self.pos += n - 1;
        let _ =
            self.run_decoder_layers(last_token, owned_end, super::HeadOutput::FullLogits, None)?;
        self.scratch
            .logits
            .download(&self.cuda, &mut self.scratch.host_logits)?;
        Ok(self.scratch.host_logits[..self.output_vocab_len()].to_vec())
    }

    /// Advances `nextn_mtp` across a prefilled chunk of `tokens` starting at
    /// `start_pos`, reusing `batch` (after `taps` and `prefill_head` have read
    /// the trunk's `bs.state`). Runs attention-only batched prefill when `m >= 2`
    /// and the chunk fits `batch`, skipping the discarded MTP FFN completely.
    fn prefill_nextn_mtp_chunk(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        batch: &mut Batch,
    ) -> Result<(), DeviceError> {
        if self.nextn_mtp.is_none() || batch.streams.is_none() {
            return Ok(());
        }
        let n = tokens.len();
        let DeviceModel {
            blas,
            cuda,
            mma_terms,
            scratch,
            embedding,
            resident_embedding,
            nextn_mtp,
            output,
            rms_epsilon,
            embedding_multiplier,
            mu_p_scale,
            lm_head_multiplier,
            final_logit_softcap,
            attn_logit_softcap,
            int8_decode,
            ..
        } = self;
        let Some(nextn) = nextn_mtp.as_deref_mut() else {
            return Ok(());
        };
        let hidden = nextn.hidden;
        let streams = nextn.streams;
        let width = nextn.width;
        let has_prev = nextn.has_last_h() && nextn.position() + 1 == start_pos;
        let m = usize::from(has_prev) + n.saturating_sub(1);

        let can_batch = m >= 2
            && batch.x.len() >= m * hidden
            && batch.normed.len() >= m * hidden
            && batch.proj.len() >= m * hidden
            && batch.streams.as_ref().is_some_and(|bs| {
                bs.state.len() >= n * width
                    && bs.normed.len() >= m * width
                    && bs.inject.len() >= m * streams
                    && matches!(
                        &nextn.layer.residual,
                        DeviceResidual::Streams { attn, .. } if bs.low.len() >= m * attn.rank
                    )
            })
            && nextn.kv.first().and_then(Option::as_ref).is_some()
            && nextn.layer.attention.as_ref().is_some_and(|attn| {
                let q_dim = attn.head_count * attn.head_dim;
                attn.wk.is_some()
                    && attn.window == 0
                    && (attn.v_ones.is_none() || batch.v_normed.is_some())
                    && batch.q.len() >= m * q_dim
                    && batch.q_normed.len() >= m * q_dim
                    && batch.attn.len() >= m * q_dim
                    && batch.gate.len() >= m * q_dim
                    && (!attn.fused_q_gate
                        || batch
                            .q_fused
                            .as_ref()
                            .is_some_and(|b| b.len() >= m * 2 * q_dim))
                    && batch.k.len() >= m * attn.kv_stride
                    && batch.k_normed.len() >= m * attn.kv_stride
                    && batch.v.len() >= m * attn.kv_stride
                    && attn.qsa_indexer.as_ref().is_none_or(|qsa| {
                        batch.qsa.as_ref().is_some_and(|qb| {
                            qb.qk.len() >= m * (qsa.heads + 1) * qsa.head_dim
                                && qb.q_normed.len() >= m * qsa.heads * qsa.head_dim
                        })
                    })
            });

        if !can_batch {
            let bs = batch
                .streams
                .as_ref()
                .ok_or_else(|| shape("streams", "missing batch stream scratch"))?;
            if has_prev {
                nextn.step_internal(
                    cuda,
                    blas,
                    scratch,
                    super::nextn_mtp::HiddenSource::SelfPrev,
                    tokens[0],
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
            for j in 0..n.saturating_sub(1) {
                nextn.step_internal(
                    cuda,
                    blas,
                    scratch,
                    super::nextn_mtp::HiddenSource::Buf(&bs.state, j * width),
                    tokens[j + 1],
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
            nextn.save_h_prev(cuda, &bs.state, (n - 1) * width)?;
            return Ok(());
        }

        let gemm = Gemm::new(cuda, blas, *mma_terms);
        let mtp_tokens = if has_prev {
            &tokens[..n]
        } else {
            &tokens[1..n]
        };
        let emb_scale = super::branch_scale(*embedding_multiplier);
        let mut host_emb = vec![0.0f32; m * hidden];
        let mut emb_row = Vec::new();
        for (idx, &tok) in mtp_tokens.iter().enumerate() {
            host_embedding_row(embedding, tok, &mut emb_row)?;
            if emb_scale != 1.0 {
                for v in &mut emb_row {
                    *v *= emb_scale;
                }
            }
            if *mu_p_scale != 1.0 {
                for v in &mut emb_row {
                    *v *= *mu_p_scale;
                }
            }
            host_emb[idx * hidden..(idx + 1) * hidden].copy_from_slice(&emb_row);
        }
        batch.x.upload_f32_at(cuda, 0, &host_emb)?;
        rmsnorm_rows(
            cuda,
            &mut batch.normed,
            &batch.x,
            &nextn.embedding_norm,
            *rms_epsilon,
            hidden,
            m,
        )?;
        gemm.project(
            Op::StreamMix,
            &mut batch.gemm,
            &nextn.embedding_proj,
            &batch.normed,
            &mut batch.proj,
            m,
        )?;

        {
            let bs = batch
                .streams
                .as_mut()
                .ok_or_else(|| shape("streams", "missing batch stream scratch"))?;
            if has_prev {
                let mut dst0 = bs.normed.view(0, width)?;
                rmsnorm_rows(
                    cuda,
                    &mut dst0,
                    &nextn.h_prev,
                    &nextn.hidden_norm,
                    *rms_epsilon,
                    width,
                    1,
                )?;
                if m > 1 {
                    let mut dst_rest = bs.normed.view(width, (m - 1) * width)?;
                    let src_rest = bs.state.view(0, (m - 1) * width)?;
                    rmsnorm_rows(
                        cuda,
                        &mut dst_rest,
                        &src_rest,
                        &nextn.hidden_norm,
                        *rms_epsilon,
                        width,
                        m - 1,
                    )?;
                }
            } else {
                let mut dst = bs.normed.view(0, m * width)?;
                let src = bs.state.view(0, m * width)?;
                rmsnorm_rows(
                    cuda,
                    &mut dst,
                    &src,
                    &nextn.hidden_norm,
                    *rms_epsilon,
                    width,
                    m,
                )?;
            }
            // Save the trunk's last row as the next chunk/decode anchor before
            // overwriting `bs.state` with the fused MTP residual streams.
            nextn.save_h_prev(cuda, &bs.state, (n - 1) * width)?;

            let total_h_rows = m * streams;
            let blocks_h = hidden.div_ceil(32);
            let max_bf16_rows = batch
                .gemm
                .bf16
                .iter()
                .map(|b| b.len() / hidden)
                .max()
                .unwrap_or(1);
            let max_proj_rows = (batch.gemm.xsc.len() / blocks_h)
                .min(batch.gemm.xq.len() / (blocks_h * 32))
                .min(max_bf16_rows)
                .max(1);
            let mut done = 0usize;
            while done < total_h_rows {
                let take = (total_h_rows - done).min(max_proj_rows);
                let src = bs.normed.view(done * hidden, take * hidden)?;
                let mut dst = bs.state.view(done * hidden, take * hidden)?;
                gemm.project(
                    Op::StreamMix,
                    &mut batch.gemm,
                    &nextn.hidden_proj,
                    &src,
                    &mut dst,
                    take,
                )?;
                done += take;
            }

            let ones = vec![1.0f32; m * streams];
            bs.inject.upload_f32_at(cuda, 0, &ones)?;
            stream_write_back_rows(
                cuda,
                &mut bs.state,
                &batch.proj,
                &bs.inject,
                hidden,
                streams,
                m,
            )?;

            let DeviceResidual::Streams { attn, .. } = &nextn.layer.residual else {
                return Err(shape("nextn_mtp", "missing stream mixer"));
            };
            mix_read_batch_maybe_wb(
                &gemm,
                &mut batch.gemm,
                attn,
                bs,
                &mut batch.normed,
                hidden,
                *rms_epsilon,
                m,
                None,
            )?;
        }

        let attention = nextn
            .layer
            .attention
            .as_ref()
            .ok_or_else(|| shape("nextn_mtp", "missing attention block"))?;
        let cache = nextn
            .kv
            .first_mut()
            .and_then(Option::as_mut)
            .ok_or_else(|| shape("nextn_mtp", "missing KV cache"))?;
        let saved_n = batch.n;
        batch.n = m;
        let attn_res = run_attention_batch(
            &gemm,
            batch,
            scratch,
            attention,
            cache,
            None,
            CudaBatchTarget::Prefill {
                start_pos: nextn.pos,
            },
            AttentionArgs {
                layer: 0,
                start_pos: nextn.pos,
                rope_delta: 0,
                mrope: None,
                eps: *rms_epsilon,
                softcap: *attn_logit_softcap,
                n_head: attention.head_count,
                untiled: false,
                ranges: None,
                qsa_rollback: None,
                sidecar_taps: None,
                step_meta: None,
            },
        );
        batch.n = saved_n;
        attn_res?;
        nextn.pos += m;
        Ok(())
    }

    /// Single-pass masked decision forward (`d1_attention`) on device,
    /// returning raw vocabulary logits at `code_slots` and post-`output_norm`
    /// hidden states at `pointer_slots` and `0..state_width`.
    ///
    /// Full-attention layers use `mask` (`Causal`, `State`, `Prompt`, or `Set`),
    /// while `short_conv`, `delta_net`, and `sliding_attention` layers stay
    /// causal over the packed sequence. Always resets device state before and
    /// after execution.
    pub fn forward_slots(
        &mut self,
        tokens: &[u32],
        mask: &mantle_engine::d1::DecisionMask<'_>,
        code_slots: &[usize],
        pointer_slots: &[usize],
        state_width: usize,
    ) -> Result<mantle_engine::d1::SlotReadout, DeviceError> {
        let n = tokens.len();
        if n == 0 {
            return Err(shape("forward_slots", "no tokens to run"));
        }
        if n > self.dims.max_context {
            return Err(DeviceError::ContextExceeded {
                pos: n - 1,
                max: self.dims.max_context,
            });
        }
        if state_width > n {
            return Err(shape(
                "forward_slots",
                format!("state_width {state_width} exceeds sequence length {n}"),
            ));
        }
        for &slot in code_slots.iter().chain(pointer_slots.iter()) {
            if slot >= n {
                return Err(shape(
                    "forward_slots",
                    format!("slot index {slot} out of bounds for sequence length {n}"),
                ));
            }
        }
        let vocab = self.embedding.rows();
        if let Some(&token) = tokens.iter().find(|&&token| token as usize >= vocab) {
            return Err(DeviceError::TokenOutOfRange { token, vocab });
        }
        if self.looped.is_some()
            || self.owned_layer_end() != self.layers.len()
            || !matches!(self.head_input, DeviceHeadInput::Norm(_))
        {
            return Err(unsupported(
                "device forward_slots requires a single-stream non-looped model with owned KV",
            ));
        }
        if let Some(reason) = self.prefill_gate(n.max(2)) {
            return Err(unsupported(format!(
                "device forward_slots requires batched prefill support: {reason}"
            )));
        }

        let ranges_dev = if matches!(mask, mantle_engine::d1::DecisionMask::Causal) {
            None
        } else {
            let flat = mantle_engine::d1::pack_visible_ranges_i32(mask, n)
                .map_err(|msg| shape("forward_slots", msg))?;
            let buf = self.cuda.alloc_typed(crate::DType::I32, flat.len())?;
            buf.upload_i32_prefix(&self.cuda, &flat)?;
            Some(buf)
        };

        self.reset()?;
        if n >= HOST_DENSE_STREAM_MIN_N && max_host_dense_matrix_bytes(&self.layers) > 0 {
            self.scratch.host_dense_decode.release_device_slot();
        }
        let mut batch = Batch::new(&self.cuda, self, n, false)?;
        let owned_end = self.owned_layer_end();
        let run_res = (|| -> Result<mantle_engine::d1::SlotReadout, DeviceError> {
            self.prefill_owned_layers_target(
                BatchInput::Tokens {
                    tokens,
                    embeds: None,
                },
                &mut batch,
                owned_end,
                CudaBatchTarget::Prefill { start_pos: 0 },
                false,
                false,
                ranges_dev.as_ref(),
                None,
                None,
            )?;

            let hidden = self.dims.hidden;
            let eps = self.rms_epsilon;
            let keep_vocab = self.output_vocab_len();
            let DeviceModel {
                blas,
                cuda,
                scratch,
                output,
                head_input,
                lm_head_multiplier,
                final_logit_softcap,
                int8_decode,
                ..
            } = self;
            let DeviceHeadInput::Norm(output_norm) = head_input else {
                return Err(unsupported("expected single-stream output norm"));
            };

            let mut code_logits = Vec::with_capacity(code_slots.len());
            for &slot in code_slots {
                batch.last.copy_device_range(
                    cuda,
                    &batch.last,
                    0,
                    &batch.x,
                    slot * hidden,
                    hidden,
                )?;
                rmsnorm(cuda, &mut scratch.norm, &batch.last, output_norm, eps)?;
                matvec_selected_ready(
                    cuda,
                    blas,
                    *int8_decode,
                    output,
                    &mut scratch.logits,
                    &scratch.norm,
                    &mut scratch.bf16_act,
                    &mut scratch.x_quant,
                    &mut scratch.x_scale,
                    None,
                )?;
                let scale = branch_scale(*lm_head_multiplier);
                if scale != 1.0 {
                    scale_f32_in_place(cuda, &mut scratch.logits, scale)?;
                }
                if *final_logit_softcap > 0.0 {
                    logit_softcap(cuda, &mut scratch.logits, *final_logit_softcap)?;
                }
                scratch.logits.download(cuda, &mut scratch.host_logits)?;
                code_logits.push(scratch.host_logits[..keep_vocab].to_vec());
            }

            let mut pointer_hidden = Vec::new();
            let mut state_hidden = Vec::new();
            if !pointer_slots.is_empty() || state_width > 0 {
                rmsnorm_rows(
                    cuda,
                    &mut batch.normed,
                    &batch.x,
                    output_norm,
                    eps,
                    hidden,
                    n,
                )?;
                let mut all_normed = vec![0.0f32; n * hidden];
                batch.normed.download(cuda, &mut all_normed)?;
                if !pointer_slots.is_empty() {
                    pointer_hidden.reserve(pointer_slots.len() * hidden);
                    for &slot in pointer_slots {
                        pointer_hidden
                            .extend_from_slice(&all_normed[slot * hidden..(slot + 1) * hidden]);
                    }
                }
                if state_width > 0 {
                    state_hidden.extend_from_slice(&all_normed[..state_width * hidden]);
                }
            }

            Ok(mantle_engine::d1::SlotReadout {
                code_logits,
                pointer_hidden,
                state_hidden,
                hidden_size: hidden,
            })
        })();
        let reset_res = self.reset();
        let readout = run_res?;
        reset_res?;
        Ok(readout)
    }

    /// Runs all layers causally on `tokens`, writing KV and advancing `self.pos`,
    /// leaving the pre-output-norm residual stream `[tokens.len(), hidden]` in
    /// `batch.x` without invoking `lm_head`.
    pub(super) fn encode_clean_chunk(
        &mut self,
        tokens: &[u32],
        batch: &mut Batch,
    ) -> Result<(), DeviceError> {
        let n = tokens.len();
        if n == 0 {
            return Err(shape("encode_clean", "no tokens to encode"));
        }
        if self.pos + n > self.dims.max_context {
            return Err(DeviceError::ContextExceeded {
                pos: self.pos + n - 1,
                max: self.dims.max_context,
            });
        }
        let vocab = self.embedding.rows();
        if let Some(&token) = tokens.iter().find(|&&token| token as usize >= vocab) {
            return Err(DeviceError::TokenOutOfRange { token, vocab });
        }
        let owned_end = self.owned_layer_end();
        if owned_end != self.layers.len() {
            return Err(unsupported(
                "encode_clean_chunk requires all layers to own KV caches",
            ));
        }
        batch.n = n;
        let start_pos = self.pos;
        self.prefill_owned_layers_target(
            BatchInput::Tokens {
                tokens,
                embeds: None,
            },
            batch,
            owned_end,
            CudaBatchTarget::Prefill { start_pos },
            false,
            false,
            None,
            None,
            None,
        )?;
        self.pos += n;
        Ok(())
    }

    /// Gathers host embeddings for `tokens`, uploads them to rows
    /// `0..tokens.len()` of `batch.x`, and applies `embedding_norm`,
    /// `embedding_multiplier`, and `mu_p_scale` identically to
    /// `BatchInput::Tokens`.
    pub(super) fn upload_token_embeddings_prefix(
        &self,
        tokens: &[u32],
        batch: &mut Batch,
    ) -> Result<(), DeviceError> {
        upload_token_embeddings(
            &self.cuda,
            &self.embedding,
            self.embedding_norm.as_ref(),
            tokens,
            None,
            batch,
            self.rms_epsilon,
            self.dims.hidden,
            self.embedding_multiplier,
            self.mu_p_scale,
        )
    }

    /// Runs a fused causal commit + bidirectional denoise pass in a single
    /// layer sweep: rows `0..commit_len` run causally, store into KV at
    /// `pos_start..pos_start + commit_len`, and advance `self.pos += commit_len`;
    /// rows `commit_len..n` attend bidirectionally to `0..pos_start + commit_len`
    /// plus their own block without writing KV.
    ///
    /// Leaves the pre-output-norm residual stream for all `n` rows in `batch.x`.
    pub(super) fn run_staged_commit_and_bidirectional_block(
        &mut self,
        batch: &mut Batch,
        commit_len: usize,
        pos_start: usize,
        block_len: usize,
        guided: bool,
    ) -> Result<(), DeviceError> {
        let owned_end = self.owned_layer_end();
        if owned_end != self.layers.len() {
            return Err(unsupported(
                "commit+bidirectional block forward requires all layers to own KV caches",
            ));
        }
        if pos_start != self.pos {
            return Err(shape(
                "commit_and_bidirectional_block",
                format!(
                    "pos_start {pos_start} does not match model pos {}",
                    self.pos
                ),
            ));
        }
        if self.pos + commit_len + block_len > self.dims.max_context {
            return Err(DeviceError::ContextExceeded {
                pos: self.pos + commit_len + block_len - 1,
                max: self.dims.max_context,
            });
        }
        let n = commit_len + if guided { block_len * 2 } else { block_len };
        batch.n = n;
        self.prefill_owned_layers_target(
            BatchInput::Staged { rows: n },
            batch,
            owned_end,
            CudaBatchTarget::CommitAndBidirectionalBlock {
                commit_len,
                pos_start,
                block_len,
                guided,
            },
            false,
            false,
            None,
            None,
            None,
        )?;
        self.pos += commit_len;
        Ok(())
    }

    /// Runs all layers non-causally over continuous rows already staged in
    /// `batch.x` without writing KV caches or advancing `self.pos`.
    ///
    /// Leaves the pre-output-norm residual stream in `batch.x`.
    pub(super) fn run_staged_bidirectional_block(
        &mut self,
        batch: &mut Batch,
        prefix_len: usize,
        pos_start: usize,
        block_len: usize,
        guided: bool,
    ) -> Result<(), DeviceError> {
        let owned_end = self.owned_layer_end();
        if owned_end != self.layers.len() {
            return Err(unsupported(
                "bidirectional block forward requires all layers to own KV caches",
            ));
        }
        let rows = if guided { block_len * 2 } else { block_len };
        batch.n = rows;
        self.prefill_owned_layers_target(
            BatchInput::Staged { rows },
            batch,
            owned_end,
            CudaBatchTarget::BidirectionalBlock {
                prefix_len,
                pos_start,
                block_len,
                guided,
                use_dev_pos: false,
            },
            false,
            false,
            None,
            None,
            None,
        )
    }

    /// Variant of [`Self::run_staged_bidirectional_block`] that reads the live
    /// prefix length from `self.step_meta[0]` and RoPE/Llama4 position from
    /// `self.step_meta[1]` so a captured CUDA graph stays position-independent.
    pub(super) fn run_staged_bidirectional_block_dev_pos(
        &mut self,
        batch: &mut Batch,
        with_prefix: bool,
        block_len: usize,
        guided: bool,
    ) -> Result<(), DeviceError> {
        let owned_end = self.owned_layer_end();
        if owned_end != self.layers.len() {
            return Err(unsupported(
                "bidirectional block forward requires all layers to own KV caches",
            ));
        }
        let rows = if guided { block_len * 2 } else { block_len };
        batch.n = rows;
        self.prefill_owned_layers_target(
            BatchInput::Staged { rows },
            batch,
            owned_end,
            CudaBatchTarget::BidirectionalBlock {
                prefix_len: usize::from(with_prefix),
                pos_start: 0,
                block_len,
                guided,
                use_dev_pos: true,
            },
            false,
            false,
            None,
            None,
            None,
        )
    }

    /// Embeddings, per-layer inputs and layers `..owned_end` over the batch.
    #[allow(clippy::too_many_arguments)]
    fn prefill_owned_layers_target(
        &mut self,
        input: BatchInput<'_>,
        batch: &mut Batch,
        owned_end: usize,
        mut target: CudaBatchTarget<'_, '_>,
        stream_experts: bool,
        use_batch_graphs: bool,
        ranges: Option<&DeviceBuffer>,
        mrope_pos_thw: Option<&DeviceBuffer>,
        sidecar_slot: Option<SidecarCaptureSlot>,
    ) -> Result<(), DeviceError> {
        let n = input.len();
        let DeviceModel {
            blas,
            cuda,
            mrope_axis_map,
            layers,
            kv,
            specache,
            scratch,
            step_meta,
            embedding,
            embedding_norm,
            per_layer,
            dims,
            rms_epsilon,
            post_norm_eps,
            embedding_multiplier,
            mu_p_scale,
            residual_scale,
            attn_logit_softcap,
            mamba_cfg,
            pos: _,
            rope_delta,
            untiled_prefill_attention,
            int8_decode,
            mma_terms,
            graphs,
            hybrid_rollback,
            sidecar_capture,
            ..
        } = self;
        let mrope = mrope_axis_map.as_ref().zip(mrope_pos_thw);
        let rope_delta = *rope_delta;
        let hidden = dims.hidden;
        let start_pos = match &target {
            CudaBatchTarget::Prefill { start_pos } => *start_pos,
            CudaBatchTarget::BidirectionalBlock { pos_start, .. }
            | CudaBatchTarget::CommitAndBidirectionalBlock { pos_start, .. } => *pos_start,
            CudaBatchTarget::Decode { .. } => 0,
        };
        let eps = *rms_epsilon;
        let post_eps = *post_norm_eps;
        let gemm = Gemm::new(cuda, blas, *mma_terms);

        let _chunk = nvtx_range!("prefill chunk [{n} tokens at {start_pos}]");
        if let BatchInput::Tokens { tokens, embeds } = input {
            upload_token_embeddings(
                cuda,
                embedding,
                embedding_norm.as_ref(),
                tokens,
                embeds,
                batch,
                eps,
                hidden,
                *embedding_multiplier,
                *mu_p_scale,
            )?;
        }
        if let CudaBatchTarget::Decode { seqs } = &target {
            if let Some(conv_scratch) = &batch.conv
                && let Some(ptrs_buf) = &conv_scratch.state_ptrs
            {
                let mut addrs = Vec::with_capacity(ptrs_buf.len());
                for (layer_idx, layer) in layers.iter().enumerate().take(owned_end) {
                    if layer.short_conv.is_none() {
                        continue;
                    }
                    for seq in seqs.iter() {
                        let buf = seq.short_conv[layer_idx].as_ref().ok_or_else(|| {
                            shape(
                                "step_batch",
                                format!("layer {layer_idx}: missing short-conv state"),
                            )
                        })?;
                        addrs.push(buf.address() as u64);
                    }
                }
                upload_device_ptrs(cuda, ptrs_buf, &addrs)?;
            }
            if let Some(delta_scratch) = &batch.delta
                && let (Some(conv_ptrs_buf), Some(rec_ptrs_buf)) = (
                    &delta_scratch.conv_state_ptrs,
                    &delta_scratch.rec_state_ptrs,
                )
            {
                let mut conv_addrs = Vec::with_capacity(conv_ptrs_buf.len());
                let mut rec_addrs = Vec::with_capacity(rec_ptrs_buf.len());
                for (layer_idx, layer) in layers.iter().enumerate().take(owned_end) {
                    if layer.delta_net.is_none() {
                        continue;
                    }
                    for seq in seqs.iter() {
                        let st = seq.delta_net[layer_idx].as_ref().ok_or_else(|| {
                            shape(
                                "step_batch",
                                format!("layer {layer_idx}: missing DeltaNet state"),
                            )
                        })?;
                        conv_addrs.push(st.conv_state.address() as u64);
                        rec_addrs.push(st.recurrent_state.address() as u64);
                    }
                }
                upload_device_ptrs(cuda, conv_ptrs_buf, &conv_addrs)?;
                upload_device_ptrs(cuda, rec_ptrs_buf, &rec_addrs)?;
            }
            if let Some(mamba_scratch) = &batch.mamba
                && let (Some(conv_ptrs_buf), Some(ssm_ptrs_buf)) = (
                    &mamba_scratch.conv_state_ptrs,
                    &mamba_scratch.ssm_state_ptrs,
                )
            {
                let mut conv_addrs = Vec::with_capacity(conv_ptrs_buf.len());
                let mut ssm_addrs = Vec::with_capacity(ssm_ptrs_buf.len());
                for (layer_idx, layer) in layers.iter().enumerate().take(owned_end) {
                    if layer.mamba.is_none() {
                        continue;
                    }
                    for seq in seqs.iter() {
                        let st = seq.mamba[layer_idx].as_ref().ok_or_else(|| {
                            shape(
                                "step_batch",
                                format!("layer {layer_idx}: missing Mamba state"),
                            )
                        })?;
                        conv_addrs.push(st.conv_state.address() as u64);
                        ssm_addrs.push(st.ssm_state.address() as u64);
                    }
                }
                upload_device_ptrs(cuda, conv_ptrs_buf, &conv_addrs)?;
                upload_device_ptrs(cuda, ssm_ptrs_buf, &ssm_addrs)?;
            }
            if let Some(ptrs_buf) = &batch.ngram_ptrs {
                let mut addrs = Vec::with_capacity(ptrs_buf.len());
                for (layer_idx, layer) in layers.iter().enumerate().take(owned_end) {
                    if layer.ngram_embed.is_none() {
                        continue;
                    }
                    for seq in seqs.iter() {
                        let state = seq.ngram[layer_idx].as_ref().ok_or_else(|| {
                            shape(
                                "step_batch",
                                format!("layer {layer_idx}: missing n-gram state"),
                            )
                        })?;
                        addrs.push(state.conv_state.address() as u64);
                    }
                }
                upload_device_ptrs(cuda, ptrs_buf, &addrs)?;
            }
        }
        if let Some(bs) = &mut batch.streams {
            repeat_streams_rows(cuda, &mut bs.state, &batch.x, hidden, dims.streams, n)?;
        }
        if let Some(per_layer) = per_layer.as_ref()
            && let BatchInput::Tokens { tokens, .. } = input
        {
            let _range = span!(
                cuda,
                Op::PerLayerInputs,
                Cost::traffic(n * dims.ple_total() * 4 * 4),
                "per_layer_inputs [{n} rows]"
            );
            load_per_layer_inputs_batch(&gemm, batch, per_layer, tokens, eps)?;
        }

        let mut pending_wb = false;
        let mut attn_norm_done = false;
        let mut sc_slot = 0usize;
        let mut dn_slot = 0usize;
        let mut mamba_slot = 0usize;
        let mut ngram_slot = 0usize;
        for index in 0..owned_end {
            let _layer = nvtx_range!("L{index} layer [{n} rows]");
            if !attn_norm_done {
                let layer = &mut layers[index];
                match &layer.residual {
                    DeviceResidual::Single { attn_norm, .. } => {
                        let q_ready = hidden <= FUSED_NORM_MAX_WIDTH
                            && first_attn_weight(layer).is_some_and(|w| {
                                prefill_quant_ready(&gemm, w, &batch.gemm, n, hidden)
                            });
                        let _range = span!(
                            cuda,
                            Op::RmsNorm,
                            if q_ready {
                                cost::rmsnorm(n, hidden).plus(Cost::quantize_activations(n, hidden))
                            } else {
                                cost::rmsnorm(n, hidden)
                            },
                            "L{index} attn_norm [{n}x{hidden}]"
                        );
                        if hidden <= FUSED_NORM_MAX_WIDTH {
                            ResidualRmsNorm {
                                x: &mut batch.x,
                                branch: None,
                                post_weight: None,
                                scale: 1.0,
                                norm_weight: attn_norm,
                                out: &mut batch.normed,
                                quant: q_ready.then_some(QuantTarget {
                                    xq: &mut batch.gemm.xq,
                                    xs: &mut batch.gemm.xsc,
                                    cols: hidden,
                                }),
                                eps,
                                n: hidden,
                                round_x: false,
                                round_norm: false,
                            }
                            .run_rows(cuda, n)?;
                            if q_ready {
                                batch.gemm.reuse.held =
                                    Some((batch.normed.address(), n, hidden, false));
                                batch.gemm.reuse.requested = true;
                            }
                        } else {
                            rmsnorm_rows(
                                cuda,
                                &mut batch.normed,
                                &batch.x,
                                attn_norm,
                                eps,
                                hidden,
                                n,
                            )?;
                        }
                    }
                    DeviceResidual::Streams { attn, .. } => {
                        let _range = span!(
                            cuda,
                            Op::RmsNorm,
                            cost::rmsnorm(n, hidden),
                            "L{index} attn_norm [{n}x{hidden}]"
                        );
                        let bs = batch
                            .streams
                            .as_mut()
                            .ok_or_else(|| shape("streams", "missing batch stream scratch"))?;
                        if let Some(ngram) = &mut layer.ngram_embed
                            && let BatchInput::Tokens { tokens, .. } = input
                        {
                            if std::mem::take(&mut pending_wb) {
                                stream_write_back_rows(
                                    cuda,
                                    &mut bs.state,
                                    &batch.down,
                                    &bs.inject,
                                    hidden,
                                    dims.streams,
                                    n,
                                )?;
                            }
                            if let CudaBatchTarget::Decode { seqs } = &mut target {
                                let ptrs_buf = batch.ngram_ptrs.as_ref().ok_or_else(|| {
                                    shape("step_batch", "n-gram decode without state pointer table")
                                })?;
                                let ptrs_view = ptrs_buf.view(ngram_slot * n, n)?;
                                run_ngram_embed_batch_decode(
                                    &gemm,
                                    &mut batch.gemm,
                                    ngram,
                                    bs,
                                    tokens,
                                    seqs,
                                    index,
                                    &ptrs_view,
                                    hidden,
                                    eps,
                                )?;
                            } else {
                                let ngram_rb = hybrid_rollback
                                    .as_mut()
                                    .filter(|hr| hr.armed)
                                    .and_then(|hr| hr.ngram.get_mut(ngram_slot));
                                run_ngram_embed_batch(
                                    &gemm,
                                    &mut batch.gemm,
                                    ngram,
                                    bs,
                                    tokens,
                                    hidden,
                                    eps,
                                    ngram_rb,
                                )?;
                            }
                            ngram_slot += 1;
                        }
                        mix_read_batch_maybe_wb(
                            &gemm,
                            &mut batch.gemm,
                            attn,
                            bs,
                            &mut batch.normed,
                            hidden,
                            eps,
                            n,
                            std::mem::take(&mut pending_wb).then_some(&batch.down),
                        )?;
                    }
                }
            }
            attn_norm_done = false;
            {
                let layer = &mut layers[index];
                let has_mamba = layer.mamba.is_some();
                let mamba_only = has_mamba && layer.attention.is_none();
                if let Some(m) = &mut layer.mamba {
                    let _range = span!(
                        cuda,
                        Op::Recurrent,
                        Cost::traffic(0),
                        "L{index} mamba [{n} rows]"
                    );
                    run_mamba_batch(
                        &gemm,
                        batch,
                        m,
                        mamba_slot,
                        *mamba_cfg,
                        eps,
                        target.reborrow(),
                    )?;
                    mamba_slot += 1;
                    batch.gemm.reuse.held = None;
                    batch.gemm.reuse.requested = false;
                }
                if mamba_cfg.has_attn_in_scale() && !mamba_only {
                    scale_f32_in_place_n(
                        cuda,
                        &mut batch.normed,
                        mamba_cfg.attn_in_scale,
                        n * hidden,
                    )?;
                    batch.gemm.reuse.held = None;
                    batch.gemm.reuse.requested = false;
                }
                if let (Some(slot), Some(cap)) = (sidecar_slot, sidecar_capture.as_mut()) {
                    cap.capture_aux_and_gdn(cuda, slot, index, &batch.normed, n, hidden)?;
                }
                if mamba_only {
                    let mamba_out = &batch
                        .mamba
                        .as_ref()
                        .ok_or_else(|| shape("prefill", "Mamba layer without Mamba scratch"))?
                        .out;
                    copy_d2d(cuda, &batch.proj, 0, mamba_out, 0, n * hidden)?;
                } else if let Some(conv) = &mut layer.short_conv {
                    let _range = span!(
                        cuda,
                        Op::Recurrent,
                        Cost::traffic(0),
                        "L{index} shortconv [{n} rows]"
                    );
                    run_shortconv_batch(&gemm, batch, conv, sc_slot, target.reborrow())?;
                    sc_slot += 1;
                } else if let Some(dn) = &mut layer.delta_net {
                    let _range = span!(
                        cuda,
                        Op::Recurrent,
                        Cost::traffic(0),
                        "L{index} delta_net [{n} rows]"
                    );
                    let dn_rb = hybrid_rollback
                        .as_mut()
                        .filter(|hr| hr.armed)
                        .and_then(|hr| hr.delta_net.get_mut(dn_slot));
                    run_delta_net_batch(&gemm, batch, dn, dn_slot, eps, target.reborrow(), dn_rb)?;
                    dn_slot += 1;
                } else {
                    let attention = layer.attention.as_ref().ok_or_else(|| {
                        shape("prefill", format!("layer {index}: no attention block"))
                    })?;
                    let kv_idx = if attention.owns_kv {
                        index
                    } else {
                        attention.kv_source
                    };
                    let cache = kv[kv_idx]
                        .as_mut()
                        .ok_or_else(|| shape("prefill", format!("layer {index}: no KV cache")))?;
                    run_attention_batch(
                        &gemm,
                        batch,
                        scratch,
                        attention,
                        cache,
                        specache.as_deref_mut(),
                        target.reborrow(),
                        AttentionArgs {
                            layer: index,
                            start_pos,
                            rope_delta,
                            mrope,
                            eps,
                            softcap: *attn_logit_softcap,
                            n_head: attention.head_count,
                            untiled: *untiled_prefill_attention,
                            ranges,
                            qsa_rollback: hybrid_rollback
                                .as_mut()
                                .filter(|hr| hr.armed)
                                .and_then(|hr| hr.qsa.iter_mut().find(|rb| rb.layer == index)),
                            sidecar_taps: sidecar_capture.as_mut().zip(sidecar_slot),
                            step_meta: Some(step_meta),
                        },
                    )?;
                }
                if mamba_cfg.has_attn_out_scale() && !mamba_only {
                    scale_f32_in_place_n(
                        cuda,
                        &mut batch.proj,
                        mamba_cfg.attn_out_scale,
                        n * hidden,
                    )?;
                }
                if has_mamba && !mamba_only {
                    let mamba_out = &batch
                        .mamba
                        .as_ref()
                        .ok_or_else(|| shape("prefill", "Mamba layer without Mamba scratch"))?
                        .out;
                    add_vectors_n(cuda, &mut batch.proj, mamba_out, n * hidden)?;
                }
            }

            {
                let layer = &layers[index];
                match &layer.residual {
                    DeviceResidual::Single { ffn_norm, .. } if hidden <= FUSED_NORM_MAX_WIDTH => {
                        let q_ready = first_ffn_weight(layer)
                            .is_some_and(|w| prefill_quant_ready(&gemm, w, &batch.gemm, n, hidden));
                        let _range = span!(
                            cuda,
                            Op::ResidualNorm,
                            cost::residual_norm_rows(
                                n,
                                hidden,
                                layer.post_attn_norm.is_some(),
                                q_ready.then_some(hidden)
                            ),
                            "L{index} attn_res+ffn_norm [{n}x{hidden}]"
                        );
                        ResidualRmsNorm {
                            x: &mut batch.x,
                            branch: Some(&batch.proj),
                            post_weight: layer.post_attn_norm.as_ref(),
                            scale: *residual_scale,
                            norm_weight: ffn_norm,
                            out: &mut batch.normed,
                            quant: q_ready.then_some(QuantTarget {
                                xq: &mut batch.gemm.xq,
                                xs: &mut batch.gemm.xsc,
                                cols: hidden,
                            }),
                            eps,
                            n: hidden,
                            round_x: layer.round_bf16,
                            round_norm: layer.round_bf16,
                        }
                        .run_rows_with_post_eps(cuda, n, post_eps)?;
                        if q_ready {
                            batch.gemm.reuse.held =
                                Some((batch.normed.address(), n, hidden, false));
                            batch.gemm.reuse.requested = true;
                        }
                    }
                    DeviceResidual::Single { ffn_norm, .. } => {
                        let range = span!(
                            cuda,
                            Op::Residual,
                            cost::residual(n * hidden, layer.post_attn_norm.is_some()),
                            "L{index} attn_residual [{n}x{hidden}]"
                        );
                        if let Some(post) = &layer.post_attn_norm {
                            rmsnorm_rows(
                                cuda,
                                &mut batch.branch,
                                &batch.proj,
                                post,
                                post_eps,
                                hidden,
                                n,
                            )?;
                            residual_add(cuda, &mut batch.x, &batch.branch, *residual_scale)?;
                        } else {
                            residual_add(cuda, &mut batch.x, &batch.proj, *residual_scale)?;
                        }
                        if layer.round_bf16 {
                            round_bf16_n(cuda, &mut batch.x, n * hidden)?;
                        }
                        drop(range);

                        let _range = span!(
                            cuda,
                            Op::RmsNorm,
                            cost::rmsnorm(n, hidden),
                            "L{index} ffn_norm [{n}x{hidden}]"
                        );
                        rmsnorm_rows(cuda, &mut batch.normed, &batch.x, ffn_norm, eps, hidden, n)?;
                        if layer.round_bf16 {
                            round_bf16_n(cuda, &mut batch.normed, n * hidden)?;
                        }
                    }
                    DeviceResidual::Streams { ffn, .. } => {
                        pending_wb = true;
                        let _range = span!(
                            cuda,
                            Op::RmsNorm,
                            cost::rmsnorm(n, hidden),
                            "L{index} ffn_norm [{n}x{hidden}]"
                        );
                        let bs = batch
                            .streams
                            .as_mut()
                            .ok_or_else(|| shape("streams", "missing batch stream scratch"))?;
                        mix_read_batch_maybe_wb(
                            &gemm,
                            &mut batch.gemm,
                            ffn,
                            bs,
                            &mut batch.normed,
                            hidden,
                            eps,
                            n,
                            std::mem::take(&mut pending_wb).then_some(&batch.proj),
                        )?;
                    }
                }
            }
            let verify_graphs = if use_batch_graphs && n <= crate::moe::SMALL_BATCH_DIRECT_MAX {
                Some(&mut *graphs)
            } else {
                None
            };
            run_ffn_batch(
                &gemm,
                batch,
                scratch,
                &mut layers[index],
                index,
                hidden,
                *int8_decode,
                stream_experts,
                verify_graphs,
            )?;
            let next_single = if index + 1 < owned_end {
                match &layers[index + 1].residual {
                    DeviceResidual::Single { attn_norm, .. } => {
                        Some((attn_norm, &layers[index + 1]))
                    }
                    DeviceResidual::Streams { .. } => None,
                }
            } else {
                None
            };
            let needs_hidden_tap = sidecar_slot.is_some()
                && sidecar_capture
                    .as_ref()
                    .is_some_and(|c| c.tap_spec.hidden_layers.contains(&index));
            let layer = &layers[index];
            match &layer.residual {
                DeviceResidual::Single { .. } => {
                    if !layer.round_bf16
                        && !needs_hidden_tap
                        && hidden <= FUSED_NORM_MAX_WIDTH
                        && let Some((next_attn_norm, next_layer)) = next_single
                    {
                        let q_ready = first_attn_weight(next_layer)
                            .is_some_and(|w| prefill_quant_ready(&gemm, w, &batch.gemm, n, hidden));
                        let _range = span!(
                            cuda,
                            Op::ResidualNorm,
                            cost::residual_norm_rows(
                                n,
                                hidden,
                                layer.post_ffn_norm.is_some(),
                                q_ready.then_some(hidden)
                            ),
                            "L{index} ffn_res+L{} attn_norm [{n}x{hidden}]",
                            index + 1
                        );
                        ResidualRmsNorm {
                            x: &mut batch.x,
                            branch: Some(&batch.down),
                            post_weight: layer.post_ffn_norm.as_ref(),
                            scale: *residual_scale,
                            norm_weight: next_attn_norm,
                            out: &mut batch.normed,
                            quant: q_ready.then_some(QuantTarget {
                                xq: &mut batch.gemm.xq,
                                xs: &mut batch.gemm.xsc,
                                cols: hidden,
                            }),
                            eps,
                            n: hidden,
                            round_x: false,
                            round_norm: false,
                        }
                        .run_rows_with_post_eps(cuda, n, post_eps)?;
                        if q_ready {
                            batch.gemm.reuse.held =
                                Some((batch.normed.address(), n, hidden, false));
                            batch.gemm.reuse.requested = true;
                        }
                        attn_norm_done = true;
                    } else {
                        let _range = span!(
                            cuda,
                            Op::Residual,
                            cost::residual(n * hidden, layer.post_ffn_norm.is_some()),
                            "L{index} ffn_residual [{n}x{hidden}]"
                        );
                        if layer.round_bf16 {
                            finish_rounded_layer(
                                &gemm,
                                batch,
                                layer,
                                per_layer.as_ref(),
                                index,
                                eps,
                                post_eps,
                            )?;
                        } else if let Some(post) = &layer.post_ffn_norm {
                            rmsnorm_rows(
                                cuda,
                                &mut batch.branch,
                                &batch.down,
                                post,
                                post_eps,
                                hidden,
                                n,
                            )?;
                            residual_add(cuda, &mut batch.x, &batch.branch, *residual_scale)?;
                        } else {
                            residual_add(cuda, &mut batch.x, &batch.down, *residual_scale)?;
                        }
                    }
                }
                DeviceResidual::Streams { .. } => {
                    pending_wb = true;
                }
            }
            if let (Some(slot), Some(cap)) = (sidecar_slot, sidecar_capture.as_mut())
                && cap.tap_spec.hidden_layers.contains(&index)
                && let Some(bufs) = cap.slot_buffers_mut(slot)
            {
                if matches!(&layers[index].residual, DeviceResidual::Streams { .. }) {
                    if std::mem::take(&mut pending_wb) {
                        let bs = batch
                            .streams
                            .as_mut()
                            .ok_or_else(|| shape("streams", "missing batch stream scratch"))?;
                        stream_write_back_rows(
                            cuda,
                            &mut bs.state,
                            &batch.down,
                            &bs.inject,
                            hidden,
                            dims.streams,
                            n,
                        )?;
                    }
                    let bs = batch
                        .streams
                        .as_ref()
                        .ok_or_else(|| shape("streams", "missing batch stream scratch"))?;
                    bufs.record_hidden(cuda, index, &bs.state, n, hidden, dims.streams * hidden)?;
                } else {
                    bufs.record_hidden(cuda, index, &batch.x, n, hidden, hidden)?;
                }
            }
        }
        if pending_wb {
            let bs = batch
                .streams
                .as_mut()
                .ok_or_else(|| shape("streams", "missing batch stream scratch"))?;
            stream_write_back_rows(
                cuda,
                &mut bs.state,
                &batch.down,
                &bs.inject,
                hidden,
                dims.streams,
                n,
            )?;
        }
        Ok(())
    }

    fn decode_head_prepare_all(
        &mut self,
        batch: &mut Batch,
    ) -> Result<(usize, usize, usize), DeviceError> {
        let n = batch.n;
        let keep_vocab = self.output_vocab_len();
        let vocab_padded = self.output.rows;
        let hidden = self.dims.hidden;
        let eps = self.rms_epsilon;
        let gemm = Gemm::new(&self.cuda, &self.blas, self.mma_terms);
        match &self.head_input {
            DeviceHeadInput::Norm(output_norm) => rmsnorm_rows(
                &self.cuda,
                &mut batch.normed,
                &batch.x,
                output_norm,
                eps,
                hidden,
                n,
            )?,
            DeviceHeadInput::Streams(mixer) => {
                let Batch {
                    gemm: gemm_scratch,
                    streams,
                    normed,
                    ..
                } = batch;
                let bs = streams
                    .as_mut()
                    .ok_or_else(|| shape("streams", "missing batch stream scratch"))?;
                mix_read_batch_maybe_wb(
                    &gemm,
                    gemm_scratch,
                    mixer,
                    bs,
                    normed,
                    hidden,
                    eps,
                    n,
                    None,
                )?;
            }
        }
        Ok((n, keep_vocab, vocab_padded))
    }

    fn decode_head_project_all(
        &mut self,
        batch: &mut Batch,
        logits_buf: &mut DeviceBuffer,
    ) -> Result<(usize, usize, usize), DeviceError> {
        let (n, keep_vocab, vocab_padded) = self.decode_head_prepare_all(batch)?;
        let gemm = Gemm::new(&self.cuda, &self.blas, self.mma_terms);
        gemm.project(
            Op::LmHead,
            &mut batch.gemm,
            &self.output,
            &batch.normed,
            logits_buf,
            n,
        )?;
        let total = n * vocab_padded;
        if self.lm_head_multiplier != 0.0 && self.lm_head_multiplier != 1.0 {
            scale_f32_in_place_n(&self.cuda, logits_buf, self.lm_head_multiplier, total)?;
        }
        if self.final_logit_softcap > 0.0 {
            logit_softcap(&self.cuda, logits_buf, self.final_logit_softcap)?;
        }
        Ok((n, keep_vocab, vocab_padded))
    }

    /// Output head over all active rows for continuous batching and verification.
    fn decode_head_all(
        &mut self,
        cache: &mut DecodeBatchCache,
    ) -> Result<Vec<Vec<f32>>, DeviceError> {
        let (n, keep_vocab, vocab_padded) =
            self.decode_head_project_all(&mut cache.batch, &mut cache.logits)?;
        if n == 0 {
            return Ok(Vec::new());
        }
        // Keep the padding between rows for a single download, but skip the
        // final row's padding and any unused rows in the cached buffers.
        let len = (n - 1) * vocab_padded + keep_vocab;
        if cache.host_logits.len() < len {
            cache.host_logits.resize(len, 0.0);
        }
        let host = &mut cache.host_logits[..len];
        cache.logits.download_f32_prefix(&self.cuda, host)?;
        Ok(host
            .chunks(vocab_padded)
            .map(|row| row[..keep_vocab].to_vec())
            .collect())
    }

    /// Output head argmax over all `batch.n` rows, downloading only `n` token IDs.
    fn decode_head_all_argmax(
        &mut self,
        batch: &mut Batch,
        logits_buf: &mut DeviceBuffer,
        out_idx: &mut DeviceBuffer,
    ) -> Result<Vec<i32>, DeviceError> {
        if batch.n <= 4 && self.int8_decode == Int8Decode::Fast && self.lm_head_screen.is_some() {
            let (n, keep_vocab, _) = self.decode_head_prepare_all(batch)?;
            let hidden = self.dims.hidden;
            let DeviceModel {
                cuda,
                blas,
                scratch,
                output,
                lm_head_screen,
                lm_head_multiplier,
                final_logit_softcap,
                int8_decode,
                ..
            } = self;
            let screen = lm_head_screen.as_ref().expect("checked above");
            for r in 0..n {
                super::looped::copy_d2d(cuda, &scratch.norm, 0, &batch.normed, r * hidden, hidden)?;
                let screened = super::run_lm_head(
                    cuda,
                    blas,
                    *int8_decode,
                    output,
                    Some((screen, false)),
                    scratch,
                    None,
                    *lm_head_multiplier,
                    *final_logit_softcap,
                )?;
                if !screened {
                    crate::argmax_into_n(
                        cuda,
                        &scratch.logits,
                        keep_vocab,
                        &mut scratch.argmax_idx,
                    )?;
                }
                super::looped::copy_d2d(cuda, out_idx, r, &scratch.argmax_idx, 0, 1)?;
            }
            let mut host = vec![0i32; n];
            out_idx.download_i32_prefix(cuda, &mut host)?;
            return Ok(host);
        }
        let (n, keep_vocab, vocab_padded) = self.decode_head_project_all(batch, logits_buf)?;
        crate::argmax_rows_into(&self.cuda, logits_buf, n, keep_vocab, vocab_padded, out_idx)?;
        let mut host = vec![0i32; n];
        out_idx.download_i32_prefix(&self.cuda, &mut host)?;
        Ok(host)
    }

    /// Output head over the last row of the batch, then the position advance.
    fn prefill_head(&mut self, batch: &mut Batch) -> Result<Vec<f32>, DeviceError> {
        let n = batch.n;
        let keep_vocab = self.output_vocab_len();
        let DeviceModel {
            blas,
            cuda,
            scratch,
            output,
            head_input,
            dims,
            rms_epsilon,
            lm_head_multiplier,
            final_logit_softcap,
            int8_decode,
            pos,
            ..
        } = self;
        let hidden = dims.hidden;
        let eps = *rms_epsilon;
        let range = span!(
            cuda,
            Op::RmsNorm,
            cost::rmsnorm(1, hidden),
            "output_norm [1x{hidden}]"
        );
        let lm_ready = match head_input {
            DeviceHeadInput::Norm(output_norm) => {
                batch.last.copy_device_range(
                    cuda,
                    &batch.last,
                    0,
                    &batch.x,
                    (n - 1) * hidden,
                    hidden,
                )?;
                rmsnorm(cuda, &mut scratch.norm, &batch.last, output_norm, eps)?;
                None
            }
            DeviceHeadInput::Streams(head_mixer) => {
                let width = head_mixer.streams * hidden;
                let bs = batch
                    .streams
                    .as_ref()
                    .ok_or_else(|| shape("streams", "missing batch stream scratch"))?;
                let ss = scratch
                    .streams
                    .as_mut()
                    .ok_or_else(|| shape("streams", "missing stream scratch"))?;
                ss.state.copy_device_range(
                    cuda,
                    &ss.state,
                    0,
                    &bs.state,
                    (n - 1) * width,
                    width,
                )?;
                super::streams::mix_read(
                    cuda,
                    blas,
                    head_mixer,
                    ss,
                    &mut scratch.norm,
                    hidden,
                    eps,
                    *int8_decode,
                    &mut scratch.bf16_act,
                    &mut scratch.x_quant,
                    &mut scratch.x_scale,
                    lm_head_quantised_width(output, *int8_decode),
                )?
            }
        };
        drop(range);
        let _range = span!(
            cuda,
            Op::LmHead,
            cost::matvec(output),
            "lm_head [1x{hidden}->{}]",
            output.rows
        );
        matvec_selected_ready(
            cuda,
            blas,
            *int8_decode,
            output,
            &mut scratch.logits,
            &scratch.norm,
            &mut scratch.bf16_act,
            &mut scratch.x_quant,
            &mut scratch.x_scale,
            lm_ready,
        )?;
        let scale = branch_scale(*lm_head_multiplier);
        if scale != 1.0 {
            scale_f32_in_place(cuda, &mut scratch.logits, scale)?;
        }
        if *final_logit_softcap > 0.0 {
            logit_softcap(cuda, &mut scratch.logits, *final_logit_softcap)?;
        }
        scratch.logits.download(cuda, &mut scratch.host_logits)?;
        *pos += n;
        Ok(scratch.host_logits[..keep_vocab].to_vec())
    }
}

/// `model.layers.17.mlp.up_proj.weight` as `L17 mlp.up_proj`, for range labels.
fn range_name(weight: &str) -> String {
    let short = weight.strip_suffix(".weight").unwrap_or(weight);
    match short
        .strip_prefix("model.layers.")
        .and_then(|rest| rest.split_once('.'))
    {
        Some((layer, op)) => format!("L{layer} {op}"),
        None => short.to_string(),
    }
}

/// `x += branch * scale`, with the reference's single-launch scaled add when the
/// model has a residual multiplier.
fn residual_add(
    cuda: &Cuda,
    x: &mut DeviceBuffer,
    branch: &DeviceBuffer,
    scale: f32,
) -> Result<(), CudaError> {
    if scale == 1.0 {
        add_vectors(cuda, x, branch)
    } else {
        scale_add(cuda, x, branch, scale)
    }
}

// ---------------------------------------------------------------------------
// Scratch
// ---------------------------------------------------------------------------

/// Quantized-activation and BF16 staging for the batched projections.
pub(super) struct GemmScratch {
    /// BF16 copies of an f32 activation, sized for the widest input the batch uses.
    pub(super) bf16: Vec<DeviceBuffer>,
    pub(super) xq: DeviceBuffer,
    pub(super) xsc: DeviceBuffer,
    pub(super) xq2: DeviceBuffer,
    pub(super) xsc2: DeviceBuffer,
    pub(super) reuse: QuantReuse,
}

/// Which input the quantised-activation and BF16 staging buffers currently hold,
/// so that the next projection of the same input can skip preparing it again.
#[derive(Default)]
pub(super) struct QuantReuse {
    /// Device address, rows, columns, and RHT-64 flag of the input the quantised buffers hold.
    pub(super) held: Option<(usize, usize, usize, bool)>,
    /// Staging address, input address, rows, and columns of the input the BF16 buffer holds.
    held_bf16: Option<(usize, usize, usize, usize)>,
    /// Set by `Gemm::project_again` or `Gemm::arm_prequantised` for the next
    /// projection only.
    requested: bool,
}

/// Short-conv staging, present when the model has a recurrent layer.
struct ConvScratch {
    proj: DeviceBuffer,
    bx: DeviceBuffer,
    out: DeviceBuffer,
    state: DeviceBuffer,
    /// Per-layer device table of `n` sequence state pointers for `step_batch`.
    state_ptrs: Option<DeviceBuffer>,
}

/// DeltaNet batched staging, present when the model has a DeltaNet layer.
struct DeltaBatchScratch {
    qkv: DeviceBuffer,
    conv: DeviceBuffer,
    v: DeviceBuffer,
    a: DeviceBuffer,
    b: DeviceBuffer,
    z: DeviceBuffer,
    out: DeviceBuffer,
    /// Per-layer device tables of `n` sequence conv/recurrent state pointers
    /// for `step_batch`.
    conv_state_ptrs: Option<DeviceBuffer>,
    rec_state_ptrs: Option<DeviceBuffer>,
}

/// Mamba batched staging, present when the model has a Mamba layer.
struct MambaBatchScratch {
    input: DeviceBuffer,
    proj: DeviceBuffer,
    xbc: DeviceBuffer,
    z: DeviceBuffer,
    dt: DeviceBuffer,
    y: DeviceBuffer,
    y_gated: DeviceBuffer,
    out: DeviceBuffer,
    conv_state_ptrs: Option<DeviceBuffer>,
    ssm_state_ptrs: Option<DeviceBuffer>,
}

/// Gemma 4 per-layer input staging, present when the model has them.
struct PleBatchScratch {
    /// `[n, layers * width]`: the per-layer inputs, token-major.
    input: DeviceBuffer,
    /// The projection of the embeddings, then reused for nothing else.
    proj: DeviceBuffer,
    /// The per-layer token embeddings.
    tok: DeviceBuffer,
    /// One layer's `[n, width]` band of `input`.
    slice: DeviceBuffer,
}

/// QSA indexer batched staging, present when any attention layer carries an indexer.
struct QsaBatchScratch {
    qk: DeviceBuffer,
    q_normed: DeviceBuffer,
    keys: DeviceBuffer,
    selected: DeviceBuffer,
}

/// Every `[n, ...]` device buffer one batched prefill uses.
/// What [`DeviceModel::commit_block`] needs to keep a prefix of a verify
/// block.
pub(super) struct VerifyBlock {
    start: usize,
    tokens: Vec<u32>,
    /// Recurrent and ring-KV state before the block, taken only when moving
    /// the position back would leave that state wrong and the device
    /// rollback cannot cover it.
    before: Option<super::state::DeviceCheckpoint>,
    /// The short-conv layers recorded the block and the ring rows it
    /// overwrote were saved, all on the device.
    device_rollback: bool,
    /// Recurrent, ngram, and QSA-tail state was saved via async D2D copies in
    /// `self.verify_device_state`.
    device_state_checkpoint: bool,
    /// Rollback mechanism armed for DeltaNet/n-gram/QSA layers, if any.
    hybrid_mode: Option<HybridRollbackKind>,
    /// True when verification ran through `DeviceLooped` instead of `Batch`.
    looped_verify: bool,
}

/// Metadata retained after [`DeviceModel::commit_block`] so `SpeculativeDraft::truncate`
/// can rewind a hybrid target to an exact mid-block stop position.
pub(super) struct SidecarCommitRollback {
    pub(super) start: usize,
    pub(super) end: usize,
    pub(super) tokens: Vec<u32>,
    pub(super) has_vds: bool,
    pub(super) host_ckpt: Option<super::state::DeviceCheckpoint>,
}

/// The rows of one ring-KV layer a verify block overwrote, one buffer per
/// storage buffer (K and V, plus their scales for Q8), row `i` holding the
/// slot block row `i` was written to.
pub(super) struct RingRows {
    pub(super) layer: usize,
    pub(super) visit: usize,
    pub(super) cap: usize,
    pub(super) saved: Vec<DeviceBuffer>,
}

pub(super) fn save_cache_ring_rows(
    cuda: &Cuda,
    saved: &mut Vec<RingRows>,
    layer: usize,
    visit: usize,
    cache: &DeviceKv,
    start: usize,
    n: usize,
) -> Result<(), DeviceError> {
    if n > cache.cache_len {
        return Err(unsupported(format!(
            "layer {layer}: verify block length {n} exceeds ring cache length {}",
            cache.cache_len
        )));
    }
    let buffers = kv_buffers(&cache.storage);
    let fits = |rows: &RingRows| {
        rows.cap >= n
            && rows.saved.iter().zip(&buffers).all(|(s, b)| {
                s.dtype() == b.dtype() && s.len() == b.len() / cache.cache_len * rows.cap
            })
    };
    let at = match saved
        .iter()
        .position(|r| r.layer == layer && r.visit == visit)
    {
        Some(at) if fits(&saved[at]) => at,
        found => {
            let cap = n.next_power_of_two().max(4).min(cache.cache_len);
            let rows = RingRows {
                layer,
                visit,
                cap,
                saved: buffers
                    .iter()
                    .map(|b| cuda.alloc_typed(b.dtype(), b.len() / cache.cache_len * cap))
                    .collect::<Result<_, _>>()?,
            };
            match found {
                Some(at) => {
                    saved[at] = rows;
                    at
                }
                None => {
                    saved.push(rows);
                    saved.len() - 1
                }
            }
        }
    };
    for (buf, dst) in buffers.iter().zip(&saved[at].saved) {
        let row = buf.len() / cache.cache_len;
        for (slot, from, len) in ring_runs(start, n, cache.cache_len) {
            if len > 0 {
                copy_d2d(cuda, dst, from * row, buf, slot * row, len * row)?;
            }
        }
    }
    Ok(())
}

pub(super) fn restore_cache_ring_rows(
    cuda: &Cuda,
    cache: &DeviceKv,
    rows: &RingRows,
    start: usize,
    keep: usize,
    len: usize,
) -> Result<(), DeviceError> {
    for (buf, src) in kv_buffers(&cache.storage).into_iter().zip(&rows.saved) {
        let row = buf.len() / cache.cache_len;
        for (slot, from, n) in ring_runs(start + keep, len - keep, cache.cache_len) {
            if n > 0 {
                copy_d2d(cuda, buf, slot * row, src, (keep + from) * row, n * row)?;
            }
        }
    }
    Ok(())
}

/// Every device buffer of a KV cache, each `cache_len` rows long.
fn kv_buffers(storage: &DeviceKvStorage) -> Vec<&DeviceBuffer> {
    match storage {
        DeviceKvStorage::F16 { k, v } => vec![k, v],
        DeviceKvStorage::Q8 {
            k,
            k_scales,
            v,
            v_scales,
            ..
        }
        | DeviceKvStorage::Fp4 {
            k,
            k_scales,
            v,
            v_scales,
            ..
        } => vec![k, k_scales, v, v_scales],
        DeviceKvStorage::Specache(_) => Vec::new(),
    }
}

/// The ring slots of positions `start..start + n` as at most two runs of
/// `(slot, row, len)`, `row` counting from `start`. Needs `n <= cache_len`.
fn ring_runs(start: usize, n: usize, cache_len: usize) -> [(usize, usize, usize); 2] {
    let slot = start % cache_len;
    let first = n.min(cache_len - slot);
    [(slot, 0, first), (0, first, n - first)]
}

pub(super) struct DecodeBatchCache {
    cap: usize,
    batch: Batch,
    logits: DeviceBuffer,
    argmax: DeviceBuffer,
    /// Grows only when the caller requests logits rather than device argmax.
    host_logits: Vec<f32>,
}

enum BatchInput<'a> {
    Tokens {
        tokens: &'a [u32],
        embeds: Option<&'a [Option<Vec<f32>>]>,
    },
    /// Continuous rows (`rows * hidden` f32) already staged in `batch.x`.
    Staged { rows: usize },
}

impl BatchInput<'_> {
    fn len(&self) -> usize {
        match self {
            Self::Tokens { tokens, .. } => tokens.len(),
            Self::Staged { rows } => *rows,
        }
    }
}

enum CudaBatchTarget<'a, 'b> {
    Prefill {
        start_pos: usize,
    },
    Decode {
        seqs: &'a mut [&'b mut DeviceSequenceState],
    },
    BidirectionalBlock {
        prefix_len: usize,
        pos_start: usize,
        block_len: usize,
        guided: bool,
        use_dev_pos: bool,
    },
    CommitAndBidirectionalBlock {
        commit_len: usize,
        pos_start: usize,
        block_len: usize,
        guided: bool,
    },
}

impl<'b> CudaBatchTarget<'_, 'b> {
    fn reborrow(&mut self) -> CudaBatchTarget<'_, 'b> {
        match self {
            Self::Prefill { start_pos } => CudaBatchTarget::Prefill {
                start_pos: *start_pos,
            },
            Self::Decode { seqs } => CudaBatchTarget::Decode { seqs },
            Self::BidirectionalBlock {
                prefix_len,
                pos_start,
                block_len,
                guided,
                use_dev_pos,
            } => CudaBatchTarget::BidirectionalBlock {
                prefix_len: *prefix_len,
                pos_start: *pos_start,
                block_len: *block_len,
                guided: *guided,
                use_dev_pos: *use_dev_pos,
            },
            Self::CommitAndBidirectionalBlock {
                commit_len,
                pos_start,
                block_len,
                guided,
            } => CudaBatchTarget::CommitAndBidirectionalBlock {
                commit_len: *commit_len,
                pos_start: *pos_start,
                block_len: *block_len,
                guided: *guided,
            },
        }
    }
}

/// Embeddings gathered on the host and uploaded to `batch.x[0..tokens.len()*hidden]`.
/// An embedding norm runs on the device after upload and before the scales,
/// matching the CPU path order.
#[allow(clippy::too_many_arguments)]
fn upload_token_embeddings(
    cuda: &Cuda,
    embedding: &mantle_engine::runtime::Weight,
    device_norm: Option<&DeviceBuffer>,
    tokens: &[u32],
    embeds: Option<&[Option<Vec<f32>>]>,
    batch: &mut Batch,
    eps: f32,
    hidden: usize,
    embedding_multiplier: f32,
    mu_p_scale: f32,
) -> Result<(), DeviceError> {
    let n = tokens.len();
    if device_norm.is_some() && embeds.is_some_and(|rows| rows.iter().any(Option::is_some)) {
        return Err(unsupported(
            "embedding norm with caller-supplied embedding rows",
        ));
    }
    let mut host = vec![0.0f32; n * hidden];
    let mut row = Vec::new();
    for (index, &token) in tokens.iter().enumerate() {
        if let Some(input_row) = embeds.and_then(|rows| rows[index].as_ref()) {
            row.clone_from(input_row);
        } else {
            host_embedding_row(embedding, token, &mut row)?;
        }
        if device_norm.is_some() {
            host[index * hidden..(index + 1) * hidden].copy_from_slice(&row);
            continue;
        }
        if embedding_multiplier != 0.0 && embedding_multiplier != 1.0 {
            for value in &mut row {
                *value *= embedding_multiplier;
            }
        }
        if mu_p_scale != 1.0 {
            for value in &mut row {
                *value *= mu_p_scale;
            }
        }
        host[index * hidden..(index + 1) * hidden].copy_from_slice(&row);
    }
    // Open the GPU span after host gathering so cold mmap page faults
    // on the embedding table are not billed to GPU embed time.
    let upload_bytes = std::mem::size_of_val(host.as_slice());
    let embed_range = span!(
        cuda,
        Op::Embed,
        Cost::traffic(upload_bytes),
        "embed [{n}x{hidden}]"
    );
    batch.x.upload_f32_at(cuda, 0, &host)?;
    if let Some(norm) = device_norm {
        rmsnorm_rows(cuda, &mut batch.normed, &batch.x, norm, eps, hidden, n)?;
        copy_d2d(cuda, &batch.x, 0, &batch.normed, 0, n * hidden)?;
        if embedding_multiplier != 0.0 && embedding_multiplier != 1.0 {
            scale_f32_in_place_n(cuda, &mut batch.x, embedding_multiplier, n * hidden)?;
        }
        if mu_p_scale != 1.0 {
            scale_f32_in_place_n(cuda, &mut batch.x, mu_p_scale, n * hidden)?;
        }
    }
    drop(embed_range);
    Ok(())
}

/// Runs `QkPrep` over a single half (or full block) at `pos` or `dev_step_meta`.
#[allow(clippy::too_many_arguments)]
fn run_qk_prep_block(
    cuda: &Cuda,
    attention: &DeviceAttention,
    q_in: &DeviceBuffer,
    q_out: &mut DeviceBuffer,
    k_in: &DeviceBuffer,
    k_out: &mut DeviceBuffer,
    n_head: usize,
    pos: usize,
    eps: f32,
    dev_step_meta: Option<&DeviceBuffer>,
    rows: usize,
) -> Result<(), CudaError> {
    let rope_half = if attention.apply_rope {
        attention.rope_half
    } else {
        0
    };
    let prep = QkPrep {
        q: QkSide {
            input: q_in,
            output: q_out,
            bias: attention.q_bias.as_ref(),
            norm_weight: attention.q_norm.as_ref(),
            heads: n_head,
        },
        k: Some(QkSide {
            input: k_in,
            output: k_out,
            bias: attention.k_bias.as_ref(),
            norm_weight: attention.k_norm.as_ref(),
            heads: attention.kv_heads,
        }),
        head_dim: attention.head_dim,
        rope_half,
        inv_freq: &attention.rope_inv_freq,
        pos,
        rope_scale: attention.rope_scale,
        eps,
    };
    if let Some(meta) = dev_step_meta {
        prep.run_rows_with_dev_pos(cuda, meta, rows)
    } else {
        prep.run_rows(cuda, rows)
    }
}

/// Builds a [`SigmaPrefixKv`] view over `cache.storage` when `prefix_len > 0`.
fn sigma_prefix_from_cache(
    cache: &DeviceKv,
    prefix_len: usize,
) -> Result<SigmaPrefixKv<'_>, DeviceError> {
    if prefix_len == 0 {
        return Ok(SigmaPrefixKv::None);
    }
    match &cache.storage {
        DeviceKvStorage::F16 { k, v } => Ok(SigmaPrefixKv::F16 {
            k,
            v,
            cache_len: cache.cache_len,
        }),
        DeviceKvStorage::Q8 {
            k,
            k_scales,
            v,
            v_scales,
            blocks_per_row,
        } => Ok(SigmaPrefixKv::Q8 {
            k,
            v,
            k_scales,
            v_scales,
            blocks_per_row: *blocks_per_row,
            cache_len: cache.cache_len,
        }),
        DeviceKvStorage::Fp4 { .. } => Err(unsupported(
            "sigma bidirectional block attention does not support FP4 KV cache",
        )),
        DeviceKvStorage::Specache(_) => Err(unsupported(
            "sigma bidirectional block attention does not support SpeCache",
        )),
    }
}

pub(super) struct Batch {
    pub(super) n: usize,
    /// Residual stream.
    pub(super) x: DeviceBuffer,
    pub(super) normed: DeviceBuffer,
    /// Attention or short-conv block output.
    pub(super) proj: DeviceBuffer,
    /// FFN down projection.
    down: DeviceBuffer,
    /// Output of a sandwich norm.
    branch: DeviceBuffer,
    q: DeviceBuffer,
    q_fused: Option<DeviceBuffer>,
    q_normed: DeviceBuffer,
    attn: DeviceBuffer,
    gate: DeviceBuffer,
    k: DeviceBuffer,
    k_normed: DeviceBuffer,
    v: DeviceBuffer,
    /// The V head norm's output, present when a layer norms its values.
    v_normed: Option<DeviceBuffer>,
    up: DeviceBuffer,
    ffn_gate: DeviceBuffer,
    act: DeviceBuffer,
    /// The last residual row, for the output head.
    last: DeviceBuffer,
    conv: Option<ConvScratch>,
    delta: Option<DeltaBatchScratch>,
    mamba: Option<MambaBatchScratch>,
    ple: Option<PleBatchScratch>,
    streams: Option<StreamScratch>,
    /// Per-layer device table of `n` sequence n-gram conv state pointers for
    /// `step_batch`.
    ngram_ptrs: Option<DeviceBuffer>,
    qsa: Option<QsaBatchScratch>,
    /// Present when a q8 cache has a sliding-window layer, whose ring a long
    /// chunk can wrap.
    q8_ring: Option<Q8ChunkStaging>,
    /// Present when an fp4 cache has a sliding-window layer, whose ring a long
    /// chunk can wrap.
    fp4_ring: Option<Fp4ChunkStaging>,
    /// Online-softmax running max `[n * head_count]` for SpeCache tiled prefill.
    specache_row_max: Option<DeviceBuffer>,
    /// Online-softmax running sum `[n * head_count]` for SpeCache tiled prefill.
    specache_row_sum: Option<DeviceBuffer>,
    pub(super) gemm: GemmScratch,
    moe: MoeBatchScratch,
    host_dense_stream: HostDenseStreamState,
}

impl Batch {
    pub(super) fn new(
        cuda: &Cuda,
        model: &DeviceModel,
        n: usize,
        for_decode: bool,
    ) -> Result<Self, CudaError> {
        if model.inject_batch_alloc_failure {
            // A request no device can satisfy. It fails the way an oversized
            // batch scratch does, including the runtime error it leaves behind
            // for the next launch to inherit.
            cuda.alloc_u8(usize::MAX / 2)?;
        }
        let host_dense_stream_bytes =
            if !for_decode && n > HOST_DENSE_STREAM_MIN_N && host_dense_stream_enabled() {
                max_host_dense_matrix_bytes(&model.layers).saturating_mul(2)
            } else {
                0
            };
        let free_before_batch = if host_dense_stream_bytes > 0 {
            cuda.mem_info().map(|(free, _)| free).unwrap_or(0)
        } else {
            0
        };
        let dims = &model.dims;
        let hidden = dims.hidden;
        let stream_width = dims.streams * hidden;
        let widest = hidden
            .max(dims.max_ffn)
            .max(dims.max_q_dim)
            .max(dims.max_delta_value_dim)
            .max(stream_width)
            .max(dims.max_stream_rank)
            .max(dims.max_ngram_embed);
        let blocks = widest.div_ceil(32);
        let mut bf16_lens = vec![n * hidden, n * dims.max_q_dim, n * dims.max_ffn, hidden];
        for extra in [
            dims.max_delta_value_dim,
            stream_width,
            dims.max_stream_rank,
            dims.max_ngram_embed,
        ] {
            if extra > 0 {
                bf16_lens.push(n * extra);
            }
        }
        bf16_lens.sort_unstable();
        bf16_lens.dedup();
        let bf16 = bf16_lens
            .into_iter()
            .map(|len| cuda.alloc_bf16(len))
            .collect::<Result<Vec<_>, _>>()?;
        let sc_count = model
            .layers
            .iter()
            .filter(|layer| layer.short_conv.is_some())
            .count();
        let max_klen = model
            .layers
            .iter()
            .filter_map(|layer| layer.short_conv.as_ref())
            .map(|conv| conv.klen)
            .max();
        let conv = match max_klen {
            Some(klen) => Some(ConvScratch {
                proj: cuda.alloc_f32(n * 3 * hidden)?,
                bx: cuda.alloc_f32(n * hidden)?,
                out: cuda.alloc_f32(n * hidden)?,
                state: cuda.alloc_f32((klen.saturating_sub(1) * hidden).max(1))?,
                state_ptrs: if for_decode && sc_count > 0 {
                    Some(cuda.alloc_u64(n * sc_count)?)
                } else {
                    None
                },
            }),
            None => None,
        };
        let q_fused = if dims.max_fused_q_dim > 0 {
            Some(cuda.alloc_f32(n * dims.max_fused_q_dim)?)
        } else {
            None
        };
        let dn_count = model
            .layers
            .iter()
            .filter(|layer| layer.delta_net.is_some())
            .count();
        let delta = if dims.max_delta_conv_dim > 0 {
            Some(DeltaBatchScratch {
                qkv: cuda.alloc_f32(n * dims.max_delta_conv_dim)?,
                conv: cuda.alloc_f32(n * dims.max_delta_conv_dim)?,
                v: cuda.alloc_f32(n * dims.max_delta_value_dim)?,
                a: cuda.alloc_f32(n * dims.max_delta_value_heads)?,
                b: cuda.alloc_f32(n * dims.max_delta_value_heads)?,
                z: cuda.alloc_f32(n * dims.max_delta_value_dim)?,
                out: cuda.alloc_f32(n * dims.max_delta_value_dim)?,
                conv_state_ptrs: if for_decode && dn_count > 0 {
                    Some(cuda.alloc_u64(n * dn_count)?)
                } else {
                    None
                },
                rec_state_ptrs: if for_decode && dn_count > 0 {
                    Some(cuda.alloc_u64(n * dn_count)?)
                } else {
                    None
                },
            })
        } else {
            None
        };
        let mamba_count = model
            .layers
            .iter()
            .filter(|layer| layer.mamba.is_some())
            .count();
        let mamba = if dims.max_mamba_proj > 0 {
            Some(MambaBatchScratch {
                input: cuda.alloc_f32(n * hidden)?,
                proj: cuda.alloc_f32(n * dims.max_mamba_proj)?,
                xbc: cuda.alloc_f32(n * dims.max_mamba_conv_channels)?,
                z: cuda.alloc_f32(n * dims.max_mamba_inner)?,
                dt: cuda.alloc_f32(n * dims.max_mamba_heads)?,
                y: cuda.alloc_f32(n * dims.max_mamba_inner)?,
                y_gated: cuda.alloc_f32(n * dims.max_mamba_inner)?,
                out: cuda.alloc_f32(n * hidden)?,
                conv_state_ptrs: if for_decode && mamba_count > 0 {
                    Some(cuda.alloc_u64(n * mamba_count)?)
                } else {
                    None
                },
                ssm_state_ptrs: if for_decode && mamba_count > 0 {
                    Some(cuda.alloc_u64(n * mamba_count)?)
                } else {
                    None
                },
            })
        } else {
            None
        };
        let ple = if model.per_layer.is_some() && dims.ple_total() > 0 {
            let total = dims.ple_total();
            Some(PleBatchScratch {
                input: cuda.alloc_f32(n * total)?,
                proj: cuda.alloc_f32(n * total)?,
                tok: cuda.alloc_f32(n * total)?,
                slice: cuda.alloc_f32(n * dims.ple_hidden)?,
            })
        } else {
            None
        };
        let streams = if dims.streams > 0 {
            Some(StreamScratch::new_rows(
                cuda,
                hidden,
                dims.streams,
                dims.max_stream_rank,
                dims.max_ngram_embed,
                n,
            )?)
        } else {
            None
        };
        let ngram_count = model
            .layers
            .iter()
            .filter(|layer| layer.ngram_embed.is_some())
            .count();
        let ngram_ptrs = if for_decode && ngram_count > 0 {
            Some(cuda.alloc_u64(n * ngram_count)?)
        } else {
            None
        };
        let qsa = if dims.max_qsa_keep > 0 {
            // Tile by the visible prefix, not the configured context. Bound
            // key storage to 32 MiB or one row, whichever is larger.
            let tile = n.min(1024);
            let key_count = (tile * dims.max_qsa_blocks).min((1 << 22).max(dims.max_qsa_blocks));
            Some(QsaBatchScratch {
                keys: cuda.alloc_u64(key_count)?,
                selected: cuda.alloc_i32(tile * (dims.max_qsa_selected_len + 1))?,
                qk: cuda.alloc_f32(n * (dims.max_qsa_heads + 1) * dims.max_qsa_head_dim)?,
                q_normed: cuda.alloc_f32(n * dims.max_qsa_heads * dims.max_qsa_head_dim)?,
            })
        } else {
            None
        };
        let v_normed = if model
            .layers
            .iter()
            .any(|layer| layer.attention.as_ref().is_some_and(|a| a.v_ones.is_some()))
        {
            Some(cuda.alloc_f32(n * dims.max_kv_stride)?)
        } else {
            None
        };
        let q8_ring = if model.kv_type() == DeviceKvType::Q8
            && model
                .layers
                .iter()
                .any(|layer| layer.attention.as_ref().is_some_and(|a| a.window > 0))
        {
            Some(Q8ChunkStaging::new(cuda, n, dims.max_kv_stride)?)
        } else {
            None
        };
        let fp4_ring = if model.kv_type() == DeviceKvType::Fp4
            && model
                .layers
                .iter()
                .any(|layer| layer.attention.as_ref().is_some_and(|a| a.window > 0))
        {
            Some(Fp4ChunkStaging::new(cuda, n, dims.max_kv_stride)?)
        } else {
            None
        };
        let (specache_row_max, specache_row_sum) = if model.specache.is_some() {
            let stats_len = n * dims.head_count;
            (
                Some(cuda.alloc_f32(stats_len)?),
                Some(cuda.alloc_f32(stats_len)?),
            )
        } else {
            (None, None)
        };
        let batch = Self {
            n,
            x: cuda.alloc_f32(n * hidden)?,
            normed: cuda.alloc_f32(n * hidden)?,
            proj: cuda.alloc_f32(n * hidden)?,
            down: cuda.alloc_f32(n * hidden)?,
            branch: cuda.alloc_f32(n * hidden)?,
            q: cuda.alloc_f32(n * dims.max_q_dim)?,
            q_fused,
            q_normed: cuda.alloc_f32(n * dims.max_q_dim)?,
            attn: cuda.alloc_f32(n * dims.max_q_dim)?,
            gate: cuda.alloc_f32(n * dims.max_q_dim)?,
            k: cuda.alloc_f32(n * dims.max_kv_stride)?,
            k_normed: cuda.alloc_f32(n * dims.max_kv_stride)?,
            v: cuda.alloc_f32(n * dims.max_kv_stride)?,
            v_normed,
            up: cuda.alloc_f32(n * dims.max_ffn)?,
            ffn_gate: cuda.alloc_f32(n * dims.max_ffn)?,
            act: cuda.alloc_f32(n * dims.max_ffn)?,
            last: cuda.alloc_f32(hidden)?,
            conv,
            delta,
            mamba,
            ple,
            streams,
            ngram_ptrs,
            qsa,
            q8_ring,
            fp4_ring,
            specache_row_max,
            specache_row_sum,
            gemm: GemmScratch {
                bf16,
                xq: cuda.alloc_i8(n * blocks * 32)?,
                xsc: cuda.alloc_f32(n * blocks)?,
                xq2: cuda.alloc_i8(n * blocks * 32)?,
                xsc2: cuda.alloc_f32(n * blocks)?,
                reuse: QuantReuse::default(),
            },
            moe: MoeBatchScratch::preallocate(cuda, model, n, !for_decode)?,
            host_dense_stream: HostDenseStreamState::Uninitialized,
        };
        super::ensure_prefill_headroom(cuda)?;
        if host_dense_stream_bytes > 0 {
            let need = host_dense_stream_bytes.saturating_add(super::PREFILL_WORKSPACE_HEADROOM);
            // Shrink oversized prefill chunks when the device had room for the
            // double-buffered host-dense staging slots before `Batch` was
            // allocated, so large prompts do not starve streaming into slow CPU
            // FFN evaluation.
            if free_before_batch >= need.saturating_add(32 << 20) {
                let (free_after, _) = cuda.mem_info()?;
                if free_after < need {
                    return Err(CudaError::invalid(
                        "prefill batch",
                        format!(
                            "insufficient free VRAM for host-dense streaming ({free_after} B < {need} B)"
                        ),
                    ));
                }
            }
        }
        Ok(batch)
    }
}

// ---------------------------------------------------------------------------
// Projections
// ---------------------------------------------------------------------------

/// `MANTLE_CUDA_MMA=0` takes the exact per-row quantised batch instead of the
/// tensor-core hi/lo split, so the two can be measured against each other.
fn mma_env_enabled() -> bool {
    !matches!(std::env::var("MANTLE_CUDA_MMA").as_deref(), Ok("0"))
}

/// The pieces a batched projection needs besides its buffers.
pub(super) struct Gemm<'a> {
    pub(super) cuda: &'a Cuda,
    pub(super) blas: &'a Blas,
    /// Whether the device runs the sm_80+ tensor-core quant GEMM.
    mma: bool,
    /// Whether the tensor-core path carries a residual activation term.
    two_term: bool,
}

impl<'a> Gemm<'a> {
    pub(super) fn with_cuda<'b>(&self, cuda: &'b Cuda) -> Gemm<'b>
    where
        'a: 'b,
    {
        Gemm {
            cuda,
            blas: self.blas,
            mma: self.mma,
            two_term: self.two_term,
        }
    }

    pub(super) fn new(cuda: &'a Cuda, blas: &'a Blas, terms: MmaTerms) -> Self {
        Self {
            cuda,
            blas,
            mma: quant_batch_mma_supported(cuda) && mma_env_enabled(),
            two_term: terms == MmaTerms::Two,
        }
    }

    pub(super) fn single_term_mma(&self) -> bool {
        self.mma && !self.two_term
    }

    /// The residual activation buffer, absent when a single Q8 term is used.
    fn residual<'b>(&self, buffer: &'b mut DeviceBuffer) -> Option<&'b mut DeviceBuffer> {
        self.two_term.then_some(buffer)
    }

    /// `out[n, rows] = x[n, cols] * W^T`, with the reference's kernel choice.
    ///
    /// Dense weights go to `cublasGemmEx`. Quantized weights keep the
    /// activations in f32 below 16 rows (or when the shape or alignment does not
    /// suit the tensor cores) and use the hi/lo tensor-core kernel otherwise,
    /// which is the reference's `quantGemm` default.
    pub(super) fn project(
        &self,
        op: Op,
        scratch: &mut GemmScratch,
        weight: &Resident,
        x: &DeviceBuffer,
        out: &mut DeviceBuffer,
        n: usize,
    ) -> Result<(), DeviceError> {
        let GemmScratch {
            bf16,
            xq,
            xsc,
            xq2,
            xsc2,
            reuse,
        } = scratch;
        let (rows, cols) = (weight.rows, weight.cols);
        let wants_rht64 = weight_wants_rht64(weight);
        let key = (x.address(), n, cols, wants_rht64);
        let reuse_requested = std::mem::take(&mut reuse.requested);
        let prev_held = reuse.held;
        let skip_quantise = reuse_requested && prev_held == Some(key);
        let prev_bf16 = reuse.held_bf16;
        reuse.held = None;
        reuse.held_bf16 = None;
        let unit = cost::gemm_unit(weight, n, QUANT_MMA_MIN_ROWS, self.mma);
        let _range = span!(
            self.cuda,
            op,
            if n == 1 {
                cost::matvec(weight)
            } else {
                cost::project(weight, n, unit)
            },
            "{} [{n}x{cols}->{rows}]",
            range_name(&weight.name)
        );
        if n >= QUANT_MMA_MIN_ROWS {
            _range.split_quantize(|| Cost::quantize_activations(n, cols));
        }
        if x.len() < n * cols {
            return Err(shape(
                &weight.name,
                format!(
                    "input holds {} elements, {n} rows of {cols} need {}",
                    x.len(),
                    n * cols
                ),
            ));
        }
        if n == 1 {
            let bf16_buf = bf16
                .iter_mut()
                .find(|buffer| buffer.len() >= cols)
                .ok_or_else(|| {
                    shape(
                        &weight.name,
                        format!("no BF16 staging buffer of at least {cols} elements"),
                    )
                })?;
            return weight.matvec(self.cuda, self.blas, out, x, bf16_buf);
        }
        weight.capture_input(self.cuda, x, n)?;
        let gemm_shape = GemmShape {
            rows,
            n,
            cols,
            stride: weight.stride,
        };
        let primary = &weight.buffers.primary;
        // When the caller guarantees `x` is unchanged (`project_again`), a
        // projection whose layout does not overwrite the quantised or BF16
        // staging buffers leaves the other entry valid for a later projection
        // in the same group (for example a BF16 QSA indexer between quantised
        // QKV and attention-gate projections).
        if reuse_requested {
            if prev_held
                .is_some_and(|(addr, pn, pc, _)| addr == x.address() && pn == n && pc == cols)
            {
                reuse.held = prev_held;
            }
            if prev_bf16
                .is_some_and(|(_, addr, pn, pc)| addr == x.address() && pn == n && pc == cols)
            {
                reuse.held_bf16 = prev_bf16;
            }
        }
        match weight.layout {
            ResidentLayout::DenseF32 => {
                self.blas.gemm_f32(out, primary, x, gemm_shape)?;
            }
            ResidentLayout::DenseBf16 => {
                let need = n * cols;
                let staged = bf16
                    .iter_mut()
                    .find(|buffer| buffer.len() >= need)
                    .ok_or_else(|| {
                        shape(
                            &weight.name,
                            format!("no BF16 staging buffer of at least {need} elements"),
                        )
                    })?;
                let bf16_key = (staged.address(), x.address(), n, cols);
                if !(reuse_requested && prev_bf16 == Some(bf16_key)) {
                    convert_f32_to_bf16_n(self.cuda, staged, x, need)?;
                }
                reuse.held_bf16 = Some(bf16_key);
                self.blas.gemm_bf16(out, primary, staged, gemm_shape)?;
            }
            ResidentLayout::CachedInt8 { blocks_per_row } => {
                let scales = scales_of(weight)?;
                if self.hilo(
                    weight,
                    blocks_per_row,
                    n,
                    [primary.address(), xq.address(), xq2.address()],
                ) {
                    reuse.held = Some(key);
                    if skip_quantise {
                        quant_reuse_next();
                    }
                    quant_matvec_cached_batch_mma_hilo(
                        self.cuda,
                        primary,
                        scales,
                        x,
                        xq,
                        xsc,
                        self.residual(xq2),
                        self.residual(xsc2),
                        out,
                        rows,
                        n,
                        cols,
                        blocks_per_row,
                    )?;
                } else {
                    quant_matvec_cached_batch(
                        self.cuda,
                        primary,
                        scales,
                        x,
                        out,
                        rows,
                        n,
                        cols,
                        blocks_per_row,
                    )?;
                }
            }
            ResidentLayout::RawQ4 { blocks_per_row } => {
                let scales = scales_of(weight)?;
                if self.hilo(
                    weight,
                    blocks_per_row,
                    n,
                    [primary.address(), xq.address(), xq2.address()],
                ) {
                    reuse.held = Some(key);
                    if skip_quantise {
                        quant_reuse_next();
                    }
                    quant_matvec_q4_batch_mma_hilo(
                        self.cuda,
                        primary,
                        scales,
                        x,
                        xq,
                        xsc,
                        self.residual(xq2),
                        self.residual(xsc2),
                        out,
                        rows,
                        n,
                        cols,
                        blocks_per_row,
                    )?;
                } else {
                    quant_matvec_q4_batch(
                        self.cuda,
                        primary,
                        scales,
                        x,
                        out,
                        rows,
                        n,
                        cols,
                        blocks_per_row,
                    )?;
                }
            }
            ResidentLayout::RawTable {
                blocks_per_row,
                format,
            } => {
                let scales = scales_of(weight)?;
                if self.hilo(
                    weight,
                    blocks_per_row,
                    n,
                    [primary.address(), xq.address(), xq2.address()],
                ) {
                    reuse.held = Some(key);
                    if skip_quantise {
                        quant_reuse_next();
                    }
                    quant_matvec_table_batch_mma_hilo(
                        self.cuda,
                        primary,
                        scales,
                        format,
                        x,
                        xq,
                        xsc,
                        self.residual(xq2),
                        self.residual(xsc2),
                        out,
                        rows,
                        n,
                        cols,
                        blocks_per_row,
                    )?;
                } else {
                    quant_matvec_table_batch(
                        self.cuda,
                        primary,
                        scales,
                        format,
                        x,
                        out,
                        rows,
                        n,
                        cols,
                        blocks_per_row,
                    )?;
                }
            }
            ResidentLayout::RawAq4 {
                blocks_per_row,
                group,
                form,
            } => {
                let scales = scales_of(weight)?;
                let bias = weight
                    .buffers
                    .sub_scales
                    .as_deref()
                    .ok_or_else(|| shape(&weight.name, "aq4 matrix has no bias"))?;
                if group >= 32
                    && group.is_power_of_two()
                    && self.hilo(
                        weight,
                        blocks_per_row,
                        n,
                        [primary.address(), xq.address(), xq2.address()],
                    )
                {
                    reuse.held = Some(key);
                    if skip_quantise {
                        quant_reuse_next();
                    }
                    quant_matvec_aq4_batch_mma_hilo(
                        self.cuda,
                        primary,
                        scales,
                        bias,
                        group,
                        form,
                        x,
                        xq,
                        xsc,
                        self.residual(xq2),
                        self.residual(xsc2),
                        out,
                        rows,
                        n,
                        cols,
                        blocks_per_row,
                    )?;
                } else {
                    if !skip_quantise {
                        quant_decode_quantize_x_batch(
                            self.cuda,
                            xq,
                            xsc,
                            x,
                            n,
                            cols,
                            blocks_per_row,
                        )?;
                    }
                    reuse.held = Some(key);
                    aq_matvec_batch_raw(
                        self.cuda,
                        primary,
                        scales,
                        bias,
                        xq,
                        xsc,
                        out,
                        rows,
                        n,
                        blocks_per_row,
                        cols,
                        group,
                        form,
                    )?;
                }
            }
            ResidentLayout::RawK4 { blocks_per_row } | ResidentLayout::RawK6 { blocks_per_row } => {
                let is_k6 = matches!(weight.layout, ResidentLayout::RawK6 { .. });
                let super_scales = scales_of(weight)?;
                let sub_scales = weight
                    .buffers
                    .sub_scales
                    .as_deref()
                    .ok_or_else(|| shape(&weight.name, "k matrix has no sub scales"))?;
                if self.hilo(
                    weight,
                    blocks_per_row,
                    n,
                    [primary.address(), xq.address(), xq2.address()],
                ) {
                    reuse.held = Some(key);
                    if skip_quantise {
                        quant_reuse_next();
                    }
                    let launch = if is_k6 {
                        quant_matvec_k6_batch_mma_hilo
                    } else {
                        quant_matvec_k4_batch_mma_hilo
                    };
                    launch(
                        self.cuda,
                        primary,
                        super_scales,
                        sub_scales,
                        x,
                        xq,
                        xsc,
                        self.residual(xq2),
                        self.residual(xsc2),
                        out,
                        rows,
                        n,
                        cols,
                        blocks_per_row,
                    )?;
                } else {
                    let launch = if is_k6 {
                        quant_matvec_k6_batch
                    } else {
                        quant_matvec_k4_batch
                    };
                    launch(
                        self.cuda,
                        primary,
                        super_scales,
                        sub_scales,
                        x,
                        out,
                        rows,
                        n,
                        cols,
                        blocks_per_row,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Fused `out = act(x @ gate^T) * (x @ up^T)` for single-term packed 4-bit
    /// tensor-core weights (`K4`, `Q4`, `Nq4`). When `quant_out` is set and
    /// `rows` is a multiple of 32, quantizes the activated epilogue into
    /// `(xq2, xsc2)` and swaps it into `(xq, xsc)` with reuse armed so the
    /// following `down` projection skips `quantize_x_flat_kernel`. Returns
    /// `Ok(false)` when the shape, layout, or precision falls back to separate
    /// projections.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_project_gate_up_act(
        &self,
        scratch: &mut GemmScratch,
        gate: &Resident,
        up: &Resident,
        x: &DeviceBuffer,
        out: &mut DeviceBuffer,
        n: usize,
        activation: super::FfnActivation,
        quant_out: bool,
    ) -> Result<bool, DeviceError> {
        if !self.single_term_mma()
            || n < QUANT_MMA_MIN_ROWS
            || gate.rows != up.rows
            || gate.cols != up.cols
        {
            return Ok(false);
        }
        let (rows, cols) = (gate.rows, gate.cols);
        if x.len() < n * cols || out.len() < n * rows {
            return Ok(false);
        }
        let act = match activation {
            super::FfnActivation::Silu => QuantActivation::Silu,
            super::FfnActivation::Gelu => QuantActivation::Gelu,
        };
        let GemmScratch {
            xq,
            xsc,
            xq2,
            xsc2,
            reuse,
            ..
        } = scratch;
        let emit_quant = quant_out
            && rows.is_multiple_of(32)
            && xq2.address().is_multiple_of(16)
            && xq2.len() >= n * rows
            && xsc2.len() >= n * (rows / 32);
        let aligned = |bpr: usize, ptrs: &[usize]| -> bool {
            self.hilo(
                gate,
                bpr,
                n,
                [gate.buffers.primary.address(), xq.address(), xq2.address()],
            ) && self.hilo(
                up,
                bpr,
                n,
                [up.buffers.primary.address(), xq.address(), xq2.address()],
            ) && ptrs.iter().all(|&p| p.is_multiple_of(4))
        };
        let begin = |reuse: &mut QuantReuse, wants_rht64: bool| {
            let key = (x.address(), n, cols, wants_rht64);
            let skip_quantise = std::mem::take(&mut reuse.requested) && reuse.held == Some(key);
            reuse.held = Some(key);
            reuse.held_bf16 = None;
            let range = span!(
                self.cuda,
                Op::GateUp,
                cost::project(gate, n, Compute::TensorI8).plus(cost::project(
                    up,
                    n,
                    Compute::TensorI8
                )),
                "{}+up+act [{n}x{cols}->{rows}]",
                range_name(&gate.name)
            );
            range.split_quantize(|| Cost::quantize_activations(n, cols));
            if skip_quantise {
                quant_reuse_next();
            }
            range
        };
        let dispatched = match (gate.layout, up.layout) {
            (
                ResidentLayout::RawK4 {
                    blocks_per_row: bpr_g,
                },
                ResidentLayout::RawK4 {
                    blocks_per_row: bpr_u,
                },
            ) if bpr_g == bpr_u => {
                let (sup_g, sup_u) = (scales_of(gate)?, scales_of(up)?);
                let (Some(sub_g), Some(sub_u)) = (
                    gate.buffers.sub_scales.as_deref(),
                    up.buffers.sub_scales.as_deref(),
                ) else {
                    return Ok(false);
                };
                if !aligned(
                    bpr_g,
                    &[
                        sup_g.address(),
                        sub_g.address(),
                        sup_u.address(),
                        sub_u.address(),
                    ],
                ) || (rows * bpr_g) >= (1 << 30)
                {
                    return Ok(false);
                }
                let _range = begin(reuse, false);
                let out_q = emit_quant.then_some((&mut *xq2, &mut *xsc2));
                quant_matvec_k4_gate_up_act_batch_mma(
                    self.cuda,
                    &gate.buffers.primary,
                    sup_g,
                    sub_g,
                    &up.buffers.primary,
                    sup_u,
                    sub_u,
                    x,
                    xq,
                    xsc,
                    out,
                    out_q,
                    rows,
                    n,
                    cols,
                    bpr_g,
                    act,
                )?;
                true
            }
            (
                ResidentLayout::RawQ4 {
                    blocks_per_row: bpr_g,
                },
                ResidentLayout::RawQ4 {
                    blocks_per_row: bpr_u,
                },
            ) if bpr_g == bpr_u => {
                let (sc_g, sc_u) = (scales_of(gate)?, scales_of(up)?);
                if !aligned(bpr_g, &[sc_g.address(), sc_u.address()]) || (rows * bpr_g) >= (1 << 30)
                {
                    return Ok(false);
                }
                let _range = begin(reuse, false);
                let out_q = emit_quant.then_some((&mut *xq2, &mut *xsc2));
                quant_matvec_q4_gate_up_act_batch_mma(
                    self.cuda,
                    &gate.buffers.primary,
                    sc_g,
                    &up.buffers.primary,
                    sc_u,
                    x,
                    xq,
                    xsc,
                    out,
                    out_q,
                    rows,
                    n,
                    cols,
                    bpr_g,
                    act,
                )?;
                true
            }
            (
                ResidentLayout::RawTable {
                    blocks_per_row: bpr_g,
                    format:
                        fmt_g @ (TableFormat::Nq4 { group }
                        | TableFormat::Tq { group }
                        | TableFormat::Tc { group, .. }),
                },
                ResidentLayout::RawTable {
                    blocks_per_row: bpr_u,
                    format: fmt_u,
                },
            ) if bpr_g == bpr_u && fmt_g == fmt_u => {
                let (sc_g, sc_u) = (scales_of(gate)?, scales_of(up)?);
                let gpr = cols.div_ceil(group);
                let is_nq4 = matches!(fmt_g, TableFormat::Nq4 { .. });
                let ptrs_ok = if is_nq4 {
                    aligned(bpr_g, &[sc_g.address(), sc_u.address()]) && (rows * gpr) < (1 << 30)
                } else {
                    self.hilo(
                        gate,
                        bpr_g,
                        n,
                        [gate.buffers.primary.address(), xq.address(), xq2.address()],
                    ) && self.hilo(
                        up,
                        bpr_g,
                        n,
                        [up.buffers.primary.address(), xq.address(), xq2.address()],
                    )
                };
                if !ptrs_ok {
                    return Ok(false);
                }
                let _range = begin(reuse, fmt_g.wants_rht64());
                let out_q = emit_quant.then_some((&mut *xq2, &mut *xsc2));
                quant_matvec_table_gate_up_act_batch_mma(
                    self.cuda,
                    &gate.buffers.primary,
                    sc_g,
                    &up.buffers.primary,
                    sc_u,
                    fmt_g,
                    x,
                    xq,
                    xsc,
                    out,
                    out_q,
                    rows,
                    n,
                    cols,
                    bpr_g,
                    act,
                )?;
                true
            }
            (
                ResidentLayout::RawAq4 {
                    blocks_per_row: bpr_g,
                    group: grp_g,
                    form: form_g,
                },
                ResidentLayout::RawAq4 {
                    blocks_per_row: bpr_u,
                    group: grp_u,
                    form: form_u,
                },
            ) if bpr_g == bpr_u
                && grp_g == grp_u
                && form_g == form_u
                && grp_g >= 32
                && grp_g.is_power_of_two() =>
            {
                let (sc_g, sc_u) = (scales_of(gate)?, scales_of(up)?);
                let (Some(bi_g), Some(bi_u)) = (
                    gate.buffers.sub_scales.as_deref(),
                    up.buffers.sub_scales.as_deref(),
                ) else {
                    return Ok(false);
                };
                if !self.hilo(
                    gate,
                    bpr_g,
                    n,
                    [gate.buffers.primary.address(), xq.address(), xq2.address()],
                ) || !self.hilo(
                    up,
                    bpr_g,
                    n,
                    [up.buffers.primary.address(), xq.address(), xq2.address()],
                ) {
                    return Ok(false);
                }
                let _range = begin(reuse, false);
                let out_q = emit_quant.then_some((&mut *xq2, &mut *xsc2));
                quant_matvec_aq4_gate_up_act_batch_mma(
                    self.cuda,
                    &gate.buffers.primary,
                    sc_g,
                    bi_g,
                    &up.buffers.primary,
                    sc_u,
                    bi_u,
                    grp_g,
                    form_g,
                    x,
                    xq,
                    xsc,
                    out,
                    out_q,
                    rows,
                    n,
                    cols,
                    bpr_g,
                    act,
                )?;
                true
            }
            _ => false,
        };
        if dispatched && emit_quant {
            std::mem::swap(xq, xq2);
            std::mem::swap(xsc, xsc2);
            reuse.held = Some((out.address(), n, rows, false));
            reuse.requested = true;
        }
        Ok(dispatched)
    }

    /// `project` for the same unchanged input as the call just before it: the
    /// activations are not quantised again when that call left them in the
    /// scratch buffers. A caller must not write `x` or run another projection
    /// between the two.
    pub(super) fn project_again(
        &self,
        op: Op,
        scratch: &mut GemmScratch,
        weight: &Resident,
        x: &DeviceBuffer,
        out: &mut DeviceBuffer,
        n: usize,
    ) -> Result<(), DeviceError> {
        scratch.reuse.requested = true;
        self.project(op, scratch, weight, x, out, n)
    }

    /// Tell the next `project` that `(xq, xsc)` already hold `x` in the
    /// `[n, cols]` / `[n, cols / 32]` layout its MMA kernels read, so it skips
    /// quantising the activation. The caller guarantees `xq` and `xsc` cover
    /// `n * cols` and `n * (cols / 32)` elements and that `wants_rht64` matches
    /// the weight the projection consumes.
    pub(super) fn arm_prequantised(
        &self,
        scratch: &mut GemmScratch,
        x: &DeviceBuffer,
        n: usize,
        cols: usize,
        wants_rht64: bool,
    ) {
        scratch.reuse.held = Some((x.address(), n, cols, wants_rht64));
        scratch.reuse.requested = true;
        scratch.reuse.held_bf16 = None;
    }

    /// The reference's `tiled && quantBatchHiloAligned(...)`: a tensor-core
    /// batch of at least 16 rows over whole blocks, with 16-byte aligned
    /// weight and scratch buffers.
    fn hilo(
        &self,
        weight: &Resident,
        blocks_per_row: usize,
        n: usize,
        addresses: [usize; 3],
    ) -> bool {
        n >= QUANT_MMA_MIN_ROWS
            && weight.cols == blocks_per_row * 32
            && self.mma
            && addresses
                .iter()
                .fold(0usize, |bits, address| bits | address)
                & 15
                == 0
    }

    pub(super) fn can_reuse_single_term(
        &self,
        weight: &Resident,
        scratch: &GemmScratch,
        n: usize,
    ) -> bool {
        if self.two_term || n < QUANT_MMA_MIN_ROWS || !self.mma {
            return false;
        }
        let bpr = match weight.layout {
            ResidentLayout::CachedInt8 { blocks_per_row }
            | ResidentLayout::RawQ4 { blocks_per_row }
            | ResidentLayout::RawTable { blocks_per_row, .. }
            | ResidentLayout::RawK4 { blocks_per_row }
            | ResidentLayout::RawK6 { blocks_per_row }
            | ResidentLayout::RawAq4 { blocks_per_row, .. } => blocks_per_row,
            ResidentLayout::DenseF32 | ResidentLayout::DenseBf16 => return false,
        };
        self.hilo(
            weight,
            bpr,
            n,
            [
                weight.buffers.primary.address(),
                scratch.xq.address(),
                scratch.xq2.address(),
            ],
        )
    }
}

/// Whether the weight's table format applies the block-64 RHT to activations
/// before quantising them.
pub(super) fn weight_wants_rht64(weight: &Resident) -> bool {
    matches!(
        weight.layout,
        ResidentLayout::RawTable { format, .. } if format.wants_rht64()
    )
}

fn scales_of(weight: &Resident) -> Result<&DeviceBuffer, DeviceError> {
    weight
        .buffers
        .scales
        .as_deref()
        .ok_or_else(|| shape(&weight.name, "quantized matrix has no scales"))
}

// ---------------------------------------------------------------------------
// Blocks
// ---------------------------------------------------------------------------

/// The FFN half of a layer over the whole batch: up, gate, gated activation,
/// down. A Gemma 4 layer rounds to BF16 after each stage, as the per-token path
/// does.
#[allow(clippy::too_many_arguments)]
fn run_ffn_batch(
    gemm: &Gemm,
    batch: &mut Batch,
    row_scratch: &mut Scratch,
    layer: &mut DeviceLayer,
    index: usize,
    hidden: usize,
    mode: Int8Decode,
    stream_experts: bool,
    graphs: Option<&mut super::GraphCache>,
) -> Result<(), DeviceError> {
    let n = batch.n;
    let cuda = gemm.cuda;
    let _ffn = nvtx_range!("L{index} ffn [{n} rows]");
    match &mut layer.ffn {
        DeviceFfn::HostRouted(host) => {
            let _r = span!(
                cuda,
                Op::RoutedFfn,
                Cost::traffic(0),
                "L{index} routed_ffn [{n} rows]"
            );
            return host.run_batch_streamed(
                gemm,
                &mut batch.moe,
                &batch.normed,
                &mut batch.down,
                n,
                stream_experts,
            );
        }
        DeviceFfn::DeviceRouted(routed) => {
            let _r = span!(
                cuda,
                Op::RoutedFfn,
                Cost::traffic(0),
                "L{index} routed_ffn [{n} rows]"
            );
            return routed.run_batch(
                gemm,
                mode,
                index,
                &mut batch.moe,
                &batch.normed,
                &mut batch.down,
                &mut row_scratch.norm,
                &mut row_scratch.proj,
                hidden,
                n,
                graphs,
            );
        }
        DeviceFfn::HostDense(host) => {
            let mlp_gate_scale = layer.mamba.as_ref().map_or(1.0, |m| m.controls.mlp_gate);
            let mlp_down_scale = layer.mamba.as_ref().map_or(1.0, |m| m.controls.mlp_down);
            if try_run_host_dense_streamed(
                gemm,
                &mut batch.gemm,
                &mut batch.host_dense_stream,
                host,
                &batch.normed,
                &mut batch.up,
                &mut batch.ffn_gate,
                &mut batch.act,
                &mut batch.down,
                n,
                index,
                layer.ffn_activation,
                layer.round_bf16,
                mlp_gate_scale,
                mlp_down_scale,
            )? {
                return Ok(());
            }
            let _r = span!(
                cuda,
                Op::GateUp,
                Cost::traffic(0),
                "L{index} host_ffn [{n} rows]"
            );
            return host.run_batch(
                cuda,
                &batch.normed,
                &mut batch.down,
                n,
                layer.ffn_activation,
                layer.round_bf16,
            );
        }
        DeviceFfn::Dense(_) => {}
    }
    let ffn = layer
        .ffn
        .dense()
        .ok_or_else(|| shape("ffn", "a routed layer has no dense FFN"))?;
    let Batch {
        normed,
        down,
        up,
        ffn_gate,
        act,
        gemm: scratch,
        ..
    } = batch;
    let mlp_gate_scale = layer.mamba.as_ref().map_or(1.0, |m| m.controls.mlp_gate);
    let mlp_down_scale = layer.mamba.as_ref().map_or(1.0, |m| m.controls.mlp_down);
    let quant_down = prefill_quant_ready(gemm, &ffn.down, scratch, n, ffn.width);
    let fused = !layer.round_bf16
        && mlp_gate_scale == 1.0
        && gemm.try_project_gate_up_act(
            scratch,
            &ffn.gate,
            &ffn.up,
            normed,
            act,
            n,
            layer.ffn_activation,
            quant_down,
        )?;
    if !fused {
        gemm.project(Op::GateUp, scratch, &ffn.up, normed, up, n)?;
        gemm.project_again(Op::GateUp, scratch, &ffn.gate, normed, ffn_gate, n)?;
        run_dense_ffn_activation(
            cuda,
            index,
            n,
            ffn.width,
            layer.ffn_activation,
            layer.round_bf16,
            mlp_gate_scale,
            up,
            ffn_gate,
            act,
        )?;
    }
    gemm.project(Op::Down, scratch, &ffn.down, act, down, n)?;
    finish_dense_ffn_down(
        cuda,
        down,
        n * ffn.down.rows,
        layer.round_bf16,
        mlp_down_scale,
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_dense_ffn_activation(
    cuda: &Cuda,
    index: usize,
    n: usize,
    width: usize,
    activation: super::FfnActivation,
    round_bf16: bool,
    mlp_gate_scale: f32,
    up: &mut DeviceBuffer,
    ffn_gate: &mut DeviceBuffer,
    act: &mut DeviceBuffer,
) -> Result<(), DeviceError> {
    let wide = n * width;
    let _range = span!(
        cuda,
        Op::Activation,
        cost::elementwise(wide, 3),
        "L{index} ffn_activation [{n}x{width}]"
    );
    if round_bf16 {
        round_bf16_n(cuda, up, wide)?;
        round_bf16_n(cuda, ffn_gate, wide)?;
    }
    if mlp_gate_scale != 1.0 {
        scale_f32_in_place_n(cuda, ffn_gate, mlp_gate_scale, wide)?;
    }
    apply_activation_mul(cuda, activation, act, ffn_gate, up, wide)?;
    if round_bf16 {
        round_bf16_n(cuda, act, wide)?;
    }
    Ok(())
}

fn finish_dense_ffn_down(
    cuda: &Cuda,
    down: &mut DeviceBuffer,
    elems: usize,
    round_bf16: bool,
    mlp_down_scale: f32,
) -> Result<(), DeviceError> {
    if round_bf16 {
        round_bf16_n(cuda, down, elems)?;
    }
    if mlp_down_scale != 1.0 {
        scale_f32_in_place_n(cuda, down, mlp_down_scale, elems)?;
    }
    Ok(())
}

/// Evaluates a `HostDenseFfn` on GPU Tensor Cores by double-buffered PCIe
/// streaming of `up`, `gate`, and `down` into two reusable device slots.
/// Returns `Ok(false)` when the caller should fall back to CPU evaluation
/// (`n < HOST_DENSE_STREAM_MIN_N`, unsupported weight layout, env opt-out, or
/// insufficient free VRAM).
#[allow(clippy::too_many_arguments)]
pub(super) fn try_run_host_dense_streamed(
    gemm: &Gemm,
    scratch: &mut GemmScratch,
    stream_state: &mut HostDenseStreamState,
    host: &HostDenseFfn,
    normed: &DeviceBuffer,
    up_buf: &mut DeviceBuffer,
    ffn_gate_buf: &mut DeviceBuffer,
    act_buf: &mut DeviceBuffer,
    down_buf: &mut DeviceBuffer,
    n: usize,
    index: usize,
    activation: super::FfnActivation,
    round_bf16: bool,
    mlp_gate_scale: f32,
    mlp_down_scale: f32,
) -> Result<bool, DeviceError> {
    if n < HOST_DENSE_STREAM_MIN_N || matches!(stream_state, HostDenseStreamState::Disabled) {
        return Ok(false);
    }
    let (Some(up_spec), Some(gate_spec), Some(down_spec)) = (
        StagedWeightSpec::from_weight(&host.up),
        StagedWeightSpec::from_weight(&host.gate),
        StagedWeightSpec::from_weight(&host.down),
    ) else {
        return Ok(false);
    };
    let width = up_spec.rows;
    let wide = n * width;
    if gate_spec.rows != width
        || down_spec.cols != width
        || up_buf.len() < wide
        || ffn_gate_buf.len() < wide
        || act_buf.len() < wide
        || down_buf.len() < n * down_spec.rows
    {
        return Ok(false);
    }
    if matches!(stream_state, HostDenseStreamState::Uninitialized) {
        if !host_dense_stream_enabled() {
            *stream_state = HostDenseStreamState::Disabled;
            return Ok(false);
        }
        match HostDenseStreamScratch::try_new(gemm.cuda, &[&up_spec, &gate_spec, &down_spec]) {
            Ok(Some(streamer)) => *stream_state = HostDenseStreamState::Active(Box::new(streamer)),
            Ok(None) | Err(_) => {
                *stream_state = HostDenseStreamState::Disabled;
                return Ok(false);
            }
        }
    }
    let HostDenseStreamState::Active(streamer) = stream_state else {
        return Ok(false);
    };
    let cuda = gemm.cuda;

    // Slot A: stage `up` on `copy_stream` and queue `up` GEMM on `cuda.stream`.
    let (slot_up, up_res) = streamer.stage_async(cuda, &up_spec)?;
    {
        let _wait = span!(
            cuda,
            Op::GateUp,
            Cost::traffic(0),
            "L{index} host_ffn_up_stream [{n}x{width}]"
        );
        streamer.wait_h2d_on_compute(slot_up, cuda.stream)?;
        let proj = gemm.project(Op::GateUp, scratch, &up_res, normed, up_buf, n);
        let _ = streamer.record_compute_done(slot_up, cuda.stream);
        proj?;
    }

    // Slot B: stage `gate` overlapped with `up` DMA + GEMM, then run `gate`
    // GEMM (reusing quantized `normed`) and gated activation.
    let (slot_gate, gate_res) = streamer.stage_async(cuda, &gate_spec)?;
    {
        let _wait = span!(
            cuda,
            Op::GateUp,
            Cost::traffic(0),
            "L{index} host_ffn_gate_stream [{n}x{width}]"
        );
        streamer.wait_h2d_on_compute(slot_gate, cuda.stream)?;
        let proj = gemm.project_again(Op::GateUp, scratch, &gate_res, normed, ffn_gate_buf, n);
        let _ = streamer.record_compute_done(slot_gate, cuda.stream);
        proj?;
    }
    run_dense_ffn_activation(
        cuda,
        index,
        n,
        width,
        activation,
        round_bf16,
        mlp_gate_scale,
        up_buf,
        ffn_gate_buf,
        act_buf,
    )?;

    // Slot A: stage `down` overlapped with `gate` DMA + GEMM + activation
    // (`copy_stream` waits on `compute_done[slot_up]`), then run `down` GEMM.
    let (slot_down, down_res) = streamer.stage_async(cuda, &down_spec)?;
    {
        let _wait = span!(
            cuda,
            Op::Down,
            Cost::traffic(0),
            "L{index} host_ffn_down_stream [{n}x{}]",
            down_spec.rows
        );
        streamer.wait_h2d_on_compute(slot_down, cuda.stream)?;
        let proj = gemm.project(Op::Down, scratch, &down_res, act_buf, down_buf, n);
        let _ = streamer.record_compute_done(slot_down, cuda.stream);
        proj?;
    }
    finish_dense_ffn_down(
        cuda,
        down_buf,
        n * down_spec.rows,
        round_bf16,
        mlp_down_scale,
    )?;
    Ok(true)
}

/// Gemma 4 per-layer inputs for every row of the chunk: the projection of the
/// scaled embeddings, normed per layer slice, plus the per-layer token
/// embeddings, scaled. The same arithmetic as the per-token
/// `load_per_layer_inputs`, over `[n, layers * width]`.
///
/// `batch.x` must still hold the embeddings.
fn load_per_layer_inputs_batch(
    gemm: &Gemm,
    batch: &mut Batch,
    per_layer: &DevicePerLayerInputs,
    tokens: &[u32],
    eps: f32,
) -> Result<(), DeviceError> {
    let cuda = gemm.cuda;
    let n = batch.n;
    let total = per_layer.total_size();
    let width = per_layer.hidden_size;
    let Batch {
        x,
        ple,
        gemm: scratch,
        ..
    } = batch;
    let ple = ple
        .as_mut()
        .ok_or_else(|| shape("prefill", "per-layer inputs without their scratch"))?;
    gemm.project(
        Op::PerLayerInputs,
        scratch,
        &per_layer.projection,
        x,
        &mut ple.proj,
        n,
    )?;

    let mut host = vec![0.0f32; n * total];
    let mut row = Vec::new();
    for (index, &token) in tokens.iter().enumerate() {
        host_embedding_row(&per_layer.embeddings, token, &mut row)?;
        if per_layer.embedding_scale != 1.0 {
            for value in &mut row {
                *value *= per_layer.embedding_scale;
            }
        }
        host[index * total..(index + 1) * total].copy_from_slice(&row);
    }
    ple.tok.upload_f32_at(cuda, 0, &host)?;

    if per_layer.projection_scale != 1.0 {
        scale_f32_in_place_n(cuda, &mut ple.proj, per_layer.projection_scale, n * total)?;
    }
    rmsnorm_rows(
        cuda,
        &mut ple.input,
        &ple.proj,
        &per_layer.projection_norm,
        eps,
        width,
        n * per_layer.layer_count,
    )?;
    add_vectors_n(cuda, &mut ple.input, &ple.tok, n * total)?;
    if per_layer.input_scale != 1.0 {
        scale_f32_in_place_n(cuda, &mut ple.input, per_layer.input_scale, n * total)?;
    }
    Ok(())
}

/// Everything after the FFN of a BF16-rounded layer: the post-FFN norm and residual,
/// the per-layer input residual and the layer scale, each rounded to BF16 where
/// `run_rounded_ffn_block` rounds. The residual uses a unit scale, not the
/// model's residual multiplier.
fn finish_rounded_layer(
    gemm: &Gemm,
    batch: &mut Batch,
    layer: &DeviceLayer,
    per_layer: Option<&DevicePerLayerInputs>,
    index: usize,
    eps: f32,
    post_eps: f32,
) -> Result<(), DeviceError> {
    let cuda = gemm.cuda;
    let n = batch.n;
    let Batch {
        x,
        proj,
        down,
        branch,
        ffn_gate,
        act,
        ple,
        gemm: scratch,
        ..
    } = batch;
    let (_, ffn_norm) = layer.single_norms()?;
    let hidden = ffn_norm.len();
    let wide = n * hidden;

    if let Some(post) = &layer.post_ffn_norm {
        rmsnorm_rows(cuda, branch, down, post, post_eps, hidden, n)?;
        round_bf16_n(cuda, branch, wide)?;
        add_vectors_n(cuda, x, branch, wide)?;
    } else {
        add_vectors_n(cuda, x, down, wide)?;
    }
    round_bf16_n(cuda, x, wide)?;

    if let (Some(weights), Some(per_layer), Some(ple)) = (&layer.ple, per_layer, ple.as_mut()) {
        let width = per_layer.hidden_size;
        let gated = n * width;
        branch.copy_device_range(cuda, branch, 0, x, 0, wide)?;
        round_bf16_n(cuda, branch, wide)?;
        gemm.project(
            Op::PerLayerInputs,
            scratch,
            &weights.input_gate,
            branch,
            ffn_gate,
            n,
        )?;
        round_bf16_n(cuda, ffn_gate, gated)?;
        copy_strided_rows(
            cuda,
            &mut ple.slice,
            &ple.input,
            n,
            width,
            per_layer.total_size(),
            index * width,
        )?;
        apply_activation_mul(cuda, layer.ffn_activation, act, ffn_gate, &ple.slice, gated)?;
        round_bf16_n(cuda, act, gated)?;
        gemm.project(
            Op::PerLayerInputs,
            scratch,
            &weights.projection,
            act,
            proj,
            n,
        )?;
        round_bf16_n(cuda, proj, wide)?;
        rmsnorm_rows(cuda, branch, proj, &weights.post_norm, eps, hidden, n)?;
        round_bf16_n(cuda, branch, wide)?;
        add_vectors_n(cuda, x, branch, wide)?;
        round_bf16_n(cuda, x, wide)?;
    }

    if layer.layer_scale != 0.0 && layer.layer_scale != 1.0 {
        scale_f32_in_place_n(cuda, x, layer.layer_scale, wide)?;
        round_bf16_n(cuda, x, wide)?;
    }
    Ok(())
}

/// The short-conv block over the whole batch: in-projection, causal conv over
/// the rows (prefill) or per-sequence single step (continuous decode), and
/// out-projection into `proj`.
fn run_shortconv_batch(
    gemm: &Gemm,
    batch: &mut Batch,
    conv: &mut DeviceShortConv,
    sc_slot: usize,
    target: CudaBatchTarget<'_, '_>,
) -> Result<(), DeviceError> {
    let n = batch.n;
    let Batch {
        normed,
        proj,
        conv: staging,
        gemm: scratch,
        ..
    } = batch;
    let staging = staging
        .as_mut()
        .ok_or_else(|| shape("prefill", "short-conv layer without conv scratch"))?;
    let (embd, klen) = (conv.embd, conv.klen);
    let is_decode = matches!(target, CudaBatchTarget::Decode { .. });
    let mut record = (!is_decode)
        .then(|| conv.rollback.as_mut().filter(|rb| rb.armed && klen > 1))
        .flatten();
    if let Some(rb) = record.as_deref_mut() {
        if n > rb.cap {
            return Err(shape(
                "prefill",
                format!("{n}-row block over a {}-row conv rollback", rb.cap),
            ));
        }
        copy_d2d(gemm.cuda, &rb.before, 0, &conv.state, 0, embd * (klen - 1))?;
    }
    gemm.project(
        Op::RecurrentProj,
        scratch,
        &conv.in_proj,
        normed,
        &mut staging.proj,
        n,
    )?;
    if let CudaBatchTarget::Decode { seqs } = target {
        let _ = seqs;
        let ptrs_buf = staging.state_ptrs.as_ref().ok_or_else(|| {
            shape(
                "step_batch",
                "short-conv decode without state pointer table",
            )
        })?;
        let ptrs_view = ptrs_buf.view(sc_slot * n, n)?;
        let can_fuse_quant = gemm.can_reuse_single_term(&conv.out_proj, scratch, n)
            && embd.is_multiple_of(32)
            && embd == conv.out_proj.cols;
        if can_fuse_quant {
            let total = n * embd;
            // SAFETY: `ptrs_view` holds `n` distinct, validated device f32 state
            // buffers owned by `seqs`, which remain mutably borrowed until
            // `step_batch` synchronizes the stream.
            unsafe {
                shortconv_depthwise_decode_batch_ptrs(
                    gemm.cuda,
                    &staging.proj,
                    &conv.kernel,
                    &ptrs_view,
                    None,
                    Some(QuantTarget {
                        xq: &mut scratch.xq,
                        xs: &mut scratch.xsc,
                        cols: total,
                    }),
                    n,
                    embd,
                    klen,
                    conv.exact,
                )?;
            }
            scratch.reuse.held = Some((staging.out.address(), n, embd, false));
            return gemm.project_again(
                Op::RecurrentProj,
                scratch,
                &conv.out_proj,
                &staging.out,
                proj,
                n,
            );
        }
        // SAFETY: `ptrs_view` holds `n` distinct, validated device f32 state
        // buffers owned by `seqs`, mutably borrowed across this stream launch.
        unsafe {
            shortconv_depthwise_decode_batch_ptrs(
                gemm.cuda,
                &staging.proj,
                &conv.kernel,
                &ptrs_view,
                Some(&mut staging.out),
                None,
                n,
                embd,
                klen,
                conv.exact,
            )?;
        }
        return gemm.project(
            Op::RecurrentProj,
            scratch,
            &conv.out_proj,
            &staging.out,
            proj,
            n,
        );
    }
    shortconv_depthwise_batch(
        gemm.cuda,
        &staging.proj,
        &conv.kernel,
        &conv.state,
        &mut staging.out,
        Some(&mut staging.bx),
        n,
        embd,
        klen,
    )?;
    if let Some(rb) = record {
        copy_d2d(gemm.cuda, &rb.bx, 0, &staging.bx, 0, n * embd)?;
        rb.rows = n;
        rb.armed = false;
    }
    if klen > 1 {
        // Rotate through a staging buffer: the kernel reads the old state.
        shortconv_state_rotate(
            gemm.cuda,
            &conv.state,
            &staging.bx,
            &mut staging.state,
            n,
            embd,
            klen,
        )?;
        conv.state.copy_device_range(
            gemm.cuda,
            &conv.state,
            0,
            &staging.state,
            0,
            embd * (klen - 1),
        )?;
    }
    gemm.project(
        Op::RecurrentProj,
        scratch,
        &conv.out_proj,
        &staging.out,
        proj,
        n,
    )
}

/// Gated DeltaNet block over a prompt batch or continuous-decode batch:
/// batched input projections, causal conv + SiLU, fused L2-norm + recurrent
/// update (per-sequence in decode mode), per-head gated RMSNorm, and batched
/// `out_proj` into `proj`.
fn run_delta_net_batch(
    gemm: &Gemm,
    batch: &mut Batch,
    dn: &mut DeviceDeltaNet,
    dn_slot: usize,
    eps: f32,
    target: CudaBatchTarget<'_, '_>,
    dn_rb: Option<&mut DeltaNetRollback>,
) -> Result<(), DeviceError> {
    let cuda = gemm.cuda;
    let n = batch.n;
    let Batch {
        normed,
        proj,
        delta,
        gemm: scratch,
        ..
    } = batch;
    let delta = delta
        .as_mut()
        .ok_or_else(|| shape("prefill", "DeltaNet layer without DeltaNet scratch"))?;

    gemm.project(
        Op::RecurrentProj,
        scratch,
        &dn.qkv_proj,
        normed,
        &mut delta.qkv,
        n,
    )?;
    // `z_proj` shares `normed` with `qkv_proj`; running it immediately via
    // `project_again` avoids re-quantizing `normed` for the tensor-core GEMM.
    gemm.project_again(
        Op::RecurrentProj,
        scratch,
        &dn.z_proj,
        normed,
        &mut delta.z,
        n,
    )?;
    if n <= SMALL_AB_MATMUL_MAX_ROWS
        && let (Some((wa, ra, ca)), Some((wb, rb, cb))) =
            (dn.a_proj.bf16_matrix(), dn.b_proj.bf16_matrix())
        && ca == cb
    {
        let _r = span!(
            cuda,
            Op::RecurrentProj,
            cost::project(&dn.a_proj, n, Compute::Fp32).plus(cost::project(
                &dn.b_proj,
                n,
                Compute::Fp32
            )),
            "L{} deltanet.ab_proj [{n}x{ca}->{ra}+{rb}]",
            nvtx::layer()
        );
        dn.a_proj.capture_input(cuda, normed, n)?;
        dn.b_proj.capture_input(cuda, normed, n)?;
        small_bf16_matmul2_f32(
            cuda,
            wa,
            &mut delta.a,
            ra,
            wb,
            &mut delta.b,
            rb,
            normed,
            n,
            ca,
        )?;
    } else if n <= SMALL_AB_MATMUL_MAX_ROWS
        && let (Some((wa, ra, ca)), Some((wb, rb, cb))) =
            (dn.a_proj.f32_matrix(), dn.b_proj.f32_matrix())
        && ca == cb
    {
        let _r = span!(
            cuda,
            Op::RecurrentProj,
            cost::project(&dn.a_proj, n, Compute::Fp32).plus(cost::project(
                &dn.b_proj,
                n,
                Compute::Fp32
            )),
            "L{} deltanet.ab_proj [{n}x{ca}->{ra}+{rb}]",
            nvtx::layer()
        );
        dn.a_proj.capture_input(cuda, normed, n)?;
        dn.b_proj.capture_input(cuda, normed, n)?;
        small_f32_matmul2_f32(
            cuda,
            wa,
            &mut delta.a,
            ra,
            wb,
            &mut delta.b,
            rb,
            normed,
            n,
            ca,
        )?;
    } else {
        gemm.project_again(
            Op::RecurrentProj,
            scratch,
            &dn.a_proj,
            normed,
            &mut delta.a,
            n,
        )?;
        gemm.project_again(
            Op::RecurrentProj,
            scratch,
            &dn.b_proj,
            normed,
            &mut delta.b,
            n,
        )?;
    }

    let scale = (1.0f64 / (dn.head_key_dim as f64).sqrt()) as f32;
    let group_size = if dn.num_key_heads > 0 && dn.num_value_heads > dn.num_key_heads {
        dn.num_value_heads / dn.num_key_heads
    } else {
        1
    };
    let can_fuse_quant = gemm.can_reuse_single_term(&dn.out_proj, scratch, n)
        && (dn.num_value_heads == 1 || dn.head_value_dim.is_multiple_of(32))
        && dn.num_value_heads * dn.head_value_dim == dn.out_proj.cols;
    let sigmoid_gate = dn.output_gate == mantle_engine::runtime::GateActivation::Sigmoid;

    if let CudaBatchTarget::Decode { seqs } = target {
        let _ = seqs;
        let conv_ptrs_buf = delta
            .conv_state_ptrs
            .as_ref()
            .ok_or_else(|| shape("step_batch", "DeltaNet decode without conv pointer table"))?;
        let rec_ptrs_buf = delta.rec_state_ptrs.as_ref().ok_or_else(|| {
            shape(
                "step_batch",
                "DeltaNet decode without recurrent pointer table",
            )
        })?;
        let conv_ptrs_view = conv_ptrs_buf.view(dn_slot * n, n)?;
        let rec_ptrs_view = rec_ptrs_buf.view(dn_slot * n, n)?;
        // SAFETY: `conv_ptrs_view` holds `n` distinct, validated device f32
        // conv state buffers owned by `seqs`, mutably borrowed across this pass.
        unsafe {
            deltanet_conv_silu_decode_batch_ptrs(
                cuda,
                &delta.qkv,
                &dn.conv_kernel,
                &conv_ptrs_view,
                &mut delta.conv,
                n,
                dn.conv_dim,
                dn.conv_klen,
            )?;
        }
        if dn.head_key_dim == 128 && dn.head_value_dim == 128 {
            if can_fuse_quant {
                let total = n * dn.out_proj.cols;
                // SAFETY: `rec_ptrs_view` holds `n` distinct, validated device
                // f32 recurrent state buffers owned by `seqs`.
                unsafe {
                    deltanet_step_gated_quant_batch_ptrs(
                        cuda,
                        &rec_ptrs_view,
                        &delta.conv,
                        &dn.a_log,
                        &delta.a,
                        &delta.b,
                        &dn.dt_bias,
                        &delta.z,
                        &dn.norm,
                        None,
                        Some(QuantTarget {
                            xq: &mut scratch.xq,
                            xs: &mut scratch.xsc,
                            cols: total,
                        }),
                        scale,
                        eps,
                        n,
                        dn.head_key_dim,
                        dn.head_value_dim,
                        dn.num_value_heads,
                        dn.num_key_heads,
                        group_size,
                        true,
                        sigmoid_gate,
                    )?;
                }
                scratch.reuse.held = Some((delta.v.address(), n, dn.out_proj.cols, false));
                return gemm.project_again(
                    Op::RecurrentProj,
                    scratch,
                    &dn.out_proj,
                    &delta.v,
                    proj,
                    n,
                );
            }
            // SAFETY: `rec_ptrs_view` holds `n` distinct, validated device f32
            // recurrent state buffers owned by `seqs`.
            unsafe {
                deltanet_step_gated_quant_batch_ptrs(
                    cuda,
                    &rec_ptrs_view,
                    &delta.conv,
                    &dn.a_log,
                    &delta.a,
                    &delta.b,
                    &dn.dt_bias,
                    &delta.z,
                    &dn.norm,
                    Some(&mut delta.v),
                    None,
                    scale,
                    eps,
                    n,
                    dn.head_key_dim,
                    dn.head_value_dim,
                    dn.num_value_heads,
                    dn.num_key_heads,
                    group_size,
                    true,
                    sigmoid_gate,
                )?;
            }
            return gemm.project(Op::RecurrentProj, scratch, &dn.out_proj, &delta.v, proj, n);
        }
        // SAFETY: `rec_ptrs_view` holds `n` distinct, validated device f32
        // recurrent state buffers owned by `seqs`.
        unsafe {
            deltanet_decode_batch_ptrs(
                cuda,
                &rec_ptrs_view,
                &delta.conv,
                &dn.a_log,
                &delta.a,
                &delta.b,
                &dn.dt_bias,
                &mut delta.out,
                scale,
                n,
                dn.head_key_dim,
                dn.head_value_dim,
                dn.num_value_heads,
                dn.num_key_heads,
                group_size,
            )?;
        }
    } else if let Some(rb) = dn_rb.filter(|rb| rb.armed) {
        if n > rb.cap || n > 16 {
            return Err(shape(
                "prefill",
                format!(
                    "{n}-row block incompatible with {}-row DeltaNet rollback",
                    rb.cap
                ),
            ));
        }
        match &mut rb.bufs {
            DeltaNetBufs::Replay { qkv, a, b } => {
                copy_d2d(cuda, qkv, 0, &delta.qkv, 0, n * dn.conv_dim)?;
                copy_d2d(cuda, a, 0, &delta.a, 0, n * dn.num_value_heads)?;
                copy_d2d(cuda, b, 0, &delta.b, 0, n * dn.num_value_heads)?;
                deltanet_conv_silu_batch(
                    cuda,
                    &delta.qkv,
                    &dn.conv_kernel,
                    &mut dn.conv_state,
                    &mut delta.conv,
                    n,
                    dn.conv_dim,
                    dn.conv_klen,
                )?;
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
                    n,
                    dn.head_key_dim,
                    dn.head_value_dim,
                    dn.num_value_heads,
                    dn.num_key_heads,
                    group_size,
                )?;
            }
            DeltaNetBufs::Snapshot {
                conv_snaps,
                state_snaps,
            } => {
                deltanet_conv_silu_batch_snaps(
                    cuda,
                    &delta.qkv,
                    &dn.conv_kernel,
                    &mut dn.conv_state,
                    &mut delta.conv,
                    conv_snaps,
                    n,
                    dn.conv_dim,
                    dn.conv_klen,
                )?;
                deltanet_prefill_batch_snaps(
                    cuda,
                    &mut dn.recurrent_state,
                    &delta.conv,
                    &dn.a_log,
                    &delta.a,
                    &delta.b,
                    &dn.dt_bias,
                    &mut delta.out,
                    state_snaps,
                    scale,
                    n,
                    dn.head_key_dim,
                    dn.head_value_dim,
                    dn.num_value_heads,
                    dn.num_key_heads,
                    group_size,
                )?;
            }
        }
        rb.rows = n;
        rb.armed = false;
    } else {
        deltanet_conv_silu_batch(
            cuda,
            &delta.qkv,
            &dn.conv_kernel,
            &mut dn.conv_state,
            &mut delta.conv,
            n,
            dn.conv_dim,
            dn.conv_klen,
        )?;

        if gemm.mma && n >= 16 && dn.head_key_dim == 128 && dn.head_value_dim == 128 {
            deltanet_prefill_chunked(
                cuda,
                &mut dn.recurrent_state,
                &delta.conv,
                &dn.a_log,
                &delta.a,
                &delta.b,
                &dn.dt_bias,
                &mut delta.qkv,
                &mut delta.v,
                &mut delta.out,
                scale,
                n,
                dn.head_key_dim,
                dn.head_value_dim,
                dn.num_value_heads,
                dn.num_key_heads,
                group_size,
            )?;
        } else {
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
                n,
                dn.head_key_dim,
                dn.head_value_dim,
                dn.num_value_heads,
                dn.num_key_heads,
                group_size,
            )?;
        }
    }

    if can_fuse_quant {
        let total = n * dn.out_proj.cols;
        rmsnorm_gated_heads_quant_opt(
            cuda,
            None,
            &delta.out,
            &delta.z,
            &dn.norm,
            eps,
            dn.head_value_dim,
            n * dn.num_value_heads,
            true,
            sigmoid_gate,
            Some(QuantTarget {
                xq: &mut scratch.xq,
                xs: &mut scratch.xsc,
                cols: total,
            }),
        )?;
        scratch.reuse.held = Some((delta.v.address(), n, dn.out_proj.cols, false));
        gemm.project_again(Op::RecurrentProj, scratch, &dn.out_proj, &delta.v, proj, n)
    } else {
        rmsnorm_gated_heads(
            cuda,
            &mut delta.v,
            &delta.out,
            &delta.z,
            &dn.norm,
            eps,
            dn.head_value_dim,
            n * dn.num_value_heads,
            true,
            sigmoid_gate,
        )?;
        gemm.project(Op::RecurrentProj, scratch, &dn.out_proj, &delta.v, proj, n)
    }
}

/// Falcon-H1 / Granite-MoE-Hybrid Mamba block over a prompt batch or
/// continuous-decode batch, writing its output into `batch.mamba.out`.
fn run_mamba_batch(
    gemm: &Gemm,
    batch: &mut Batch,
    m: &mut DeviceMamba,
    mamba_slot: usize,
    cfg: MambaRuntimeConfig,
    eps: f32,
    target: CudaBatchTarget<'_, '_>,
) -> Result<(), DeviceError> {
    let cuda = gemm.cuda;
    let n = batch.n;
    let hidden = m.in_proj.cols;
    let Batch {
        normed,
        mamba,
        gemm: scratch,
        ..
    } = batch;
    let mb = mamba
        .as_mut()
        .ok_or_else(|| shape("prefill", "Mamba layer without Mamba scratch"))?;

    let input_buf: &DeviceBuffer = if cfg.has_ssm_in_scale() {
        copy_d2d(cuda, &mb.input, 0, normed, 0, n * hidden)?;
        scale_f32_in_place_n(cuda, &mut mb.input, cfg.ssm_in_scale, n * hidden)?;
        scratch.reuse.held = None;
        scratch.reuse.requested = false;
        &mb.input
    } else {
        normed
    };

    gemm.project(
        Op::RecurrentProj,
        scratch,
        &m.in_proj,
        input_buf,
        &mut mb.proj,
        n,
    )?;
    crate::mamba_scale_proj_rows(
        cuda,
        &mut mb.proj,
        n,
        m.d_in_proj,
        m.inner,
        m.groups * m.d_state,
        m.controls.projection,
    )?;

    if let CudaBatchTarget::Decode { .. } = target {
        let conv_ptrs_buf = mb
            .conv_state_ptrs
            .as_ref()
            .ok_or_else(|| shape("step_batch", "Mamba decode without conv pointer table"))?;
        let ssm_ptrs_buf = mb
            .ssm_state_ptrs
            .as_ref()
            .ok_or_else(|| shape("step_batch", "Mamba decode without SSM pointer table"))?;
        let conv_ptrs_view = conv_ptrs_buf.view(mamba_slot * n, n)?;
        let ssm_ptrs_view = ssm_ptrs_buf.view(mamba_slot * n, n)?;
        // SAFETY: `conv_ptrs_view` holds `n` distinct, validated device f32
        // conv state buffers owned by `seqs`, mutably borrowed across this pass.
        unsafe {
            mamba_conv_silu_dt_decode_batch_ptrs(
                cuda,
                &mb.proj,
                &m.conv_kernel,
                m.conv_bias.as_ref(),
                &m.dt_bias,
                &conv_ptrs_view,
                &mut mb.xbc,
                &mut mb.z,
                &mut mb.dt,
                n,
                m.d_in_proj,
                m.inner,
                m.conv_channels,
                m.head_count,
                m.conv_klen,
                0.0,
                f32::INFINITY,
                0.0,
            )?;
        }
        // SAFETY: `ssm_ptrs_view` holds `n` distinct, validated device f32
        // SSM state buffers owned by `seqs`.
        unsafe {
            mamba_ssm_scan_decode_batch_ptrs(
                cuda,
                &mb.xbc,
                &mb.dt,
                &m.a_log,
                &m.d,
                &ssm_ptrs_view,
                &mut mb.y,
                n,
                m.head_count,
                m.head_dim,
                m.d_state,
                m.group_size,
            )?;
        }
    } else {
        mamba_conv_silu_dt_prefill(
            cuda,
            &mb.proj,
            &m.conv_kernel,
            m.conv_bias.as_ref(),
            &m.dt_bias,
            &mut m.conv_state,
            &mut mb.xbc,
            &mut mb.z,
            &mut mb.dt,
            n,
            m.d_in_proj,
            m.inner,
            m.conv_channels,
            m.head_count,
            m.conv_klen,
            0.0,
            f32::INFINITY,
            0.0,
        )?;
        mamba_ssm_scan_prefill(
            cuda,
            &mb.xbc,
            &mb.dt,
            &m.a_log,
            &m.d,
            &mut m.ssm_state,
            &mut mb.y,
            n,
            m.head_count,
            m.head_dim,
            m.d_state,
            m.group_size,
        )?;
    }

    if cfg.rms_norm
        && let Some(weight) = &m.norm
    {
        let group_size = m.inner / m.controls.norm_groups;
        crate::group_rmsnorm_gated(
            cuda,
            Some(&mut mb.y_gated),
            &mb.y,
            &mb.z,
            weight,
            eps,
            group_size,
            m.controls.norm_groups,
            n,
            cfg.norm_before_gate,
            None,
        )?;
    } else {
        silu_mul_n(cuda, &mut mb.y_gated, &mb.z, &mb.y, n * m.inner)?;
    }

    gemm.project(
        Op::RecurrentProj,
        scratch,
        &m.out_proj,
        &mb.y_gated,
        &mut mb.out,
        n,
    )?;
    if cfg.has_ssm_out_scale() {
        scale_f32_in_place_n(cuda, &mut mb.out, cfg.ssm_out_scale, n * hidden)?;
    }
    Ok(())
}

struct AttentionArgs<'a> {
    layer: usize,
    start_pos: usize,
    rope_delta: isize,
    mrope: Option<(&'a DeviceBuffer, &'a DeviceBuffer)>,
    eps: f32,
    softcap: f32,
    n_head: usize,
    untiled: bool,
    ranges: Option<&'a DeviceBuffer>,
    qsa_rollback: Option<&'a mut QsaRollback>,
    sidecar_taps: Option<(&'a mut SidecarCapture, SidecarCaptureSlot)>,
    step_meta: Option<&'a DeviceBuffer>,
}

/// Which attention launch a layer takes, in the reference's order of
/// preference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AttentionPath {
    /// The tiled prefill kernel, then a batched store of the chunk.
    Tiled,
    /// A batched store, then the per-row batch kernel; the chunk does not wrap.
    BatchRows,
    /// Store and attend one row at a time; the chunk wraps the ring.
    PerRow,
}

/// `prefillAttentionOK`, then the reference's two fallbacks.
fn choose_attention_path(
    cuda: &Cuda,
    attention: &DeviceAttention,
    cache: &DeviceKv,
    start_pos: usize,
    n: usize,
    n_head: usize,
    untiled: bool,
) -> Result<AttentionPath, CudaError> {
    let no_wrap = start_pos + n <= cache.cache_len;
    // A chunk attended from its own rows and stored afterwards (f16, or q8
    // through `attention_prefill_q8_ring`) may wrap a sliding-window ring.
    let window_ring = attention.window > 0 && attention.window <= cache.cache_len;
    let tiled_ok = !untiled
        && (no_wrap || window_ring)
        && attention_prefill_f16_supported(cuda, attention.head_dim, n_head, attention.kv_heads)?;
    Ok(if tiled_ok {
        AttentionPath::Tiled
    } else if no_wrap {
        AttentionPath::BatchRows
    } else {
        AttentionPath::PerRow
    })
}

/// Stores `n` rows of `(k_normed, v)` into `cache.storage` starting at `start_pos`.
#[allow(clippy::too_many_arguments)]
fn store_kv_rows_storage(
    cuda: &Cuda,
    cache: &mut DeviceKv,
    k_normed: &DeviceBuffer,
    v: &DeviceBuffer,
    start_pos: usize,
    n: usize,
    kv_heads: usize,
    head_dim: usize,
    kv_stride: usize,
) -> Result<(), CudaError> {
    match &mut cache.storage {
        DeviceKvStorage::F16 {
            k: cache_k,
            v: cache_v,
        } => store_kv_f16_rows(
            cuda,
            cache_k,
            cache_v,
            k_normed,
            v,
            start_pos,
            0,
            n,
            kv_stride,
            cache.cache_len,
        ),
        DeviceKvStorage::Q8 {
            k: cache_k,
            k_scales,
            v: cache_v,
            v_scales,
            blocks_per_row,
        } => store_kv_q8_rows(
            cuda,
            cache_k,
            k_scales,
            cache_v,
            v_scales,
            k_normed,
            v,
            start_pos,
            0,
            n,
            kv_stride,
            *blocks_per_row,
            cache.cache_len,
        ),
        DeviceKvStorage::Fp4 {
            k: cache_k,
            k_scales,
            v: cache_v,
            v_scales,
            ..
        } => store_kv_fp4_rows(
            cuda,
            cache_k,
            k_scales,
            cache_v,
            v_scales,
            k_normed,
            v,
            start_pos,
            0,
            n,
            kv_heads,
            head_dim,
            kv_stride,
            cache.cache_len,
        ),
        DeviceKvStorage::Specache(_) => Err(CudaError::invalid(
            "store_kv_rows_storage",
            "dense row store is not used on SpeCache layers",
        )),
    }
}

/// Runs batched dense causal attention over `rows` consecutive queries against
/// already-stored keys in `cache.storage` (never wrapping the ring).
#[allow(clippy::too_many_arguments)]
fn attend_dense_rows_from_cache(
    cuda: &Cuda,
    tiled: bool,
    cache: &DeviceKv,
    q_normed: &DeviceBuffer,
    attn: &mut DeviceBuffer,
    start_pos: usize,
    rows: usize,
    attention: &DeviceAttention,
    n_head: usize,
    softcap: f32,
) -> Result<(), CudaError> {
    let kv_stride = attention.kv_stride;
    match &cache.storage {
        DeviceKvStorage::F16 {
            k: cache_k,
            v: cache_v,
        } if tiled => attention_prefill_f16(
            cuda,
            q_normed,
            None,
            None,
            cache_k,
            cache_v,
            attn,
            rows,
            start_pos,
            kv_stride,
            attention.head_dim,
            n_head,
            attention.kv_heads,
            cache.cache_len,
            attention.scale,
            softcap,
            attention.window,
            PrefillBias::default(),
        ),
        DeviceKvStorage::Q8 {
            k: cache_k,
            v: cache_v,
            k_scales,
            v_scales,
            blocks_per_row,
        } if tiled => attention_prefill_q8(
            cuda,
            q_normed,
            cache_k,
            cache_v,
            k_scales,
            v_scales,
            attn,
            rows,
            start_pos,
            kv_stride,
            attention.head_dim,
            n_head,
            attention.kv_heads,
            cache.cache_len,
            *blocks_per_row,
            attention.scale,
            softcap,
            attention.window,
            PrefillBias::default(),
        ),
        DeviceKvStorage::Fp4 {
            k: cache_k,
            v: cache_v,
            k_scales,
            v_scales,
            ..
        } if tiled => attention_prefill_fp4(
            cuda,
            q_normed,
            cache_k,
            cache_v,
            k_scales,
            v_scales,
            attn,
            rows,
            start_pos,
            kv_stride,
            attention.head_dim,
            n_head,
            attention.kv_heads,
            cache.cache_len,
            attention.scale,
            softcap,
            attention.window,
            PrefillBias::default(),
        ),
        DeviceKvStorage::F16 {
            k: cache_k,
            v: cache_v,
        } => attention_inner_f16_cache_batch(
            cuda,
            q_normed,
            cache_k,
            cache_v,
            attn,
            rows,
            start_pos,
            kv_stride,
            attention.head_dim,
            n_head,
            attention.kv_heads,
            cache.cache_len,
            attention.scale,
            softcap,
            attention.window,
            false,
        ),
        DeviceKvStorage::Q8 {
            k: cache_k,
            k_scales,
            v: cache_v,
            v_scales,
            blocks_per_row,
        } => attention_inner_mixed_cache_batch(
            cuda,
            q_normed,
            attn,
            None,
            None,
            Some(cache_k),
            Some(cache_v),
            Some(k_scales),
            Some(v_scales),
            true,
            true,
            rows,
            start_pos,
            kv_stride,
            attention.head_dim,
            n_head,
            attention.kv_heads,
            cache.cache_len,
            *blocks_per_row,
            attention.scale,
            softcap,
            attention.window,
            false,
        ),
        DeviceKvStorage::Fp4 {
            k: cache_k,
            k_scales,
            v: cache_v,
            v_scales,
            ..
        } => attention_batch_fp4_biased(
            cuda,
            q_normed,
            attn,
            cache_k,
            cache_v,
            k_scales,
            v_scales,
            rows,
            start_pos,
            kv_stride,
            attention.head_dim,
            n_head,
            attention.kv_heads,
            cache.cache_len,
            attention.scale,
            softcap,
            attention.window,
            false,
            crate::AttentionBiasInputs::default(),
        ),
        DeviceKvStorage::Specache(_) => Err(CudaError::invalid(
            "attend_dense_rows_from_cache",
            "dense cache batch attention is not used on SpeCache layers",
        )),
    }
}

/// The attention half of a layer over the whole batch, leaving the output
/// projection in `proj`.
#[allow(clippy::too_many_arguments)]
fn run_attention_batch(
    gemm: &Gemm,
    batch: &mut Batch,
    row_scratch: &mut Scratch,
    attention: &DeviceAttention,
    cache: &mut DeviceKv,
    mut specache: Option<&mut SpecacheShared>,
    target: CudaBatchTarget<'_, '_>,
    args: AttentionArgs<'_>,
) -> Result<(), DeviceError> {
    let cuda = gemm.cuda;
    let n = batch.n;
    let AttentionArgs {
        layer,
        start_pos,
        rope_delta,
        mrope,
        eps,
        softcap,
        n_head,
        untiled,
        ranges,
        qsa_rollback,
        sidecar_taps,
        step_meta,
    } = args;
    let q_dim = n_head * attention.head_dim;
    let kv_stride = attention.kv_stride;
    let Batch {
        normed,
        proj,
        q,
        q_fused,
        q_normed,
        attn,
        gate,
        k,
        k_normed,
        v,
        v_normed,
        qsa: qsa_batch,
        q8_ring,
        fp4_ring,
        specache_row_max,
        specache_row_sum,
        gemm: scratch,
        ..
    } = batch;

    let owns_kv = attention.owns_kv;
    let kv_idx = if owns_kv { layer } else { attention.kv_source };
    if !owns_kv && !matches!(&target, CudaBatchTarget::Decode { .. }) {
        return Err(shape(
            "prefill attention",
            "a shared-KV layer cannot batch its projections",
        ));
    }
    if attention.fused_q_gate {
        let q_fused = q_fused
            .as_mut()
            .ok_or_else(|| shape("prefill attention", "missing q_fused scratch"))?;
        gemm.project(Op::QkvProj, scratch, &attention.wq, normed, q_fused, n)?;
        split_fused_q_gate(cuda, q, gate, q_fused, n * n_head, attention.head_dim)?;
    } else {
        gemm.project(Op::QkvProj, scratch, &attention.wq, normed, q, n)?;
    }
    if owns_kv {
        let Some(wk) = attention.wk.as_ref() else {
            return Err(shape(
                "prefill attention",
                "an owning-KV layer is missing wk",
            ));
        };
        gemm.project_again(Op::QkvProj, scratch, wk, normed, k, n)?;
        if attention.key_scale != 1.0 {
            scale_f32_in_place_n(cuda, k, attention.key_scale, n * kv_stride)?;
        }
        match &attention.wv {
            Some(wv) => gemm.project_again(Op::QkvProj, scratch, wv, normed, v, n)?,
            None if attention.value_from_key => {
                v.copy_device_range(cuda, v, 0, k, 0, n * kv_stride)?;
            }
            None => {
                return Err(shape(
                    "prefill attention",
                    "a layer without a value projection must take values from keys",
                ));
            }
        }
        if let Some(qsa) = &attention.qsa_indexer {
            let qb = qsa_batch
                .as_mut()
                .ok_or_else(|| shape("qsa", "missing QSA batch scratch"))?;
            gemm.project_again(Op::QkvProj, scratch, &qsa.qk_proj, normed, &mut qb.qk, n)?;
            if !matches!(&target, CudaBatchTarget::Decode { .. }) {
                let blocks = cache
                    .qsa_blocks
                    .as_mut()
                    .ok_or_else(|| shape("qsa", "missing qsa_blocks buffer"))?;
                let tail = cache
                    .qsa_tail
                    .as_mut()
                    .ok_or_else(|| shape("qsa", "missing qsa_tail buffer"))?;
                let qsa_rope_half = if qsa.apply_rope {
                    attention.rope_half
                } else {
                    0
                };
                let max_blocks = blocks.len() / qsa.head_dim.max(1);
                qsa_compress_blocks_batch(
                    cuda,
                    QsaCompressBatchArgs {
                        blocks_out: blocks,
                        qk_batch: &qb.qk,
                        tail,
                        k_norm: &qsa.k_norm,
                        inv_freq: &attention.rope_inv_freq,
                        start_pos,
                        n_rows: n,
                        heads: qsa.heads,
                        head_dim: qsa.head_dim,
                        ratio: qsa.compress_ratio,
                        rope_half: qsa_rope_half,
                        rope_scale: attention.rope_scale,
                        eps,
                        max_blocks,
                    },
                )?;
                if let Some(rb) = qsa_rollback.filter(|rb| rb.armed) {
                    if n > rb.cap {
                        return Err(shape(
                            "prefill",
                            format!("{n}-row block over a {}-row QSA rollback buffer", rb.cap),
                        ));
                    }
                    match &mut rb.bufs {
                        QsaBufs::Replay { qk } => {
                            let qk_stride = (qsa.heads + 1) * qsa.head_dim;
                            copy_d2d(cuda, qk, 0, &qb.qk, 0, n * qk_stride)?;
                        }
                        QsaBufs::Snapshot { tail_snaps } => {
                            qsa_snapshot_tail_batch(
                                cuda,
                                tail_snaps,
                                tail,
                                &qb.qk,
                                start_pos,
                                n,
                                qsa.heads,
                                qsa.head_dim,
                                qsa.compress_ratio,
                            )?;
                        }
                    }
                    rb.rows = n;
                    rb.armed = false;
                }
                qsa_update_tail_batch(
                    cuda,
                    tail,
                    &qb.qk,
                    start_pos,
                    n,
                    qsa.heads,
                    qsa.head_dim,
                    qsa.compress_ratio,
                )?;
            }
        }
        if let Some(bias) = &attention.v_bias {
            let _bias_range = span!(
                cuda,
                Op::QkNormRope,
                cost::read_write(n, kv_stride),
                "L{layer} v_bias [{n} rows]"
            );
            add_bias_rows(cuda, v, bias, n, kv_stride)?;
        }
    }

    match &target {
        CudaBatchTarget::Prefill { .. } => {
            let _prep_range = span!(
                cuda,
                Op::QkNormRope,
                cost::qk_prep(attention, n, n_head),
                "L{layer} qk_prep [{n}x{}]",
                n_head + attention.kv_heads
            );
            let use_mrope = attention.apply_rope
                && attention.rope_half > 0
                && mrope.is_some_and(|(axis_map, _)| axis_map.len() == attention.rope_half);
            let rope_start_pos = if use_mrope {
                start_pos
            } else {
                super::effective_rope_pos(start_pos, rope_delta)?
            };
            QkPrep {
                q: QkSide {
                    input: q,
                    output: q_normed,
                    bias: attention.q_bias.as_ref(),
                    norm_weight: attention.q_norm.as_ref(),
                    heads: n_head,
                },
                k: Some(QkSide {
                    input: k,
                    output: k_normed,
                    bias: attention.k_bias.as_ref(),
                    norm_weight: attention.k_norm.as_ref(),
                    heads: attention.kv_heads,
                }),
                head_dim: attention.head_dim,
                rope_half: if attention.apply_rope && !use_mrope {
                    attention.rope_half
                } else {
                    0
                },
                inv_freq: &attention.rope_inv_freq,
                pos: rope_start_pos,
                rope_scale: attention.rope_scale,
                eps,
            }
            .run_rows(cuda, n)?;
            if use_mrope && let Some((axis_map, pos_thw)) = mrope {
                apply_mrope_rows(
                    cuda,
                    q_normed,
                    &attention.rope_inv_freq,
                    pos_thw,
                    axis_map,
                    attention.rope_scale,
                    attention.head_dim,
                    attention.rope_half,
                    n_head,
                    n,
                )?;
                apply_mrope_rows(
                    cuda,
                    k_normed,
                    &attention.rope_inv_freq,
                    pos_thw,
                    axis_map,
                    attention.rope_scale,
                    attention.head_dim,
                    attention.rope_half,
                    attention.kv_heads,
                    n,
                )?;
            }
            if let Some((beta, original_max)) = attention.llama4_query_scale
                && (start_pos + n) as i64 > original_max
            {
                scale_rows_llama4(cuda, q_normed, n, n, q_dim, start_pos, beta, original_max)?;
            }
        }
        CudaBatchTarget::BidirectionalBlock {
            pos_start,
            block_len,
            guided,
            use_dev_pos,
            ..
        } => {
            let _prep_range = span!(
                cuda,
                Op::QkNormRope,
                cost::qk_prep(attention, n, n_head),
                "L{layer} qk_prep_block [{n}x{}]",
                n_head + attention.kv_heads
            );
            let dev_step_meta = if *use_dev_pos {
                Some(step_meta.ok_or_else(|| {
                    shape(
                        "prefill attention",
                        "dev-pos bidirectional block requires step_meta",
                    )
                })?)
            } else {
                None
            };
            if *guided {
                let half_q = block_len * q_dim;
                let half_kv = block_len * kv_stride;
                run_qk_prep_block(
                    cuda,
                    attention,
                    q,
                    q_normed,
                    k,
                    k_normed,
                    n_head,
                    *pos_start,
                    eps,
                    dev_step_meta,
                    *block_len,
                )?;
                let q_in2 = q.view(half_q, half_q)?;
                let mut q_out2 = q_normed.view(half_q, half_q)?;
                let k_in2 = k.view(half_kv, half_kv)?;
                let mut k_out2 = k_normed.view(half_kv, half_kv)?;
                run_qk_prep_block(
                    cuda,
                    attention,
                    &q_in2,
                    &mut q_out2,
                    &k_in2,
                    &mut k_out2,
                    n_head,
                    *pos_start,
                    eps,
                    dev_step_meta,
                    *block_len,
                )?;
            } else {
                run_qk_prep_block(
                    cuda,
                    attention,
                    q,
                    q_normed,
                    k,
                    k_normed,
                    n_head,
                    *pos_start,
                    eps,
                    dev_step_meta,
                    n,
                )?;
            }
            if let Some((beta, original_max)) = attention.llama4_query_scale {
                if let Some(meta) = dev_step_meta {
                    scale_rows_llama4_dev(
                        cuda,
                        q_normed,
                        n,
                        *block_len,
                        q_dim,
                        meta,
                        beta,
                        original_max,
                    )?;
                } else if (*pos_start + *block_len) as i64 > original_max {
                    scale_rows_llama4(
                        cuda,
                        q_normed,
                        n,
                        *block_len,
                        q_dim,
                        *pos_start,
                        beta,
                        original_max,
                    )?;
                }
            }
        }
        CudaBatchTarget::CommitAndBidirectionalBlock {
            commit_len,
            pos_start,
            block_len,
            guided,
        } => {
            let _prep_range = span!(
                cuda,
                Op::QkNormRope,
                cost::qk_prep(attention, n, n_head),
                "L{layer} qk_prep_commit_block [{n}x{}]",
                n_head + attention.kv_heads
            );
            let commit_q_len = commit_len * q_dim;
            let commit_kv_len = commit_len * kv_stride;
            let denoise_rows = if *guided { block_len * 2 } else { *block_len };
            let denoise_pos = *pos_start + *commit_len;

            // Prefix (commit) rows at pos_start.
            let rope_start_pos = super::effective_rope_pos(*pos_start, rope_delta)?;
            let q_in_pre = q.view(0, commit_q_len)?;
            let mut q_out_pre = q_normed.view(0, commit_q_len)?;
            let k_in_pre = k.view(0, commit_kv_len)?;
            let mut k_out_pre = k_normed.view(0, commit_kv_len)?;
            run_qk_prep_block(
                cuda,
                attention,
                &q_in_pre,
                &mut q_out_pre,
                &k_in_pre,
                &mut k_out_pre,
                n_head,
                rope_start_pos,
                eps,
                None,
                *commit_len,
            )?;
            if let Some((beta, original_max)) = attention.llama4_query_scale
                && (*pos_start + *commit_len) as i64 > original_max
            {
                scale_rows_llama4(
                    cuda,
                    &mut q_out_pre,
                    *commit_len,
                    *commit_len,
                    q_dim,
                    *pos_start,
                    beta,
                    original_max,
                )?;
            }

            // Denoise rows at pos_start + commit_len (both CFG halves when guided).
            let rope_denoise_pos = super::effective_rope_pos(denoise_pos, rope_delta)?;
            if *guided {
                let half_q = block_len * q_dim;
                let half_kv = block_len * kv_stride;
                for h in 0..2 {
                    let q_in_h = q.view(commit_q_len + h * half_q, half_q)?;
                    let mut q_out_h = q_normed.view(commit_q_len + h * half_q, half_q)?;
                    let k_in_h = k.view(commit_kv_len + h * half_kv, half_kv)?;
                    let mut k_out_h = k_normed.view(commit_kv_len + h * half_kv, half_kv)?;
                    run_qk_prep_block(
                        cuda,
                        attention,
                        &q_in_h,
                        &mut q_out_h,
                        &k_in_h,
                        &mut k_out_h,
                        n_head,
                        rope_denoise_pos,
                        eps,
                        None,
                        *block_len,
                    )?;
                }
            } else {
                let denoise_q_len = denoise_rows * q_dim;
                let denoise_kv_len = denoise_rows * kv_stride;
                let q_in_d = q.view(commit_q_len, denoise_q_len)?;
                let mut q_out_d = q_normed.view(commit_q_len, denoise_q_len)?;
                let k_in_d = k.view(commit_kv_len, denoise_kv_len)?;
                let mut k_out_d = k_normed.view(commit_kv_len, denoise_kv_len)?;
                run_qk_prep_block(
                    cuda,
                    attention,
                    &q_in_d,
                    &mut q_out_d,
                    &k_in_d,
                    &mut k_out_d,
                    n_head,
                    rope_denoise_pos,
                    eps,
                    None,
                    denoise_rows,
                )?;
            }
            if let Some((beta, original_max)) = attention.llama4_query_scale
                && (denoise_pos + *block_len) as i64 > original_max
            {
                let mut q_out_d = q_normed.view(commit_q_len, denoise_rows * q_dim)?;
                scale_rows_llama4(
                    cuda,
                    &mut q_out_d,
                    denoise_rows,
                    *block_len,
                    q_dim,
                    denoise_pos,
                    beta,
                    original_max,
                )?;
            }
        }
        CudaBatchTarget::Decode { seqs } => {
            let has_bias = attention.q_bias.is_some() || (owns_kv && attention.k_bias.is_some());
            let bias_range = has_bias.then(|| {
                span!(
                    cuda,
                    Op::QkNormRope,
                    cost::read_write(n, q_dim + if owns_kv { kv_stride } else { 0 }),
                    "L{layer} qk_bias [{n} rows]"
                )
            });
            if let Some(bias) = &attention.q_bias {
                add_bias_rows(cuda, q, bias, n, q_dim)?;
            }
            if owns_kv && let Some(bias) = &attention.k_bias {
                add_bias_rows(cuda, k, bias, n, kv_stride)?;
            }
            drop(bias_range);
            let norm_range = span!(
                cuda,
                Op::QkNormRope,
                cost::read_write(n, q_dim + if owns_kv { kv_stride } else { 0 }),
                "L{layer} qk_norm [{n}x{}]",
                n_head + if owns_kv { attention.kv_heads } else { 0 }
            );
            match &attention.q_norm {
                Some(norm) => {
                    rmsnorm_rows(cuda, q_normed, q, norm, eps, attention.head_dim, n * n_head)?
                }
                None => q.copy_device_range(cuda, q_normed, 0, q, 0, n * q_dim)?,
            }
            if owns_kv {
                match &attention.k_norm {
                    Some(norm) => rmsnorm_rows(
                        cuda,
                        k_normed,
                        k,
                        norm,
                        eps,
                        attention.head_dim,
                        n * attention.kv_heads,
                    )?,
                    None => k.copy_device_range(cuda, k_normed, 0, k, 0, n * kv_stride)?,
                }
            }
            drop(norm_range);
            let _rope_range = span!(
                cuda,
                Op::QkNormRope,
                cost::read_write(n, q_dim + if owns_kv { kv_stride } else { 0 }),
                "L{layer} rope [{n}x{}]",
                n_head + if owns_kv { attention.kv_heads } else { 0 }
            );
            if attention.apply_rope && attention.rope_half > 0 {
                for (row, seq) in seqs.iter().enumerate() {
                    let mut q_view = q_normed.view(row * q_dim, q_dim)?;
                    apply_rope_rows(
                        cuda,
                        &mut q_view,
                        &attention.rope_inv_freq,
                        seq.pos as i32,
                        attention.rope_scale,
                        attention.head_dim,
                        attention.rope_half,
                        n_head,
                        1,
                    )?;
                    if owns_kv {
                        let mut k_view = k_normed.view(row * kv_stride, kv_stride)?;
                        apply_rope_rows(
                            cuda,
                            &mut k_view,
                            &attention.rope_inv_freq,
                            seq.pos as i32,
                            attention.rope_scale,
                            attention.head_dim,
                            attention.rope_half,
                            attention.kv_heads,
                            1,
                        )?;
                    }
                }
            }
            if let Some((beta, original_max)) = attention.llama4_query_scale {
                for (row, seq) in seqs.iter().enumerate() {
                    let factor = llama4_scale_at(beta, original_max, seq.pos);
                    if factor != 1.0 {
                        let mut q_view = q_normed.view(row * q_dim, q_dim)?;
                        scale_f32_in_place_n(cuda, &mut q_view, factor, q_dim)?;
                    }
                }
            }
        }
    }

    // The weightless V head norm runs through the per-head kernel with a vector
    // of ones; the cache stores its output.
    if owns_kv && let (Some(ones), Some(v_normed)) = (&attention.v_ones, v_normed.as_mut()) {
        let _range = span!(
            cuda,
            Op::QkNormRope,
            cost::read_write(n, kv_stride),
            "L{layer} v_norm [{n}x{}]",
            attention.kv_heads
        );
        rmsnorm_rows(
            cuda,
            v_normed,
            v,
            ones,
            eps,
            attention.head_dim,
            n * attention.kv_heads,
        )?;
    }
    let v: &DeviceBuffer = match (owns_kv, &attention.v_ones, v_normed.as_ref()) {
        (true, Some(_), Some(normed)) => normed,
        _ => v,
    };

    let sparse_qsa = attention.qsa_indexer.as_deref().and_then(|qsa| {
        let keep = qsa.budget / qsa.compress_ratio;
        let last_pos = start_pos + n - 1;
        let complete_last = (last_pos + 1) / qsa.compress_ratio;
        (complete_last > keep).then_some(qsa)
    });
    let is_fp4 = match &target {
        CudaBatchTarget::Decode { seqs } => seqs
            .first()
            .and_then(|s| s.kv.get(kv_idx))
            .and_then(Option::as_ref)
            .is_some_and(|c| matches!(c.storage, DeviceKvStorage::Fp4 { .. })),
        _ => matches!(cache.storage, DeviceKvStorage::Fp4 { .. }),
    };
    let uses_ranges_only = !matches!(
        target,
        CudaBatchTarget::Decode { .. }
            | CudaBatchTarget::BidirectionalBlock { .. }
            | CudaBatchTarget::CommitAndBidirectionalBlock { .. }
    ) && sparse_qsa.is_none()
        && ranges.is_some()
        && attention.window == 0;
    let rotate_fp4 = is_fp4
        && !matches!(
            target,
            CudaBatchTarget::BidirectionalBlock { .. }
                | CudaBatchTarget::CommitAndBidirectionalBlock { .. }
        )
        && !uses_ranges_only;
    if rotate_fp4 {
        hadamard_heads(cuda, q_normed, n * n_head, attention.head_dim, true)?;
    }

    if let CudaBatchTarget::Decode { seqs } = target {
        for (row, seq) in seqs.iter_mut().enumerate() {
            let seq_cache = seq.kv[kv_idx]
                .as_mut()
                .ok_or_else(|| shape("step_batch", format!("layer {layer}: no KV cache")))?;
            let pos = seq.pos;
            if !owns_kv {
                attend_row_split(
                    cuda,
                    attention,
                    seq_cache,
                    &mut row_scratch.attn_splits,
                    None,
                    pos,
                    row,
                    n_head,
                    softcap,
                    q_normed,
                    attn,
                )?;
                continue;
            }
            let selected_len = if let Some(qsa) = &attention.qsa_indexer {
                let qb = qsa_batch
                    .as_mut()
                    .ok_or_else(|| shape("qsa", "missing QSA batch scratch"))?;
                let qs = row_scratch
                    .qsa
                    .as_mut()
                    .ok_or_else(|| shape("qsa", "missing QsaScratch"))?;
                qsa_decode_row(cuda, attention, qsa, qb, qs, seq_cache, row, pos, eps)?
            } else {
                None
            };
            if let Some(selected_len) = selected_len {
                let Scratch {
                    attn_splits,
                    qsa: qsa_scratch,
                    ..
                } = row_scratch;
                let qs = qsa_scratch
                    .as_mut()
                    .ok_or_else(|| shape("qsa", "missing QsaScratch"))?;
                store_and_attend_row_split(
                    cuda,
                    attention,
                    seq_cache,
                    attn_splits,
                    Some((&qs.selected_pos, selected_len)),
                    pos,
                    row,
                    n_head,
                    softcap,
                    (q_normed, k_normed, v, attn),
                )?;
            } else {
                store_and_attend_row(
                    cuda,
                    attention,
                    seq_cache,
                    row_scratch,
                    pos,
                    row,
                    n_head,
                    softcap,
                    (q_normed, k_normed, v, attn),
                )?;
            }
        }
    } else if let CudaBatchTarget::BidirectionalBlock {
        prefix_len,
        block_len,
        guided,
        use_dev_pos,
        ..
    } = target
    {
        let _attn_range = span!(
            cuda,
            Op::Attention,
            cost::attention(attention, cache, n_head, n, prefix_len, Compute::Fp32),
            "L{layer} attn sigma_block [{n}x{n_head}h d{}]",
            attention.head_dim
        );
        let prefix = sigma_prefix_from_cache(cache, prefix_len)?;
        if use_dev_pos && prefix_len > 0 {
            let meta = step_meta.ok_or_else(|| {
                shape(
                    "prefill attention",
                    "dev-pos bidirectional block requires step_meta",
                )
            })?;
            sigma_block_attention_ext(
                cuda,
                SigmaBlockAttnExtArgs {
                    q: q_normed,
                    k_blk: k_normed,
                    v_blk: v,
                    prefix,
                    out: attn,
                    block_len,
                    prefix_len: 0,
                    prefix_len_dev: Some(meta),
                    sink_logits: None,
                    sparse_indices: None,
                    sparse_len: 0,
                    guided,
                    causal_in_block: false,
                    ring: cache.ring,
                    kv_stride,
                    head_dim: attention.head_dim,
                    n_head,
                    kv_heads: attention.kv_heads,
                    scale: attention.scale,
                    softcap,
                    window: attention.window,
                },
            )?;
        } else {
            sigma_block_attention(
                cuda,
                SigmaBlockAttnArgs {
                    q: q_normed,
                    k_blk: k_normed,
                    v_blk: v,
                    prefix,
                    out: attn,
                    block_len,
                    prefix_len,
                    guided,
                    kv_stride,
                    head_dim: attention.head_dim,
                    n_head,
                    kv_heads: attention.kv_heads,
                    scale: attention.scale,
                    softcap,
                    window: attention.window,
                },
            )?;
        }
    } else if let CudaBatchTarget::CommitAndBidirectionalBlock {
        commit_len,
        pos_start,
        block_len,
        guided,
    } = target
    {
        let commit_q_len = commit_len * q_dim;
        let commit_kv_len = commit_len * kv_stride;
        let denoise_rows = if guided { block_len * 2 } else { block_len };
        let prefix_len = pos_start + commit_len;

        // 1. Causal commit rows 0..commit_len (store into KV at pos_start).
        {
            let _commit_range = span!(
                cuda,
                Op::Attention,
                cost::attention(
                    attention,
                    cache,
                    n_head,
                    commit_len,
                    pos_start,
                    Compute::Fp32
                ),
                "L{layer} attn commit_causal [{commit_len}x{n_head}h d{}]",
                attention.head_dim
            );
            let q_commit = q_normed.view(0, commit_q_len)?;
            let k_commit = k_normed.view(0, commit_kv_len)?;
            let v_commit = v.view(0, commit_kv_len)?;
            let mut attn_commit = attn.view(0, commit_q_len)?;
            let path = choose_attention_path(
                cuda, attention, cache, pos_start, commit_len, n_head, untiled,
            )?;
            if matches!(path, AttentionPath::PerRow) {
                per_row_attention(
                    cuda,
                    attention,
                    cache,
                    row_scratch,
                    pos_start,
                    commit_len,
                    n_head,
                    softcap,
                    (&q_commit, &k_commit, &v_commit, &mut attn_commit),
                )?;
            } else {
                store_kv_rows_storage(
                    cuda,
                    cache,
                    &k_commit,
                    &v_commit,
                    pos_start,
                    commit_len,
                    attention.kv_heads,
                    attention.head_dim,
                    kv_stride,
                )?;
                let tiled = matches!(path, AttentionPath::Tiled)
                    && pos_start + commit_len <= cache.cache_len;
                attend_dense_rows_from_cache(
                    cuda,
                    tiled,
                    cache,
                    &q_commit,
                    &mut attn_commit,
                    pos_start,
                    commit_len,
                    attention,
                    n_head,
                    softcap,
                )?;
            }
        }

        // 2. Bidirectional denoise rows commit_len..n attending to 0..pos_start+commit_len + self.
        let _attn_range = span!(
            cuda,
            Op::Attention,
            cost::attention(
                attention,
                cache,
                n_head,
                denoise_rows,
                prefix_len,
                Compute::Fp32
            ),
            "L{layer} attn commit_sigma_block [{denoise_rows}x{n_head}h d{}]",
            attention.head_dim
        );
        let q_blk = q_normed.view(commit_q_len, denoise_rows * q_dim)?;
        let k_blk = k_normed.view(commit_kv_len, denoise_rows * kv_stride)?;
        let v_blk = v.view(commit_kv_len, denoise_rows * kv_stride)?;
        let mut attn_blk = attn.view(commit_q_len, denoise_rows * q_dim)?;
        let prefix = sigma_prefix_from_cache(cache, prefix_len)?;
        sigma_block_attention(
            cuda,
            SigmaBlockAttnArgs {
                q: &q_blk,
                k_blk: &k_blk,
                v_blk: &v_blk,
                prefix,
                out: &mut attn_blk,
                block_len,
                prefix_len,
                guided,
                kv_stride,
                head_dim: attention.head_dim,
                n_head,
                kv_heads: attention.kv_heads,
                scale: attention.scale,
                softcap,
                window: attention.window,
            },
        )?;
    } else if let Some(qsa) = sparse_qsa {
        if cache.ring || start_pos + n > cache.cache_len {
            return Err(unsupported(format!(
                "QSA sparse selection past KV cache length {} at pos {}",
                cache.cache_len,
                start_pos + n - 1
            )));
        }
        let _attn_range = span!(
            cuda,
            Op::Attention,
            cost::attention(attention, cache, n_head, n, start_pos, Compute::Fp32),
            "L{layer} attn qsa_sparse [{n}x{n_head}h d{}]",
            attention.head_dim
        );
        let is_specache = matches!(cache.storage, DeviceKvStorage::Specache(_));
        let keep = qsa.budget / qsa.compress_ratio;
        let first_sparse_pos = (keep + 1) * qsa.compress_ratio - 1;
        let dense_end = first_sparse_pos.saturating_sub(start_pos).min(n);

        if is_specache {
            let DeviceKvStorage::Specache(sc_layer) = &mut cache.storage else {
                unreachable!("checked above");
            };
            let shared = specache
                .as_deref_mut()
                .ok_or_else(|| shape("specache", "missing shared SpeCache runtime state"))?;
            sc_layer.mirror_prefill_kv_to_host(cuda, shared, k_normed, v, start_pos, n)?;
            if sc_layer.is_identity_mapped() && start_pos + n <= sc_layer.total_slots() {
                sc_layer.seed_qsa_identity_prefill(cuda, k_normed, v, start_pos, n)?;
            } else {
                sc_layer.clear_identity_mapped();
            }
            if dense_end > 0 {
                let (Some(row_max), Some(row_sum)) =
                    (specache_row_max.as_mut(), specache_row_sum.as_mut())
                else {
                    return Err(shape("specache", "missing prefill online-softmax scratch"));
                };
                let q_dense = q_normed.view(0, dense_end * q_dim)?;
                let mut out_dense = attn.view(0, dense_end * q_dim)?;
                run_specache_prefill_dense_tiles(
                    cuda,
                    shared,
                    sc_layer,
                    attention,
                    &q_dense,
                    &mut out_dense,
                    row_max,
                    row_sum,
                    start_pos,
                    dense_end,
                    n_head,
                    softcap,
                )?;
            }
        } else {
            store_kv_rows_storage(
                cuda,
                cache,
                k_normed,
                v,
                start_pos,
                n,
                attention.kv_heads,
                attention.head_dim,
                kv_stride,
            )?;
            if dense_end > 0 {
                // The sparse suffix doesn't change causal visibility for earlier queries.
                let path = choose_attention_path(
                    cuda, attention, cache, start_pos, dense_end, n_head, untiled,
                )?;
                attend_dense_rows_from_cache(
                    cuda,
                    matches!(path, AttentionPath::Tiled),
                    cache,
                    q_normed,
                    attn,
                    start_pos,
                    dense_end,
                    attention,
                    n_head,
                    softcap,
                )?;
            }
        }
        let sparse_rows = n - dense_end;
        let qb = qsa_batch
            .as_mut()
            .ok_or_else(|| shape("qsa", "missing QSA batch scratch"))?;
        let qsa_rope_half = if qsa.apply_rope {
            attention.rope_half
        } else {
            0
        };
        qsa_prep_queries_batch(
            cuda,
            &mut qb.q_normed,
            &qb.qk,
            &qsa.q_norm,
            &attention.rope_inv_freq,
            start_pos,
            dense_end,
            sparse_rows,
            qsa.heads,
            qsa.head_dim,
            qsa_rope_half,
            attention.rope_scale,
            eps,
        )?;
        let blocks = cache
            .qsa_blocks
            .as_ref()
            .ok_or_else(|| shape("qsa", "missing qsa_blocks buffer"))?;
        let pitch = (start_pos + n) / qsa.compress_ratio;
        let stride = (keep + 1) * qsa.compress_ratio;
        let tile = (qb.keys.len() / pitch).min(qb.selected.len() / stride);
        if tile == 0 {
            return Err(shape("qsa", "selection scratch can't hold a row"));
        }
        let need_sel_host = match &cache.storage {
            DeviceKvStorage::Specache(sc_layer) => !sc_layer.is_identity_mapped(),
            _ => false,
        };
        let mut sel_host = if need_sel_host {
            vec![0i32; tile * stride]
        } else {
            Vec::new()
        };
        let mut sidecar_taps = sidecar_taps;
        let mut qsa_cap = if dense_end < n
            && let Some((cap, slot)) = sidecar_taps.as_mut()
            && cap.tap_spec.qsa_layers.contains(&layer)
            && let Some(bufs) = cap.slot_buffers_mut(*slot)
            && let Some(dst) = bufs.take_qsa_buf(layer)
        {
            let max_k = (keep + 1) * qsa.compress_ratio - 1;
            Some((dst, vec![0usize; n], max_k))
        } else {
            None
        };
        let loop_res: Result<(), DeviceError> = (|| {
            for r in (dense_end..n).step_by(tile) {
                let rows = tile.min(n - r);
                let selected = crate::qsa_select_rows(
                    cuda,
                    &mut qb.keys,
                    &mut qb.selected,
                    &qb.q_normed,
                    (r - dense_end) * qsa.heads * qsa.head_dim,
                    blocks,
                    rows,
                    start_pos + r,
                    qsa.heads,
                    qsa.head_dim,
                    keep,
                    qsa.compress_ratio,
                )?;
                if let Some((dst, row_lens, max_k)) = qsa_cap.as_mut() {
                    for local_r in 0..rows {
                        let abs_r = r + local_r;
                        let row_pos = start_pos + abs_r;
                        let complete = (row_pos + 1) / qsa.compress_ratio;
                        let row_selected_len = keep * qsa.compress_ratio
                            + ((row_pos + 1) - complete * qsa.compress_ratio);
                        copy_d2d(
                            cuda,
                            dst,
                            abs_r * *max_k,
                            selected.positions,
                            local_r * stride + 1,
                            row_selected_len,
                        )?;
                        row_lens[abs_r] = row_selected_len;
                    }
                }
                if is_specache {
                    let DeviceKvStorage::Specache(sc_layer) = &mut cache.storage else {
                        unreachable!("checked above");
                    };
                    let shared = specache.as_deref_mut().ok_or_else(|| {
                        shape("specache", "missing shared SpeCache runtime state")
                    })?;
                    sc_layer.attend_qsa_selected_batch(
                        cuda,
                        shared,
                        q_normed,
                        attn,
                        &mut row_scratch.attn_splits,
                        selected.positions,
                        &mut sel_host,
                        r,
                        rows,
                        stride,
                        q_dim,
                        n_head,
                        attention.scale,
                        softcap,
                    )?;
                } else {
                    super::attention::attend_kv_storage_mixed_opts(
                        cuda,
                        q_normed,
                        r * q_dim,
                        attn,
                        r * q_dim,
                        &mut row_scratch.attn_splits,
                        &cache.storage,
                        keep * qsa.compress_ratio - 1,
                        0,
                        None,
                        Some(selected),
                        kv_stride,
                        attention.head_dim,
                        n_head,
                        attention.kv_heads,
                        cache.cache_len,
                        false,
                        attention.scale,
                        softcap,
                        None,
                    )?;
                }
            }
            Ok(())
        })();
        if let Some((dst, row_lens, max_k)) = qsa_cap
            && let Some((cap, slot)) = sidecar_taps.as_mut()
            && let Some(bufs) = cap.slot_buffers_mut(*slot)
        {
            if loop_res.is_ok() {
                bufs.push_qsa_active(layer, dst, row_lens, max_k);
            } else {
                bufs.qsa_pool.push((layer, dst));
            }
        }
        loop_res?;
        if let DeviceKvStorage::Specache(sc_layer) = &mut cache.storage {
            sc_layer.set_len(start_pos + n);
        }
    } else if let Some(ranges_buf) = ranges
        && attention.window == 0
    {
        let _attn_range = span!(
            cuda,
            Op::Attention,
            cost::attention(attention, cache, n_head, n, start_pos, Compute::Fp32),
            "L{layer} attn decision_ranges [{n}x{n_head}h d{}]",
            attention.head_dim
        );
        crate::attention_ranges_f32(
            cuda,
            q_normed,
            k_normed,
            v,
            attn,
            ranges_buf,
            n,
            attention.head_dim,
            n_head,
            attention.kv_heads,
            attention.scale,
            softcap,
        )?;
    } else if matches!(cache.storage, DeviceKvStorage::Specache(_)) {
        let sc_cost = cost::attention(attention, cache, n_head, n, start_pos, Compute::Fp32);
        let _attn_range = span!(
            cuda,
            Op::Attention,
            sc_cost,
            "L{layer} attn specache_tiled [{n}x{n_head}h d{}]",
            attention.head_dim
        );
        let DeviceKvStorage::Specache(sc_layer) = &mut cache.storage else {
            unreachable!("checked above");
        };
        let shared =
            specache.ok_or_else(|| shape("specache", "missing shared SpeCache runtime state"))?;
        let (Some(row_max), Some(row_sum)) = (specache_row_max.as_mut(), specache_row_sum.as_mut())
        else {
            return Err(shape("specache", "missing prefill online-softmax scratch"));
        };
        run_specache_prefill_attention(
            cuda, shared, sc_layer, attention, q_normed, k_normed, v, attn, row_max, row_sum,
            start_pos, n, n_head, softcap,
        )?;
    } else {
        let path = choose_attention_path(cuda, attention, cache, start_pos, n, n_head, untiled)?;
        let path_name = match path {
            AttentionPath::Tiled => "tiled",
            AttentionPath::BatchRows => "batch_rows",
            AttentionPath::PerRow => "per_row",
        };
        let unit = match path {
            AttentionPath::Tiled => Compute::TensorF16,
            _ => Compute::Fp32,
        };
        let attn_range = span!(
            cuda,
            Op::Attention,
            cost::attention(attention, cache, n_head, n, start_pos, unit),
            "L{layer} attn {path_name} [{n}x{n_head}h d{}]",
            attention.head_dim
        );
        match path {
            AttentionPath::Tiled => match &mut cache.storage {
                DeviceKvStorage::F16 {
                    k: cache_k,
                    v: cache_v,
                } => {
                    attention_prefill_f16(
                        cuda,
                        q_normed,
                        Some(k_normed),
                        Some(v),
                        cache_k,
                        cache_v,
                        attn,
                        n,
                        start_pos,
                        kv_stride,
                        attention.head_dim,
                        n_head,
                        attention.kv_heads,
                        cache.cache_len,
                        attention.scale,
                        softcap,
                        attention.window,
                        PrefillBias::default(),
                    )?;
                    // The store must follow the launch: it reads the chunk's own
                    // positions from `k_normed`/`v`, older ones from the cache.
                    let row0 = n.saturating_sub(cache.cache_len);
                    store_kv_f16_rows(
                        cuda,
                        cache_k,
                        cache_v,
                        k_normed,
                        v,
                        start_pos,
                        row0,
                        n,
                        kv_stride,
                        cache.cache_len,
                    )?;
                }
                DeviceKvStorage::Q8 {
                    k: cache_k,
                    k_scales,
                    v: cache_v,
                    v_scales,
                    blocks_per_row,
                } if start_pos + n > cache.cache_len => {
                    let staging = q8_ring
                        .as_mut()
                        .ok_or_else(|| shape("prefill attention", "missing q8 ring staging"))?;
                    attention_prefill_q8_ring(
                        cuda,
                        q_normed,
                        k_normed,
                        v,
                        cache_k,
                        cache_v,
                        k_scales,
                        v_scales,
                        staging,
                        attn,
                        n,
                        start_pos,
                        kv_stride,
                        attention.head_dim,
                        n_head,
                        attention.kv_heads,
                        cache.cache_len,
                        *blocks_per_row,
                        attention.scale,
                        softcap,
                        attention.window,
                        PrefillBias::default(),
                    )?;
                }
                DeviceKvStorage::Q8 { .. } => {
                    store_kv_rows_storage(
                        cuda,
                        cache,
                        k_normed,
                        v,
                        start_pos,
                        n,
                        attention.kv_heads,
                        attention.head_dim,
                        kv_stride,
                    )?;
                    attend_dense_rows_from_cache(
                        cuda, true, cache, q_normed, attn, start_pos, n, attention, n_head, softcap,
                    )?;
                }
                DeviceKvStorage::Fp4 {
                    k: cache_k,
                    k_scales,
                    v: cache_v,
                    v_scales,
                    ..
                } if start_pos + n > cache.cache_len => {
                    let staging = fp4_ring
                        .as_mut()
                        .ok_or_else(|| shape("prefill attention", "missing fp4 ring staging"))?;
                    attention_prefill_fp4_ring(
                        cuda,
                        q_normed,
                        k_normed,
                        v,
                        cache_k,
                        cache_v,
                        k_scales,
                        v_scales,
                        staging,
                        attn,
                        n,
                        start_pos,
                        kv_stride,
                        attention.head_dim,
                        n_head,
                        attention.kv_heads,
                        cache.cache_len,
                        attention.scale,
                        softcap,
                        attention.window,
                        PrefillBias::default(),
                    )?;
                }
                DeviceKvStorage::Fp4 { .. } => {
                    store_kv_rows_storage(
                        cuda,
                        cache,
                        k_normed,
                        v,
                        start_pos,
                        n,
                        attention.kv_heads,
                        attention.head_dim,
                        kv_stride,
                    )?;
                    attend_dense_rows_from_cache(
                        cuda, true, cache, q_normed, attn, start_pos, n, attention, n_head, softcap,
                    )?;
                }
                DeviceKvStorage::Specache(_) => unreachable!("handled above"),
            },
            AttentionPath::BatchRows => {
                store_kv_rows_storage(
                    cuda,
                    cache,
                    k_normed,
                    v,
                    start_pos,
                    n,
                    attention.kv_heads,
                    attention.head_dim,
                    kv_stride,
                )?;
                attend_dense_rows_from_cache(
                    cuda, false, cache, q_normed, attn, start_pos, n, attention, n_head, softcap,
                )?;
            }
            AttentionPath::PerRow => {
                per_row_attention(
                    cuda,
                    attention,
                    cache,
                    row_scratch,
                    start_pos,
                    n,
                    n_head,
                    softcap,
                    (q_normed, k_normed, v, attn),
                )?;
            }
        }
        drop(attn_range);
    }

    if rotate_fp4 {
        hadamard_heads(cuda, attn, n * n_head, attention.head_dim, false)?;
    }

    let gated = attention.gate.is_some() || attention.fused_q_gate;
    let gate_range = gated.then(|| {
        span!(
            cuda,
            Op::Attention,
            cost::elementwise(n * q_dim, 3),
            "L{layer} attn_gate [{n}x{q_dim}]"
        )
    });
    if let Some(gate_weight) = &attention.gate {
        // `normed` and `scratch` are untouched since the Q/K/V/QSA projections,
        // so `project_again` reuses the already-staged activations.
        gemm.project_again(Op::QkvProj, scratch, gate_weight, normed, gate, n)?;
    }
    if attention.gate.is_some() || attention.fused_q_gate {
        attn_gate_scale(
            cuda,
            attn,
            gate,
            n,
            q_dim,
            n_head,
            attention.head_dim,
            attention.gate_per_head,
        )?;
    }
    drop(gate_range);
    gemm.project(Op::OProj, scratch, &attention.wo, attn, proj, n)
}

/// Advances one sequence's QSA indexer state for a decode-batch row and
/// returns the selected sparse length when the row is past the dense budget.
/// The selection itself is left in `qs.selected_pos`.
#[allow(clippy::too_many_arguments)]
fn qsa_decode_row(
    cuda: &Cuda,
    attention: &DeviceAttention,
    qsa: &DeviceQsaIndexer,
    qb: &QsaBatchScratch,
    qs: &mut QsaScratch,
    cache: &mut DeviceKv,
    row: usize,
    pos: usize,
    eps: f32,
) -> Result<Option<usize>, DeviceError> {
    let keep = qsa.budget / qsa.compress_ratio;
    let complete = (pos + 1) / qsa.compress_ratio;
    let rope_half = if qsa.apply_rope {
        attention.rope_half
    } else {
        0
    };
    let qk_stride = (qsa.heads + 1) * qsa.head_dim;
    let inv_freq = (rope_half > 0).then_some(&*attention.rope_inv_freq);
    let (Some(tail), Some(blocks)) = (&mut cache.qsa_tail, &mut cache.qsa_blocks) else {
        return Err(shape("qsa", "missing qsa_tail or qsa_blocks buffer"));
    };
    let max_blocks = blocks.len() / qsa.head_dim.max(1);
    if complete <= keep {
        if cache.cache_len > qsa.budget {
            let qk_row = qb.qk.view(row * qk_stride, qk_stride)?;
            crate::qsa_step_tail_compress(
                cuda,
                tail,
                blocks,
                &qk_row,
                &qsa.k_norm,
                inv_freq,
                pos,
                None,
                qsa.heads,
                qsa.head_dim,
                qsa.compress_ratio,
                rope_half,
                attention.rope_scale,
                eps,
                max_blocks,
            )?;
        }
        return Ok(None);
    }
    if cache.ring || pos >= cache.cache_len {
        return Err(unsupported(format!(
            "QSA sparse selection past KV cache length {} at pos {pos}",
            cache.cache_len
        )));
    }
    let qk_row = qb.qk.view(row * qk_stride, qk_stride)?;
    crate::qsa_prep_queries_batch(
        cuda,
        &mut qs.q_normed,
        &qk_row,
        &qsa.q_norm,
        &attention.rope_inv_freq,
        pos,
        0,
        1,
        qsa.heads,
        qsa.head_dim,
        rope_half,
        attention.rope_scale,
        eps,
    )?;
    crate::qsa_step_tail_compress(
        cuda,
        tail,
        blocks,
        &qk_row,
        &qsa.k_norm,
        inv_freq,
        pos,
        None,
        qsa.heads,
        qsa.head_dim,
        qsa.compress_ratio,
        rope_half,
        attention.rope_scale,
        eps,
        max_blocks,
    )?;
    crate::qsa_score_blocks_u64_at(
        cuda,
        &mut qs.keys,
        &qs.q_normed,
        0,
        blocks,
        qsa.heads,
        qsa.head_dim,
        complete,
    )?;
    let selected_len = crate::qsa_select_positions(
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
    Ok(Some(selected_len))
}

/// Store and attend one row at a time, in position order. A row's store can
/// overwrite a slot an earlier row still reads, so the order is the contract.
/// The kernels take whole buffers, so each row travels through one-row
/// staging buffers from the model's reusable decode scratch.
#[allow(clippy::too_many_arguments)]
fn store_and_attend_row(
    cuda: &Cuda,
    attention: &DeviceAttention,
    cache: &mut DeviceKv,
    row_scratch: &mut Scratch,
    pos: usize,
    row: usize,
    n_head: usize,
    softcap: f32,
    (q_normed, k_normed, v, attn): (
        &DeviceBuffer,
        &DeviceBuffer,
        &DeviceBuffer,
        &mut DeviceBuffer,
    ),
) -> Result<(), DeviceError> {
    let Scratch { attn_splits, .. } = row_scratch;
    store_and_attend_row_split(
        cuda,
        attention,
        cache,
        attn_splits,
        None,
        pos,
        row,
        n_head,
        softcap,
        (q_normed, k_normed, v, attn),
    )
}

#[allow(clippy::too_many_arguments)]
fn store_and_attend_row_split(
    cuda: &Cuda,
    attention: &DeviceAttention,
    cache: &mut DeviceKv,
    splits_row: &mut crate::AttentionSplits,
    selected: Option<(&DeviceBuffer, usize)>,
    pos: usize,
    row: usize,
    n_head: usize,
    softcap: f32,
    (q_normed, k_normed, v, attn): (
        &DeviceBuffer,
        &DeviceBuffer,
        &DeviceBuffer,
        &mut DeviceBuffer,
    ),
) -> Result<(), DeviceError> {
    let kv_stride = attention.kv_stride;
    let k_row = k_normed.view(row * kv_stride, kv_stride)?;
    let v_row = v.view(row * kv_stride, kv_stride)?;
    let cache_pos = pos % cache.cache_len;
    match &mut cache.storage {
        DeviceKvStorage::F16 {
            k: cache_k,
            v: cache_v,
        } => {
            store_kv_f16_row(cuda, cache_k, &k_row, cache_pos, kv_stride)?;
            store_kv_f16_row(cuda, cache_v, &v_row, cache_pos, kv_stride)?;
        }
        DeviceKvStorage::Q8 {
            k: cache_k,
            k_scales,
            v: cache_v,
            v_scales,
            blocks_per_row,
        } => {
            store_kv_pairs_q8_row_broadcast(
                cuda,
                cache_k,
                k_scales,
                cache_v,
                v_scales,
                &k_row,
                &v_row,
                cache_pos,
                kv_stride,
                *blocks_per_row,
            )?;
        }
        DeviceKvStorage::Fp4 {
            k: cache_k,
            k_scales,
            v: cache_v,
            v_scales,
            ..
        } => {
            store_kv_pairs_fp4(
                cuda,
                cache_k,
                k_scales,
                cache_v,
                v_scales,
                &k_row,
                &v_row,
                None,
                cache_pos,
                attention.kv_heads,
                attention.head_dim,
                kv_stride,
            )?;
        }
        DeviceKvStorage::Specache(_) => {
            return Err(CudaError::invalid(
                "store_and_attend_row",
                "dense per-row store is not used on SpeCache layers",
            )
            .into());
        }
    }
    attend_row_split(
        cuda, attention, cache, splits_row, selected, pos, row, n_head, softcap, q_normed, attn,
    )
}

#[allow(clippy::too_many_arguments)]
fn attend_row_split(
    cuda: &Cuda,
    attention: &DeviceAttention,
    cache: &DeviceKv,
    splits_row: &mut crate::AttentionSplits,
    selected: Option<(&DeviceBuffer, usize)>,
    pos: usize,
    row: usize,
    n_head: usize,
    softcap: f32,
    q_normed: &DeviceBuffer,
    attn: &mut DeviceBuffer,
) -> Result<(), DeviceError> {
    let q_dim = n_head * attention.head_dim;
    let kv_stride = attention.kv_stride;
    if let Some((positions, selected_len)) = selected {
        super::attention::attend_kv_storage_mixed_opts(
            cuda,
            q_normed,
            row * q_dim,
            attn,
            row * q_dim,
            splits_row,
            &cache.storage,
            selected_len - 1,
            0,
            None,
            Some(crate::SelectedRows {
                positions,
                rows: 1,
                stride: 0,
                dev_sel: None,
            }),
            kv_stride,
            attention.head_dim,
            n_head,
            attention.kv_heads,
            cache.cache_len,
            false,
            attention.scale,
            softcap,
            None,
        )?;
        return Ok(());
    }
    let q_row = q_normed.view(row * q_dim, q_dim)?;
    let mut out_row = attn.view(row * q_dim, q_dim)?;
    let start = if attention.window > 0 {
        pos.saturating_sub(attention.window - 1)
    } else {
        0
    };
    match &cache.storage {
        DeviceKvStorage::F16 {
            k: cache_k,
            v: cache_v,
        } => {
            attention_inner_f16_cache(
                cuda,
                &q_row,
                cache_k,
                cache_v,
                &mut out_row,
                splits_row,
                pos,
                start,
                kv_stride,
                attention.head_dim,
                n_head,
                attention.kv_heads,
                cache.cache_len,
                cache.ring,
                attention.scale,
                softcap,
            )?;
        }
        DeviceKvStorage::Q8 {
            k: cache_k,
            k_scales,
            v: cache_v,
            v_scales,
            blocks_per_row,
        } => {
            attention_inner_mixed_cache(
                cuda,
                &q_row,
                &mut out_row,
                splits_row,
                None,
                None,
                Some(cache_k),
                Some(cache_v),
                Some(k_scales),
                Some(v_scales),
                true,
                true,
                pos,
                start,
                kv_stride,
                attention.head_dim,
                n_head,
                attention.kv_heads,
                cache.cache_len,
                *blocks_per_row,
                cache.ring,
                attention.scale,
                softcap,
            )?;
        }
        DeviceKvStorage::Fp4 {
            k: cache_k,
            k_scales,
            v: cache_v,
            v_scales,
            ..
        } => {
            crate::attention_decode_fp4_opts(
                cuda,
                &q_row,
                0,
                &mut out_row,
                0,
                splits_row,
                crate::Fp4CacheView {
                    k: cache_k,
                    v: cache_v,
                    k_scales,
                    v_scales,
                    cache_len: cache.cache_len,
                },
                Some((pos, start)),
                None,
                kv_stride,
                attention.head_dim,
                n_head,
                attention.kv_heads,
                cache.ring,
                attention.scale,
                softcap,
                crate::AttentionBiasInputs::default(),
                None,
                None,
            )?;
        }
        DeviceKvStorage::Specache(_) => {
            return Err(CudaError::invalid(
                "store_and_attend_row",
                "dense per-row store is not used on SpeCache layers",
            )
            .into());
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn per_row_attention(
    cuda: &Cuda,
    attention: &DeviceAttention,
    cache: &mut DeviceKv,
    row_scratch: &mut Scratch,
    start_pos: usize,
    n: usize,
    n_head: usize,
    softcap: f32,
    (q_normed, k_normed, v, attn): (
        &DeviceBuffer,
        &DeviceBuffer,
        &DeviceBuffer,
        &mut DeviceBuffer,
    ),
) -> Result<(), DeviceError> {
    for row in 0..n {
        store_and_attend_row(
            cuda,
            attention,
            cache,
            row_scratch,
            start_pos + row,
            row,
            n_head,
            softcap,
            (q_normed, k_normed, v, attn),
        )?;
    }
    Ok(())
}
