//! Looped and block-attention-residual decoder execution on a CUDA device.
//!
//! Layers in a block-residual stack read their attention and FFN inputs from a
//! per-token softmax over saved boundary states plus the current running state.
//! When the config declares a loop range `[loop_start, loop_end)` with more
//! than one pass, each pass owns its own KV caches and causal convolution
//! states, and passes after the first mix messages from the previous pass into
//! the layer inputs through low-rank tanh-gated controllers.

use mantle_engine::inkling::{
    AdaptiveExitRule, AdaptiveLoopStats, KvSkipPolicy, top1_and_margin, vec_l2_and_cos,
};
use mantle_engine::profile::Phase;
use mantle_engine::runtime::{
    DepthwiseConv, Instance, Layer, MessageGate, MoEExperts, MoELayer, StackedMat, StackedRows,
};

use super::cost;
use super::prefill::{Gemm, GemmScratch, PrefillStats};
use super::{
    DeviceAttention, DeviceError, DeviceFfn, DeviceKv, DeviceKvSnapshot, DeviceKvStorage,
    DeviceKvType, DeviceLayer, DeviceModel, DeviceSequenceState, GraphCache, HeadOutput,
    Int8Decode, MmaTerms, MoeBatchScratch, PhaseScope, Resident, ResidentLayout, Scratch,
    SidecarCapture, SidecarCaptureSlot, WeightCache, WeightSeen, account_weight, allocate_kv,
    allocate_kv_storage, branch_scale, check_weight_shape, ffn_quantised_width, host_embedding_row,
    layer_head_count, matvec_selected, matvec_selected_ready, push_kv_park_slices, quantised_width,
    require_device_weight, routed_activation, run_ffn, shape, try_dp4a_group, unsupported,
    upload_router_and_bias, upload_values, upload_weight,
};
use crate::moe::{
    NativeExpertWeights, RoutedActivation, RoutedScratch, TableGateUpLayout, routed_ffn,
    routed_ffn_batch,
};
use crate::profile::{Cost, Op, Stage, StageGuard, span};
use crate::{
    AttentionBiasInputs, AttentionOutEpilogue, Blas, Cuda, CudaError, DeviceBuffer,
    Fp4ChunkStaging, GemmShape, PrefillBias, Q8ChunkStaging, QuantTarget, ResidualRmsNorm,
    add_vectors_n, argmax_rows_into, attention_batch_fp4_biased, attention_batch_mixed_biased,
    attention_decode_mixed_biased, attention_decode_mixed_biased_dev,
    attention_decode_mixed_biased_epilogue, attention_decode_mixed_biased_masked,
    attention_prefill_f16, attention_prefill_f16_supported, attention_prefill_fp4,
    attention_prefill_fp4_ring, attention_prefill_q8, attention_prefill_q8_ring,
    block_residual_multi, block_residual_multi_into, block_residual_rmsnorm_quant,
    causal_short_conv_dynamic_in_place, causal_short_conv_static_in_place,
    causal_short_conv_static_residual, convert_f32_to_bf16_n, decode_chunks, decode_head_warps,
    hadamard_heads, hadamard_out_epilogue, inkling_local_qkvr_prep_store_q8,
    l2_clip_headwise_in_place, l2_clip_log_scale_headwise_in_place,
    l2_clip_log_scale_headwise_in_place_dev, log_scale_positions_in_place, logit_softcap,
    logit_softcap_n, message_gate_down, message_gate_down_batch3, message_gate_up_blend,
    message_gate_up_blend_batch3, message_gate_up_blend_rmsnorm_quant, mul_sigmoid,
    mul_sigmoid_quant, rel_bias_table, rms0_concat_pair, rms0_headwise_in_place, rmsnorm,
    rmsnorm_rows, scale_f32_in_place, scale_f32_in_place_n, set_u8_at, small_bf16_matvec_f32,
    store_kv_f16_rows, store_kv_fp4_rows, store_kv_pairs_f16, store_kv_pairs_f16_dev,
    store_kv_pairs_fp4, store_kv_pairs_fp4_dev, store_kv_pairs_q8_row_broadcast,
    store_kv_pairs_q8_row_broadcast_dev, store_kv_q8_rows, supports_fused_out_gate_quant,
    tanh_gated_blend_in_place,
};

/// Unweighted RMS epsilon for block-attention residuals.
const BLOCK_RESIDUAL_EPS: f32 = 1e-6;

/// Fills `[offset..offset + len]` of a `DType::U8` device buffer asynchronously
/// on `cuda`'s stream without staging a host buffer or synchronising.
fn memset_u8_range_async(
    cuda: &Cuda,
    buf: &DeviceBuffer,
    offset: usize,
    len: usize,
    value: u8,
) -> Result<(), CudaError> {
    const OP: &str = "cudaMemsetAsync";
    if len == 0 {
        return Ok(());
    }
    let end = offset
        .checked_add(len)
        .ok_or_else(|| CudaError::invalid(OP, "range end overflows usize"))?;
    if end > buf.len() {
        return Err(CudaError::invalid(
            OP,
            format!("range {offset}..{end} exceeds u8 buffer len {}", buf.len()),
        ));
    }
    let ptr = buf.u8_ptr(OP)?;
    // SAFETY: `offset..end` was checked within `buf.len()` for a U8 buffer and
    // `cuda.stream` is live for this call.
    crate::check(
        unsafe {
            crate::ffi::cudaMemsetAsync(ptr.add(offset).cast(), value as i32, len, cuda.stream)
        },
        OP,
    )
}

/// One low-rank tanh-gated message controller on the device.
pub(super) struct DeviceMessageGate {
    down: Resident,
    forget: Resident,
    gain: Resident,
    rank: usize,
}

/// The four message controllers of a looped layer (Q, K, V, FFN).
pub(super) struct DeviceLayerControllers {
    attn: DeviceMessageGate,
    key: DeviceMessageGate,
    value: DeviceMessageGate,
    mlp: DeviceMessageGate,
}

/// Block-attention residual query rows for one layer.
pub(super) struct DeviceBlockResidual {
    attn: Option<DeviceBuffer>,
    attn_rows: usize,
    ffn: DeviceBuffer,
}

/// Relative-position attention bias parameters on the device.
pub(super) struct DeviceRelativeBias {
    w: Resident,
    clip_scale: DeviceBuffer,
    proj: DeviceBuffer,
    extent: usize,
}

/// Depthwise causal short-convolution weights on the device.
pub(super) enum DeviceDepthwiseConv {
    Static {
        weight: DeviceBuffer,
        channels: usize,
        kernel: usize,
    },
    Dynamic {
        static_w: DeviceBuffer,
        weight_proj: Resident,
        heads: usize,
        head_dim: usize,
        kernel: usize,
    },
}

impl DeviceDepthwiseConv {
    fn aux_byte_len(&self) -> usize {
        match self {
            Self::Static { weight, .. } => weight.byte_len(),
            Self::Dynamic { static_w, .. } => static_w.byte_len(),
        }
    }
}

/// Optional per-layer parameters for block-residual / looped attention stacks.
pub(super) struct DeviceBlockLayer {
    full: bool,
    block_residual: Option<DeviceBlockResidual>,
    controllers: Option<DeviceLayerControllers>,
    key_input_norm: Option<DeviceBuffer>,
    value_input_norm: Option<DeviceBuffer>,
    key_conv: Option<DeviceDepthwiseConv>,
    value_conv: Option<DeviceDepthwiseConv>,
    post_attn_conv: Option<DeviceDepthwiseConv>,
    post_ffn_conv: Option<DeviceDepthwiseConv>,
    q_l2_clip: Option<DeviceBuffer>,
    relative_bias: Option<DeviceRelativeBias>,
    attn_sink: Option<Resident>,
}

impl DeviceBlockLayer {
    pub(super) fn aux_byte_len(&self) -> usize {
        let mut total = 0usize;
        if let Some(br) = &self.block_residual {
            total += br.attn.as_ref().map_or(0, DeviceBuffer::byte_len) + br.ffn.byte_len();
        }
        total += self
            .key_input_norm
            .as_ref()
            .map_or(0, DeviceBuffer::byte_len);
        total += self
            .value_input_norm
            .as_ref()
            .map_or(0, DeviceBuffer::byte_len);
        for conv in [
            self.key_conv.as_ref(),
            self.value_conv.as_ref(),
            self.post_attn_conv.as_ref(),
            self.post_ffn_conv.as_ref(),
        ]
        .into_iter()
        .flatten()
        {
            total += conv.aux_byte_len();
        }
        total += self.q_l2_clip.as_ref().map_or(0, DeviceBuffer::byte_len);
        if let Some(rb) = &self.relative_bias {
            total += rb.clip_scale.byte_len() + rb.proj.byte_len();
        }
        total
    }
}

/// On-device native (`NVFP4` / `MXFP8`) routed mixture-of-experts FFN.
pub(super) struct NativeRoutedFfn {
    pub(super) router: DeviceBuffer,
    pub(super) bias: Option<DeviceBuffer>,
    pub(super) bias_len: usize,
    pub(super) gate_up: NativeExpertWeights,
    pub(super) down: NativeExpertWeights,
    pub(super) shared: Option<super::DeviceSharedFfn>,
    pub(super) layout: TableGateUpLayout,
    pub(super) top_k: usize,
    pub(super) route_scale: f32,
    pub(super) norm_eps: f32,
    pub(super) router_score: mantle_engine::RouterScore,
    pub(super) activation: RoutedActivation,
    pub(super) scratch: RoutedScratch,
}

impl NativeRoutedFfn {
    pub(super) fn from_moe(
        cuda: &Cuda,
        moe: &MoELayer,
        hidden: usize,
        cache: &mut WeightCache,
    ) -> Result<Self, DeviceError> {
        let MoEExperts::Stacked(stacked) = &moe.experts else {
            return Err(unsupported("on-device native MoE requires stacked experts"));
        };
        let layout = match stacked.rows {
            StackedRows::Interleaved => TableGateUpLayout::Interleaved,
            StackedRows::Halves => TableGateUpLayout::Halves,
        };
        let (StackedMat::Native(gate_up_mat), StackedMat::Native(down_mat)) =
            (&stacked.gate_up, &stacked.down)
        else {
            return Err(unsupported(
                "on-device MoE requires native NVFP4/MXFP8 experts",
            ));
        };
        let experts = stacked.experts;
        let intermediate = stacked.intermediate;
        let (router, bias, bias_len) = upload_router_and_bias(cuda, moe, experts, hidden)?;

        let gate_up = NativeExpertWeights::from_payload(
            cuda,
            gate_up_mat.layout.format,
            [
                gate_up_mat.layout.experts,
                gate_up_mat.layout.rows,
                gate_up_mat.layout.cols,
            ],
            gate_up_mat.raw(),
        )?;
        let down = NativeExpertWeights::from_payload(
            cuda,
            down_mat.layout.format,
            [
                down_mat.layout.experts,
                down_mat.layout.rows,
                down_mat.layout.cols,
            ],
            down_mat.raw(),
        )?;
        let shared = moe
            .shared
            .as_ref()
            .map(|s| super::DeviceSharedFfn::from_shared(cuda, s, hidden, cache))
            .transpose()?;
        let activation = routed_activation(moe.activation);
        let scratch = RoutedScratch::new(cuda, experts, moe.top_k, intermediate, hidden)?;
        Ok(Self {
            router,
            bias,
            bias_len,
            gate_up,
            down,
            shared,
            layout,
            top_k: moe.top_k,
            route_scale: moe.route_scale,
            norm_eps: moe.norm_eps,
            router_score: moe.router_score,
            activation,
            scratch,
        })
    }

    pub(super) fn router_address(&self) -> usize {
        self.router.address()
    }

    pub(super) fn byte_len(&self) -> usize {
        self.router.byte_len()
            + self.bias.as_ref().map_or(0, DeviceBuffer::byte_len)
            + self.gate_up.byte_len()
            + self.down.byte_len()
            + self
                .shared
                .as_ref()
                .map_or(0, super::DeviceSharedFfn::aux_byte_len)
            + self.scratch.byte_len()
    }

    pub(super) fn run(
        &mut self,
        cuda: &Cuda,
        blas: &Blas,
        mode: Int8Decode,
        input: &DeviceBuffer,
        out: &mut DeviceBuffer,
    ) -> Result<(), DeviceError> {
        let accumulate = if let Some(shared) = &mut self.shared {
            shared.run(cuda, blas, mode, input, out, None)?;
            true
        } else {
            false
        };
        routed_ffn(
            cuda,
            blas,
            input,
            &self.router,
            self.bias.as_ref(),
            self.bias_len,
            &self.gate_up,
            &self.down,
            self.top_k,
            self.route_scale,
            self.norm_eps,
            self.router_score,
            self.layout,
            self.activation,
            &mut self.scratch,
            out,
            accumulate,
        )?;
        Ok(())
    }

    pub(super) fn run_batch(
        &mut self,
        gemm: &Gemm,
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
        routed_ffn_batch(
            gemm.cuda,
            gemm.blas,
            input,
            &self.router,
            self.bias.as_ref(),
            self.bias_len,
            &self.gate_up,
            &self.down,
            self.top_k,
            self.route_scale,
            self.norm_eps,
            self.router_score,
            self.layout,
            self.activation,
            &mut moe_scratch.native,
            out,
            n,
            accumulate,
        )?;
        Ok(())
    }

    pub(super) fn batch_shape(&self) -> (usize, usize, usize, usize) {
        (
            self.gate_up.experts(),
            self.top_k,
            self.down.cols(),
            self.down.rows(),
        )
    }
}

/// Whether `moe` can execute natively on the GPU without `host_routed_experts`.
pub(super) fn supports_native_device_moe(moe: &MoELayer, hidden: usize) -> bool {
    let experts = moe.experts.len();
    if hidden == 0
        || experts == 0
        || moe.top_k == 0
        || moe.top_k > experts
        || moe.router.rows() != experts
        || moe.router.cols() != hidden
        || super::require_device_embedding(&moe.router).is_err()
        || (!moe.expert_bias.is_empty() && moe.expert_bias.len() != experts)
    {
        return false;
    }
    if moe.shared.is_some() && !super::supports_device_shared_ffn(moe, hidden) {
        return false;
    }
    matches!(
        &moe.experts,
        MoEExperts::Stacked(stacked)
            if stacked.intermediate > 0
                && matches!(
                    (&stacked.gate_up, &stacked.down),
                    (StackedMat::Native(gu), StackedMat::Native(dn))
                        if gu.layout.rows == 2 * stacked.intermediate
                            && gu.layout.cols == hidden
                            && dn.layout.rows == hidden
                            && dn.layout.cols == stacked.intermediate
                )
    )
}

/// Planned device bytes for one [`NativeRoutedFfn`].
pub(super) fn planned_native_moe_bytes(
    moe: &MoELayer,
    hidden: usize,
) -> Result<(usize, usize), DeviceError> {
    let MoEExperts::Stacked(stacked) = &moe.experts else {
        return Err(unsupported("on-device native MoE requires stacked experts"));
    };
    let (StackedMat::Native(gu), StackedMat::Native(dn)) = (&stacked.gate_up, &stacked.down) else {
        return Err(unsupported(
            "on-device MoE requires native NVFP4/MXFP8 experts",
        ));
    };
    let experts = stacked.experts;
    let intermediate = stacked.intermediate;
    let top_k = moe.top_k;
    let router_bytes = super::router_planned_bytes(moe, experts, hidden);
    let bias_bytes = if moe.expert_bias.is_empty() {
        0
    } else {
        moe.expert_bias.len() * 4
    };
    let weights_bytes = NativeExpertWeights::planned_bytes(&gu.layout)
        + NativeExpertWeights::planned_bytes(&dn.layout);
    let (shared_bytes, shared_tensors) = moe.shared.as_ref().map_or((0, 0), |s| {
        super::DeviceSharedFfn::planned_aux_bytes(s, hidden)
    });
    let scratch_bytes = RoutedScratch::planned_bytes(experts, top_k, intermediate, hidden);
    let tensors = 2 + usize::from(!moe.expert_bias.is_empty()) + shared_tensors;
    Ok((
        router_bytes + bias_bytes + weights_bytes + shared_bytes + scratch_bytes,
        tensors,
    ))
}

/// Whether `instance` uses the block-attention-residual / looped decoder path.
pub(super) fn is_block_residual_model(instance: &Instance) -> bool {
    if super::latent_loop::is_latent_loop_model(instance) {
        return false;
    }
    instance.config.block_residual_layers > 0
        || instance.attention_residual_output_query.is_some()
        || instance.config.loop_passes_max > 1
        || instance.config.loop_layer_start != instance.config.loop_layer_end
}

/// Resolves the number of loop passes to allocate and run.
pub(super) fn resolve_loop_passes(
    instance: &Instance,
    requested: Option<usize>,
) -> Result<usize, DeviceError> {
    if super::latent_loop::is_latent_loop_model(instance) {
        return super::latent_loop::resolve_latent_loop_passes(instance, requested);
    }
    let config = &instance.config;
    let looped = config.loop_layer_start < config.loop_layer_end;
    if !looped {
        if let Some(p) = requested
            && p != 1
        {
            return Err(unsupported(format!(
                "loop_passes {p} requested for a non-looped model"
            )));
        }
        return Ok(1);
    }
    let max_passes = config.loop_passes_max.max(1);
    let passes = requested.unwrap_or(max_passes);
    if passes == 0 || passes > max_passes {
        return Err(unsupported(format!(
            "loop_passes {passes} outside 1..={max_passes}"
        )));
    }
    Ok(passes)
}

/// Number of execution visits for layer `index`.
pub(super) fn layer_visit_count(instance: &Instance, index: usize, passes: usize) -> usize {
    let layers = instance.layers.len();
    let start = instance.config.loop_layer_start.min(layers);
    let end = instance.config.loop_layer_end.min(layers);
    if index >= start && index < end {
        passes
    } else {
        1
    }
}

/// Maximum number of saved boundary rows in the block-residual stack.
fn max_block_rows(instance: &Instance) -> usize {
    let block = instance.config.block_residual_layers.max(1);
    instance.layers.len().div_ceil(block).max(1)
}

/// Per-`(layer, visit)` state: one KV cache and up to 4 causal short-conv states.
pub(super) struct DeviceVisitState {
    kv: DeviceKv,
    /// Optional per-slot validity mask (`1` = populated, `0` = skipped) for
    /// adaptive loop early-exit under `KvSkipPolicy::MaskedSkip`.
    kv_valid: Option<DeviceBuffer>,
    /// `[key_conv, value_conv, post_attn_conv, post_ffn_conv]`, oldest first.
    conv: [Option<DeviceBuffer>; 4],
    /// Channel widths per conv slot (`0` when absent).
    conv_channels: [usize; 4],
    /// Optional `[pre_state | verify_batch_inputs]` buffers for exact conv rollback.
    conv_rollback: [Option<DeviceBuffer>; 4],
}

/// Optional target-side capture and rollback configuration for MTP speculation.
#[derive(Clone, Copy)]
pub(super) struct LoopedVerifyConfig<'a> {
    pub(super) tap_visit_ids: &'a [usize],
    pub(super) tap_cap: usize,
    pub(super) max_verify_batch: usize,
}

/// On-device hidden-state tap buffer for looped Inkling MTP drafting.
pub(super) struct DeviceLoopedTaps {
    /// Slot index per `exec_visit` in `0..=total_visits`, or `usize::MAX` if untapped.
    slots: Vec<usize>,
    /// `[num_taps, cap, hidden]` f32 buffer on device.
    buf: DeviceBuffer,
    cap: usize,
    hidden: usize,
    rows: usize,
}

impl DeviceLoopedTaps {
    fn new(
        cuda: &Cuda,
        visit_ids: &[usize],
        total_visits: usize,
        cap: usize,
        hidden: usize,
    ) -> Result<Self, DeviceError> {
        let mut slots = vec![usize::MAX; total_visits + 1];
        for (slot, &id) in visit_ids.iter().enumerate() {
            if id > total_visits {
                return Err(shape(
                    "looped taps",
                    format!("visit id {id} exceeds total visits {total_visits}"),
                ));
            }
            if slots[id] != usize::MAX {
                return Err(shape("looped taps", format!("duplicate tap visit id {id}")));
            }
            slots[id] = slot;
        }
        let buf = cuda.alloc_f32(visit_ids.len() * cap * hidden)?;
        Ok(Self {
            slots,
            buf,
            cap,
            hidden,
            rows: 0,
        })
    }

    fn byte_len(&self) -> usize {
        self.buf.byte_len()
    }

    fn wants(&self, exec_visit: usize) -> bool {
        self.slots
            .get(exec_visit)
            .is_some_and(|&slot| slot != usize::MAX)
    }

    fn record(
        &mut self,
        cuda: &Cuda,
        exec_visit: usize,
        src: &DeviceBuffer,
        n: usize,
    ) -> Result<(), DeviceError> {
        let Some(&slot) = self.slots.get(exec_visit) else {
            return Ok(());
        };
        if slot == usize::MAX || n == 0 {
            return Ok(());
        }
        if n > self.cap {
            return Err(shape(
                "looped taps",
                format!("chunk of {n} rows exceeds tap capacity {}", self.cap),
            ));
        }
        copy_d2d(
            cuda,
            &self.buf,
            slot * self.cap * self.hidden,
            src,
            0,
            n * self.hidden,
        )?;
        self.rows = n;
        Ok(())
    }
}

/// Planned device scratch bytes for looped tap capture, conv rollback buffers,
/// and batched verify logits.
pub(super) fn planned_looped_verify_scratch_bytes(
    instance: &Instance,
    passes: usize,
    cfg: LoopedVerifyConfig<'_>,
) -> usize {
    let hidden = instance.config.embedding_length;
    let vocab = instance.config.vocab_size;
    let tap_bytes = cfg.tap_visit_ids.len() * cfg.tap_cap * hidden * 4;
    let logits_bytes = cfg.max_verify_batch * vocab * 4;
    let argmax_bytes = cfg.max_verify_batch * 4;
    let mut rollback_bytes = 0usize;
    for (index, layer) in instance.layers.iter().enumerate() {
        let visits = layer_visit_count(instance, index, passes);
        let per_visit: usize = [
            &layer.key_conv,
            &layer.value_conv,
            &layer.post_attn_conv,
            &layer.post_ffn_conv,
        ]
        .into_iter()
        .flatten()
        .map(|conv| {
            let state_len = conv.state_len();
            if state_len == 0 {
                0
            } else {
                (state_len + cfg.max_verify_batch * conv.channels()) * 4
            }
        })
        .sum();
        rollback_bytes += visits * per_visit;
    }
    tap_bytes + logits_bytes + argmax_bytes + rollback_bytes
}

impl DeviceVisitState {
    pub(super) fn kv_byte_len(&self) -> usize {
        self.kv.byte_len()
    }
}

/// Per-token device scratch buffers for the block-residual / looped path.
pub(super) struct LoopedScratch {
    layer_input: DeviceBuffer,
    residual: DeviceBuffer,
    q_input: DeviceBuffer,
    k_input: DeviceBuffer,
    v_input: DeviceBuffer,
    q_normed: DeviceBuffer,
    k_normed: DeviceBuffer,
    v_normed: DeviceBuffer,
    rel: DeviceBuffer,
    sinks: DeviceBuffer,
    dynamic_row: DeviceBuffer,
    block_rows: DeviceBuffer,
    pre_hidden: DeviceBuffer,
    previous_rows: DeviceBuffer,
    previous_hidden: DeviceBuffer,
    message_out: DeviceBuffer,
    gate_concat: DeviceBuffer,
    gate_rank: DeviceBuffer,
    gate_forget: DeviceBuffer,
    gate_gain: DeviceBuffer,
    mlp_input: DeviceBuffer,
    mlp_normed: DeviceBuffer,
    max_rows: usize,
}

impl LoopedScratch {
    fn sizes(instance: &Instance) -> LoopedScratchSizes {
        let hidden = instance.config.embedding_length;
        let max_heads = instance
            .layers
            .iter()
            .map(|l| layer_head_count(instance, l))
            .max()
            .unwrap_or(instance.head_count)
            .max(1);
        let d_rel = instance.config.d_rel.max(1);
        let max_rel = max_heads * d_rel;
        let max_dynamic = instance
            .layers
            .iter()
            .flat_map(|l| {
                [
                    &l.key_conv,
                    &l.value_conv,
                    &l.post_attn_conv,
                    &l.post_ffn_conv,
                ]
            })
            .flatten()
            .filter_map(|c| match c {
                DepthwiseConv::Dynamic(d) => Some(d.heads * d.kernel),
                DepthwiseConv::Static(_) => None,
            })
            .max()
            .unwrap_or(1)
            .max(1);
        let max_rank = instance
            .layers
            .iter()
            .filter_map(|l| l.controllers.as_ref())
            .map(|c| c.attn.down.rows())
            .max()
            .unwrap_or(1)
            .max(1);
        let max_rows = max_block_rows(instance);
        LoopedScratchSizes {
            hidden,
            max_heads,
            max_rel,
            max_dynamic,
            max_rank,
            max_rows,
        }
    }

    pub(super) fn planned_bytes(instance: &Instance) -> usize {
        let s = Self::sizes(instance);
        let exact_elems = s.hidden // layer_input
            + s.hidden // residual
            + s.hidden // q_input
            + s.hidden // k_input
            + s.hidden // v_input
            + s.hidden // q_normed
            + s.hidden // k_normed
            + s.hidden // v_normed
            + s.max_rel // rel
            + s.max_heads // sinks
            + s.max_dynamic // dynamic_row
            + s.max_rows * s.hidden // block_rows
            + s.hidden // pre_hidden
            + s.max_rows * s.hidden // previous_rows
            + s.hidden // previous_hidden
            + 4 * s.hidden // message_out
            + 2 * s.hidden // gate_concat
            + 3 * s.max_rank // gate_rank
            + s.hidden // gate_forget
            + s.hidden // gate_gain
            + s.hidden // mlp_input
            + s.hidden; // mlp_normed
        exact_elems * 4
    }

    fn new(cuda: &Cuda, instance: &Instance) -> Result<Self, DeviceError> {
        let s = Self::sizes(instance);
        Ok(Self {
            layer_input: cuda.alloc_f32(s.hidden)?,
            residual: cuda.alloc_f32(s.hidden)?,
            q_input: cuda.alloc_f32(s.hidden)?,
            k_input: cuda.alloc_f32(s.hidden)?,
            v_input: cuda.alloc_f32(s.hidden)?,
            q_normed: cuda.alloc_f32(s.hidden)?,
            k_normed: cuda.alloc_f32(s.hidden)?,
            v_normed: cuda.alloc_f32(s.hidden)?,
            rel: cuda.alloc_f32(s.max_rel)?,
            sinks: cuda.alloc_f32(s.max_heads)?,
            dynamic_row: cuda.alloc_f32(s.max_dynamic)?,
            block_rows: cuda.alloc_f32(s.max_rows * s.hidden)?,
            pre_hidden: cuda.alloc_f32(s.hidden)?,
            previous_rows: cuda.alloc_f32(s.max_rows * s.hidden)?,
            previous_hidden: cuda.alloc_f32(s.hidden)?,
            message_out: cuda.alloc_f32(4 * s.hidden)?,
            gate_concat: cuda.alloc_f32(2 * s.hidden)?,
            gate_rank: cuda.alloc_f32(3 * s.max_rank)?,
            gate_forget: cuda.alloc_f32(s.hidden)?,
            gate_gain: cuda.alloc_f32(s.hidden)?,
            mlp_input: cuda.alloc_f32(s.hidden)?,
            mlp_normed: cuda.alloc_f32(s.hidden)?,
            max_rows: s.max_rows,
        })
    }

    pub(super) fn byte_len(&self) -> usize {
        self.layer_input.byte_len()
            + self.residual.byte_len()
            + self.q_input.byte_len()
            + self.k_input.byte_len()
            + self.v_input.byte_len()
            + self.q_normed.byte_len()
            + self.k_normed.byte_len()
            + self.v_normed.byte_len()
            + self.rel.byte_len()
            + self.sinks.byte_len()
            + self.dynamic_row.byte_len()
            + self.block_rows.byte_len()
            + self.pre_hidden.byte_len()
            + self.previous_rows.byte_len()
            + self.previous_hidden.byte_len()
            + self.message_out.byte_len()
            + self.gate_concat.byte_len()
            + self.gate_rank.byte_len()
            + self.gate_forget.byte_len()
            + self.gate_gain.byte_len()
            + self.mlp_input.byte_len()
            + self.mlp_normed.byte_len()
    }
}

struct LoopedScratchSizes {
    hidden: usize,
    max_heads: usize,
    max_rel: usize,
    max_dynamic: usize,
    max_rank: usize,
    max_rows: usize,
}

pub(super) struct LoopedCheckpoint {
    conv: Vec<Vec<[Option<Vec<u8>>; 4]>>,
    kv_valid: Vec<(usize, usize, Vec<u8>)>,
    ring_kv: Vec<(usize, usize, DeviceKvSnapshot)>,
}

/// Per-`(layer, visit)` mutable state owned by one [`DeviceSequenceState`].
pub(super) struct DeviceLoopedVisitSeqState {
    pub(super) kv: DeviceKv,
    pub(super) kv_valid: Option<DeviceBuffer>,
    pub(super) conv: [Option<DeviceBuffer>; 4],
}

fn push_visit_park_layout(
    kv: &DeviceKv,
    kv_valid: Option<&DeviceBuffer>,
    conv: &[Option<DeviceBuffer>; 4],
    pos: usize,
    push: &mut impl FnMut(&DeviceBuffer, usize) -> Result<(), DeviceError>,
) -> Result<(), DeviceError> {
    push_kv_park_slices(kv, pos, push)?;
    if let Some(valid) = kv_valid {
        push(valid, valid.byte_len())?;
    }
    for buf in conv.iter().flatten() {
        push(buf, buf.byte_len())?;
    }
    Ok(())
}

/// Complete per-sequence mutable state for a block-residual / looped decoder.
pub(super) struct DeviceLoopedSeqState {
    pub(super) visits: Vec<Vec<DeviceLoopedVisitSeqState>>,
}

impl DeviceLoopedSeqState {
    pub(super) fn has_recurrent(&self) -> bool {
        self.visits
            .iter()
            .flatten()
            .any(|v| v.kv_valid.is_some() || v.conv.iter().any(Option::is_some))
    }

    pub(super) fn reset_recurrent(&mut self, cuda: &Cuda) -> Result<(), DeviceError> {
        for visit in self.visits.iter_mut().flatten() {
            for buf in visit.conv.iter_mut().flatten() {
                scale_f32_in_place(cuda, buf, 0.0)?;
            }
            if let Some(valid) = &mut visit.kv_valid {
                let ones = vec![1u8; valid.len()];
                valid.upload_bytes(cuda, &ones)?;
            }
        }
        Ok(())
    }

    pub(super) fn check_restore_context(&self, pos: usize) -> Result<(), DeviceError> {
        for visit in self.visits.iter().flatten() {
            if !visit.kv.ring && pos > visit.kv.cache_len {
                return Err(DeviceError::ContextExceeded {
                    pos: pos - 1,
                    max: visit.kv.cache_len,
                });
            }
        }
        Ok(())
    }

    pub(super) fn walk_park_layout(
        &self,
        pos: usize,
        push: &mut impl FnMut(&DeviceBuffer, usize) -> Result<(), DeviceError>,
    ) -> Result<(), DeviceError> {
        for visit in self.visits.iter().flatten() {
            push_visit_park_layout(&visit.kv, visit.kv_valid.as_ref(), &visit.conv, pos, push)?;
        }
        Ok(())
    }
}

struct LoopedDecodeCache {
    cap: usize,
    batch: LoopedBatch,
    logits: DeviceBuffer,
}

/// Model-level state for a block-residual / looped decoder on the device.
pub(super) struct DeviceLooped {
    passes: usize,
    loop_start: usize,
    loop_end: usize,
    block_residual_layers: usize,
    d_rel: usize,
    qk_l2_clip_threshold: f32,
    rel_l2_clip_threshold: f32,
    log_scaling_alpha: f32,
    log_scaling_n_floor: usize,
    embedding_norm: Option<DeviceBuffer>,
    output_residual_query: DeviceBuffer,
    /// Four query rows (`[4 * hidden]`) per layer in `loop_start..loop_end`.
    message_queries: Vec<DeviceBuffer>,
    visits: Vec<Vec<DeviceVisitState>>,
    scratch: LoopedScratch,
    taps: Option<DeviceLoopedTaps>,
    verify_logits: Option<DeviceBuffer>,
    verify_argmax: Option<DeviceBuffer>,
    verify_batch: Option<Box<LoopedBatch>>,
    prefill_batch: Option<Box<LoopedBatch>>,
    decode_batch: Option<Box<LoopedDecodeCache>>,
    max_verify_batch: usize,
    verify_start: Option<usize>,
    verify_len: usize,
    ring_saved: Vec<super::prefill::RingRows>,
    adaptive: Option<(AdaptiveExitRule, KvSkipPolicy)>,
    adaptive_stats: AdaptiveLoopStats,
}

/// A looped decoder with its context-independent state resident and no KV
/// caches yet.
pub(super) struct LoopedStatic {
    passes: usize,
    loop_start: usize,
    loop_end: usize,
    block_residual_layers: usize,
    d_rel: usize,
    qk_l2_clip_threshold: f32,
    rel_l2_clip_threshold: f32,
    log_scaling_alpha: f32,
    log_scaling_n_floor: usize,
    embedding_norm: Option<DeviceBuffer>,
    output_residual_query: DeviceBuffer,
    message_queries: Vec<DeviceBuffer>,
    /// Per layer and visit, the four short-conv states.
    conv: Vec<Vec<[Option<DeviceBuffer>; 4]>>,
    conv_channels: Vec<Vec<[usize; 4]>>,
    conv_rollback: Vec<Vec<[Option<DeviceBuffer>; 4]>>,
    scratch: LoopedScratch,
    taps: Option<DeviceLoopedTaps>,
    verify_logits: Option<DeviceBuffer>,
    verify_argmax: Option<DeviceBuffer>,
    max_verify_batch: usize,
}

impl LoopedStatic {
    /// Bytes of the aux tensors and conv states.
    pub(super) fn aux_byte_len(&self) -> usize {
        self.embedding_norm
            .as_ref()
            .map_or(0, DeviceBuffer::byte_len)
            + self.output_residual_query.byte_len()
            + self
                .message_queries
                .iter()
                .map(DeviceBuffer::byte_len)
                .sum::<usize>()
            + self
                .conv
                .iter()
                .flatten()
                .flatten()
                .flatten()
                .map(DeviceBuffer::byte_len)
                .sum::<usize>()
    }

    pub(super) fn scratch_byte_len(&self) -> usize {
        let rollback_bytes: usize = self
            .conv_rollback
            .iter()
            .flatten()
            .flatten()
            .flatten()
            .map(DeviceBuffer::byte_len)
            .sum();
        self.scratch.byte_len()
            + self.taps.as_ref().map_or(0, DeviceLoopedTaps::byte_len)
            + self
                .verify_logits
                .as_ref()
                .map_or(0, DeviceBuffer::byte_len)
            + self
                .verify_argmax
                .as_ref()
                .map_or(0, DeviceBuffer::byte_len)
            + rollback_bytes
    }

    /// Allocates one KV cache per layer visit for `max_context` positions.
    pub(super) fn with_kv(
        self,
        cuda: &Cuda,
        instance: &Instance,
        max_context: usize,
        kv_type: DeviceKvType,
        extra_ring: usize,
    ) -> Result<DeviceLooped, DeviceError> {
        let mut visits = Vec::with_capacity(self.conv.len());
        for (index, ((layer, layer_conv), (layer_ch, layer_rb))) in instance
            .layers
            .iter()
            .zip(self.conv)
            .zip(self.conv_channels.into_iter().zip(self.conv_rollback))
            .enumerate()
        {
            let mut layer_visits = Vec::with_capacity(layer_conv.len());
            for ((conv, conv_channels), conv_rollback) in
                layer_conv.into_iter().zip(layer_ch).zip(layer_rb)
            {
                let kv = allocate_kv(cuda, layer, max_context, kv_type, true, extra_ring)?
                    .ok_or_else(|| unsupported(format!("layer {index}: missing KV cache")))?;
                layer_visits.push(DeviceVisitState {
                    kv,
                    kv_valid: None,
                    conv,
                    conv_channels,
                    conv_rollback,
                });
            }
            visits.push(layer_visits);
        }
        Ok(DeviceLooped {
            passes: self.passes,
            loop_start: self.loop_start,
            loop_end: self.loop_end,
            block_residual_layers: self.block_residual_layers,
            d_rel: self.d_rel,
            qk_l2_clip_threshold: self.qk_l2_clip_threshold,
            rel_l2_clip_threshold: self.rel_l2_clip_threshold,
            log_scaling_alpha: self.log_scaling_alpha,
            log_scaling_n_floor: self.log_scaling_n_floor,
            embedding_norm: self.embedding_norm,
            output_residual_query: self.output_residual_query,
            message_queries: self.message_queries,
            visits,
            scratch: self.scratch,
            taps: self.taps,
            verify_logits: self.verify_logits,
            verify_argmax: self.verify_argmax,
            verify_batch: None,
            prefill_batch: None,
            decode_batch: None,
            max_verify_batch: self.max_verify_batch,
            verify_start: None,
            verify_len: 0,
            ring_saved: Vec::new(),
            adaptive: None,
            adaptive_stats: AdaptiveLoopStats::default(),
        })
    }
}

impl DeviceLooped {
    pub(super) fn total_visits(&self, layer_count: usize) -> usize {
        let loop_start = self.loop_start.min(layer_count);
        let loop_end = self.loop_end.min(layer_count);
        layer_count + loop_end.saturating_sub(loop_start) * self.passes.saturating_sub(1)
    }

    pub(super) fn clear_verify_state(&mut self) {
        self.verify_start = None;
        self.verify_len = 0;
        self.ring_saved.clear();
    }

    /// Releases cached verify and batched-decode scratch so a subsequent
    /// prompt prefill does not hold two `LoopedBatch` allocations at once.
    pub(super) fn evict_idle_batches(&mut self) -> bool {
        let had_any = self.verify_batch.is_some()
            || self.prefill_batch.is_some()
            || self.decode_batch.is_some()
            || !self.ring_saved.is_empty();
        self.verify_batch = None;
        self.prefill_batch = None;
        self.decode_batch = None;
        self.ring_saved.clear();
        had_any
    }

    pub(super) fn prepare_verify(
        &mut self,
        cuda: &Cuda,
        layers: &[DeviceLayer],
        max_verify_batch: usize,
        vocab: usize,
    ) -> Result<(), DeviceError> {
        if max_verify_batch == 0 {
            return Ok(());
        }
        for (layer, layer_visits) in layers.iter().zip(&mut self.visits) {
            let convs = [
                layer.block.as_ref().and_then(|b| b.key_conv.as_ref()),
                layer.block.as_ref().and_then(|b| b.value_conv.as_ref()),
                layer.block.as_ref().and_then(|b| b.post_attn_conv.as_ref()),
                layer.block.as_ref().and_then(|b| b.post_ffn_conv.as_ref()),
            ];
            for visit in layer_visits {
                for slot in 0..4 {
                    let Some(st) = &visit.conv[slot] else {
                        continue;
                    };
                    let ch = convs[slot]
                        .map(|c| match c {
                            DeviceDepthwiseConv::Static { channels, .. } => *channels,
                            DeviceDepthwiseConv::Dynamic {
                                heads, head_dim, ..
                            } => heads * head_dim,
                        })
                        .unwrap_or(visit.conv_channels[slot]);
                    let need = st.len() + max_verify_batch * ch;
                    if visit.conv_rollback[slot]
                        .as_ref()
                        .is_none_or(|rb| rb.len() < need)
                    {
                        visit.conv_rollback[slot] = Some(cuda.alloc_f32(need)?);
                    }
                }
            }
        }
        let need_logits = max_verify_batch * vocab;
        if self
            .verify_logits
            .as_ref()
            .is_none_or(|buf| buf.len() < need_logits)
        {
            self.verify_logits = Some(cuda.alloc_f32(need_logits)?);
        }
        if self
            .verify_argmax
            .as_ref()
            .is_none_or(|buf| buf.len() < max_verify_batch)
        {
            self.verify_argmax = Some(cuda.alloc_i32(max_verify_batch)?);
        }
        if self
            .verify_batch
            .as_ref()
            .is_some_and(|b| b.cap < max_verify_batch)
        {
            self.verify_batch = None;
        }
        self.max_verify_batch = self.max_verify_batch.max(max_verify_batch);
        Ok(())
    }
    pub(super) fn new_sequence_state(
        &self,
        cuda: &Cuda,
        kv_type: DeviceKvType,
    ) -> Result<DeviceLoopedSeqState, DeviceError> {
        let mut visits = Vec::with_capacity(self.visits.len());
        for layer_visits in &self.visits {
            let mut seq_layer = Vec::with_capacity(layer_visits.len());
            for src in layer_visits {
                let kv = DeviceKv {
                    storage: allocate_kv_storage(
                        cuda,
                        kv_type,
                        src.kv.cache_len,
                        src.kv.kv_stride,
                    )?,
                    kv_stride: src.kv.kv_stride,
                    cache_len: src.kv.cache_len,
                    ring: src.kv.ring,
                    qsa_tail: None,
                    qsa_blocks: None,
                };
                let kv_valid = match &src.kv_valid {
                    Some(v) => {
                        let buf = cuda.alloc_u8(v.len())?;
                        buf.upload_bytes(cuda, &vec![1u8; v.len()])?;
                        Some(buf)
                    }
                    None => None,
                };
                let mut conv: [Option<DeviceBuffer>; 4] = [None, None, None, None];
                for slot in 0..4 {
                    if let Some(src_buf) = &src.conv[slot] {
                        let mut buf = cuda.alloc_f32(src_buf.len())?;
                        scale_f32_in_place(cuda, &mut buf, 0.0)?;
                        conv[slot] = Some(buf);
                    }
                }
                seq_layer.push(DeviceLoopedVisitSeqState { kv, kv_valid, conv });
            }
            visits.push(seq_layer);
        }
        Ok(DeviceLoopedSeqState { visits })
    }

    pub(super) fn validate_sequence_state(
        &self,
        op: &str,
        state: &DeviceLoopedSeqState,
    ) -> Result<(), DeviceError> {
        if state.visits.len() != self.visits.len() {
            return Err(shape(
                op,
                format!(
                    "expected {} looped layer states, got {}",
                    self.visits.len(),
                    state.visits.len()
                ),
            ));
        }
        for (i, (want_visits, got_visits)) in
            self.visits.iter().zip(state.visits.iter()).enumerate()
        {
            if want_visits.len() != got_visits.len() {
                return Err(shape(op, format!("layer {i}: looped visit count mismatch")));
            }
            for (want, got) in want_visits.iter().zip(got_visits.iter()) {
                if want.kv.kv_stride != got.kv.kv_stride
                    || want.kv.cache_len != got.kv.cache_len
                    || want.kv.ring != got.kv.ring
                {
                    return Err(shape(op, format!("layer {i}: looped KV shape mismatch")));
                }
                if want.kv_valid.is_some() != got.kv_valid.is_some() {
                    return Err(shape(op, format!("layer {i}: looped kv_valid mismatch")));
                }
                for slot in 0..4 {
                    match (&want.conv[slot], &got.conv[slot]) {
                        (Some(w), Some(g)) if w.len() == g.len() => {}
                        (None, None) => {}
                        _ => {
                            return Err(shape(
                                op,
                                format!("layer {i}: looped conv slot {slot} mismatch"),
                            ));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    pub(super) fn check_live_restore_context(&self, pos: usize) -> Result<(), DeviceError> {
        for visit in self.visits.iter().flatten() {
            if !visit.kv.ring && pos > visit.kv.cache_len {
                return Err(DeviceError::ContextExceeded {
                    pos: pos - 1,
                    max: visit.kv.cache_len,
                });
            }
        }
        Ok(())
    }

    pub(super) fn walk_live_park_layout(
        &self,
        pos: usize,
        push: &mut impl FnMut(&DeviceBuffer, usize) -> Result<(), DeviceError>,
    ) -> Result<(), DeviceError> {
        for visit in self.visits.iter().flatten() {
            push_visit_park_layout(&visit.kv, visit.kv_valid.as_ref(), &visit.conv, pos, push)?;
        }
        Ok(())
    }

    pub(super) fn swap_sequence_state(&mut self, state: &mut DeviceLoopedSeqState) {
        for (model_visits, seq_visits) in self.visits.iter_mut().zip(state.visits.iter_mut()) {
            for (model_v, seq_v) in model_visits.iter_mut().zip(seq_visits.iter_mut()) {
                std::mem::swap(&mut model_v.kv, &mut seq_v.kv);
                std::mem::swap(&mut model_v.kv_valid, &mut seq_v.kv_valid);
                std::mem::swap(&mut model_v.conv, &mut seq_v.conv);
            }
        }
    }

    /// Uploads everything that does not depend on the context. The KV caches
    /// follow in [`LoopedStatic::with_kv`], once the context is chosen from the
    /// memory that is actually left.
    pub(super) fn build_static(
        cuda: &Cuda,
        instance: &Instance,
        passes: usize,
        verify_cfg: Option<LoopedVerifyConfig<'_>>,
    ) -> Result<LoopedStatic, DeviceError> {
        let config = &instance.config;
        let hidden = config.embedding_length;
        let layers = instance.layers.len();
        let loop_start = config.loop_layer_start.min(layers);
        let loop_end = config.loop_layer_end.min(layers);

        let embedding_norm = match &instance.embedding_norm {
            Some(norm) => Some(upload_values(cuda, norm)?),
            None => None,
        };
        let output_query = instance
            .attention_residual_output_query
            .as_ref()
            .ok_or_else(|| unsupported("block-residual model has no final output query"))?;
        let output_residual_query = upload_values(cuda, output_query)?;

        let mut message_queries = Vec::new();
        if let Some(mq) = &instance.message_queries {
            let loop_len = loop_end.saturating_sub(loop_start);
            message_queries.reserve(loop_len);
            for loop_idx in 0..loop_len {
                let start = loop_idx * 4 * hidden;
                let end = start + 4 * hidden;
                let slice = mq.values.get(start..end).ok_or_else(|| {
                    shape(
                        "message_queries",
                        "message queries shorter than loop layers",
                    )
                })?;
                message_queries.push(cuda.alloc_from(slice)?);
            }
        }

        let alloc_conv =
            |conv: &Option<DepthwiseConv>| -> Result<Option<DeviceBuffer>, DeviceError> {
                let Some(conv) = conv else {
                    return Ok(None);
                };
                let state_len = conv.state_len();
                if state_len == 0 {
                    return Ok(None);
                }
                Ok(Some(cuda.alloc_from(&vec![0.0f32; state_len])?))
            };
        let max_verify_batch = verify_cfg.map_or(0, |c| c.max_verify_batch);
        let alloc_rollback =
            |conv: &Option<DepthwiseConv>| -> Result<Option<DeviceBuffer>, DeviceError> {
                if max_verify_batch == 0 {
                    return Ok(None);
                }
                let Some(conv) = conv else {
                    return Ok(None);
                };
                let state_len = conv.state_len();
                if state_len == 0 {
                    return Ok(None);
                }
                Ok(Some(cuda.alloc_f32(
                    state_len + max_verify_batch * conv.channels(),
                )?))
            };
        let mut conv = Vec::with_capacity(layers);
        let mut conv_channels = Vec::with_capacity(layers);
        let mut conv_rollback = Vec::with_capacity(layers);
        for (index, layer) in instance.layers.iter().enumerate() {
            let count = layer_visit_count(instance, index, passes);
            let ch = [
                layer.key_conv.as_ref().map_or(0, DepthwiseConv::channels),
                layer.value_conv.as_ref().map_or(0, DepthwiseConv::channels),
                layer
                    .post_attn_conv
                    .as_ref()
                    .map_or(0, DepthwiseConv::channels),
                layer
                    .post_ffn_conv
                    .as_ref()
                    .map_or(0, DepthwiseConv::channels),
            ];
            let mut layer_conv = Vec::with_capacity(count);
            let mut layer_ch = Vec::with_capacity(count);
            let mut layer_rb = Vec::with_capacity(count);
            for _ in 0..count {
                layer_conv.push([
                    alloc_conv(&layer.key_conv)?,
                    alloc_conv(&layer.value_conv)?,
                    alloc_conv(&layer.post_attn_conv)?,
                    alloc_conv(&layer.post_ffn_conv)?,
                ]);
                layer_ch.push(ch);
                layer_rb.push([
                    alloc_rollback(&layer.key_conv)?,
                    alloc_rollback(&layer.value_conv)?,
                    alloc_rollback(&layer.post_attn_conv)?,
                    alloc_rollback(&layer.post_ffn_conv)?,
                ]);
            }
            conv.push(layer_conv);
            conv_channels.push(layer_ch);
            conv_rollback.push(layer_rb);
        }

        let total_visits = layers + loop_end.saturating_sub(loop_start) * passes.saturating_sub(1);
        let (taps, verify_logits, verify_argmax) = match verify_cfg {
            Some(cfg) => (
                Some(DeviceLoopedTaps::new(
                    cuda,
                    cfg.tap_visit_ids,
                    total_visits,
                    cfg.tap_cap,
                    hidden,
                )?),
                Some(cuda.alloc_f32(cfg.max_verify_batch * config.vocab_size)?),
                Some(cuda.alloc_i32(cfg.max_verify_batch)?),
            ),
            None => (None, None, None),
        };

        let scratch = LoopedScratch::new(cuda, instance)?;
        Ok(LoopedStatic {
            passes,
            loop_start,
            loop_end,
            block_residual_layers: config.block_residual_layers.max(1),
            d_rel: config.d_rel,
            qk_l2_clip_threshold: config.qk_l2_clip_threshold,
            rel_l2_clip_threshold: config.rel_l2_clip_threshold,
            log_scaling_alpha: config.log_scaling_alpha,
            log_scaling_n_floor: config.log_scaling_n_floor,
            embedding_norm,
            output_residual_query,
            message_queries,
            conv,
            conv_channels,
            conv_rollback,
            scratch,
            taps,
            verify_logits,
            verify_argmax,
            max_verify_batch,
        })
    }

    pub(super) fn embedding_norm_buf(&self) -> Option<&DeviceBuffer> {
        self.embedding_norm.as_ref()
    }

    pub(super) fn taps_buf(&self) -> Option<(&DeviceBuffer, usize, usize)> {
        self.taps.as_ref().map(|t| (&t.buf, t.cap, t.rows))
    }

    pub(super) fn has_taps(&self) -> bool {
        self.taps.is_some()
    }

    pub(super) fn has_adaptive(&self) -> bool {
        self.adaptive.is_some()
    }

    pub(super) fn adaptive_stats(&self) -> &AdaptiveLoopStats {
        &self.adaptive_stats
    }

    pub(super) fn reset_adaptive_stats(&mut self) {
        self.adaptive_stats = AdaptiveLoopStats::default();
    }

    pub(super) fn set_adaptive(
        &mut self,
        cuda: &Cuda,
        config: Option<(AdaptiveExitRule, KvSkipPolicy)>,
    ) -> Result<(), DeviceError> {
        if let Some((_, policy)) = config {
            match policy {
                KvSkipPolicy::MaskedSkip | KvSkipPolicy::UnmaskedSkip => {}
                KvSkipPolicy::CopyForwardShift | KvSkipPolicy::CopyForwardFull => {
                    return Err(unsupported(
                        "CUDA adaptive loop depth supports masked or unmasked KV skip policy",
                    ));
                }
            }
            if policy == KvSkipPolicy::MaskedSkip {
                self.ensure_kv_valid(cuda)?;
            }
        }
        self.adaptive = config;
        Ok(())
    }

    fn ensure_kv_valid(&mut self, cuda: &Cuda) -> Result<(), DeviceError> {
        let loop_start = self.loop_start.min(self.visits.len());
        let loop_end = self.loop_end.min(self.visits.len());
        for layer_visits in &mut self.visits[loop_start..loop_end] {
            for visit in layer_visits.iter_mut().skip(1) {
                if visit.kv_valid.is_none() {
                    let len = visit.kv.cache_len;
                    let buf = cuda.alloc_u8(len)?;
                    memset_u8_range_async(cuda, &buf, 0, len, 1)?;
                    visit.kv_valid = Some(buf);
                }
            }
        }
        Ok(())
    }

    fn reset_kv_valid(&mut self, cuda: &Cuda) -> Result<(), DeviceError> {
        for layer_visits in &mut self.visits {
            for visit in layer_visits {
                if let Some(buf) = &visit.kv_valid {
                    memset_u8_range_async(cuda, buf, 0, buf.len(), 1)?;
                }
            }
        }
        Ok(())
    }

    /// Marks the `count` KV slots starting at `start_pos` (modulo each visit's
    /// cache length) as valid without disturbing earlier masked-out slots.
    fn mark_kv_valid_range(
        &self,
        cuda: &Cuda,
        start_pos: usize,
        count: usize,
    ) -> Result<(), DeviceError> {
        if count == 0 {
            return Ok(());
        }
        for visit in self.visits.iter().flatten() {
            let Some(buf) = &visit.kv_valid else {
                continue;
            };
            let len = buf.len();
            if len == 0 {
                continue;
            }
            if count >= len {
                memset_u8_range_async(cuda, buf, 0, len, 1)?;
            } else {
                let first = start_pos % len;
                let head = count.min(len - first);
                memset_u8_range_async(cuda, buf, first, head, 1)?;
                let tail = count - head;
                if tail > 0 {
                    memset_u8_range_async(cuda, buf, 0, tail, 1)?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn finish_decode_step(&mut self) {
        self.verify_start = None;
        self.verify_len = 0;
        if let Some(dt) = &mut self.taps {
            dt.rows = 1;
        }
    }

    pub(super) fn kv_would_overflow_ring(&self, layers: &[DeviceLayer], pos: usize) -> bool {
        for (index, layer) in layers.iter().enumerate() {
            let Some(attn) = &layer.attention else {
                continue;
            };
            if attn.window > 0 {
                continue;
            }
            if let Some(visits) = self.visits.get(index)
                && visits.iter().any(|v| v.kv.ring && pos >= v.kv.cache_len)
            {
                return true;
            }
        }
        false
    }

    pub(super) fn kv_byte_len(&self) -> usize {
        self.visits
            .iter()
            .flat_map(|v| v.iter())
            .map(DeviceVisitState::kv_byte_len)
            .sum()
    }

    pub(super) fn reset(&mut self, cuda: &Cuda) -> Result<(), DeviceError> {
        self.verify_start = None;
        self.verify_len = 0;
        self.ring_saved.clear();
        if let Some(taps) = &mut self.taps {
            taps.rows = 0;
        }
        for layer_visits in &mut self.visits {
            for visit in layer_visits {
                for state in visit.conv.iter_mut().flatten() {
                    scale_f32_in_place(cuda, state, 0.0)?;
                }
            }
        }
        self.reset_kv_valid(cuda)?;
        Ok(())
    }

    pub(super) fn has_ring_kv(&self) -> bool {
        self.visits.iter().flatten().any(|visit| visit.kv.ring)
    }

    pub(super) fn checkpoint_async(&self, cuda: &Cuda) -> Result<LoopedCheckpoint, DeviceError> {
        let mut conv = Vec::with_capacity(self.visits.len());
        let mut kv_valid = Vec::new();
        let mut ring_kv = Vec::new();
        for (l, layer_visits) in self.visits.iter().enumerate() {
            let mut layer_conv = Vec::with_capacity(layer_visits.len());
            for (v, visit) in layer_visits.iter().enumerate() {
                let mut conv_slots: [Option<Vec<u8>>; 4] = Default::default();
                for (slot, buf) in visit.conv.iter().enumerate() {
                    if let Some(buf) = buf {
                        conv_slots[slot] = Some(buf.snapshot_bytes_async(cuda)?);
                    }
                }
                layer_conv.push(conv_slots);
                if let Some(buf) = &visit.kv_valid {
                    kv_valid.push((l, v, buf.snapshot_bytes_async(cuda)?));
                }
                if visit.kv.ring {
                    ring_kv.push((
                        l,
                        v,
                        DeviceKvSnapshot::capture_async(&visit.kv.storage, cuda)?,
                    ));
                }
            }
            conv.push(layer_conv);
        }
        Ok(LoopedCheckpoint {
            conv,
            kv_valid,
            ring_kv,
        })
    }

    pub(super) fn restore_checkpoint_async(
        &mut self,
        cuda: &Cuda,
        ckpt: &LoopedCheckpoint,
    ) -> Result<(), DeviceError> {
        self.verify_start = None;
        self.verify_len = 0;
        self.ring_saved.clear();
        if let Some(taps) = &mut self.taps {
            taps.rows = 0;
        }
        for (layer_visits, saved_visits) in self.visits.iter_mut().zip(&ckpt.conv) {
            for (visit, saved) in layer_visits.iter_mut().zip(saved_visits) {
                for (dst, src) in visit.conv.iter_mut().zip(saved) {
                    if let (Some(dst), Some(src)) = (dst.as_ref(), src.as_ref()) {
                        dst.upload_bytes_at(cuda, 0, src)?;
                    }
                }
            }
        }
        if ckpt.kv_valid.is_empty() {
            self.reset_kv_valid(cuda)?;
        } else {
            for (l, v, saved) in &ckpt.kv_valid {
                if let Some(dst) = &self.visits[*l][*v].kv_valid {
                    dst.upload_bytes_at(cuda, 0, saved)?;
                }
            }
        }
        for (l, v, snap) in &ckpt.ring_kv {
            snap.restore_async(&mut self.visits[*l][*v].kv.storage, cuda)?;
        }
        Ok(())
    }
}

/// Validates block-residual / looped layer fields during `validate_supported`.
pub(super) fn validate_block_layer(
    instance: &Instance,
    index: usize,
    layer: &Layer,
    n_head: usize,
    kv_stride: usize,
) -> Result<(), DeviceError> {
    let what = |detail: &str| unsupported(format!("layer {index}: {detail}"));
    let hidden = instance.config.embedding_length;
    let br = layer
        .block_residual
        .as_ref()
        .ok_or_else(|| what("missing block-attention residual queries"))?;
    if br.ffn.len() != hidden {
        return Err(what(
            "FFN block residual query width differs from hidden size",
        ));
    }
    if let Some(attn) = &br.attn {
        if br.attn_rows != 1 && br.attn_rows != 3 {
            return Err(what("attention block residual must have 1 or 3 query rows"));
        }
        if attn.len() != br.attn_rows * hidden {
            return Err(what("attention block residual query width mismatch"));
        }
    }
    if let Some(norm) = &layer.key_input_norm
        && norm.len() != hidden
    {
        return Err(what("key input norm width differs from hidden size"));
    }
    if let Some(norm) = &layer.value_input_norm
        && norm.len() != hidden
    {
        return Err(what("value input norm width differs from hidden size"));
    }
    if let Some(q_clip) = &layer.q_l2_clip
        && q_clip.len() != n_head * layer.head_dim
    {
        return Err(what("query L2 clip scale width mismatch"));
    }
    if let Some(rb) = &layer.relative_bias {
        let d_rel = instance.config.d_rel;
        if d_rel == 0 || rb.extent == 0 {
            return Err(what("relative bias has zero width or extent"));
        }
        check_weight_shape(&rb.w, hidden, n_head * d_rel, "relative_bias.w")?;
        require_device_weight(&rb.w, &format!("layer {index} relative_bias.w"))?;
        if rb.clip_scale.len() != n_head * d_rel {
            return Err(what("relative bias clip scale width mismatch"));
        }
        if rb.proj.len() != d_rel * rb.extent {
            return Err(what("relative bias projection table size mismatch"));
        }
    }
    if let Some(sink) = &layer.attn_sink {
        check_weight_shape(sink, hidden, n_head, "attn_sink")?;
        require_device_weight(sink, &format!("layer {index} attn_sink"))?;
    }
    for (conv, expected_ch, label) in [
        (&layer.key_conv, kv_stride, "key_conv"),
        (&layer.value_conv, kv_stride, "value_conv"),
        (&layer.post_attn_conv, hidden, "post_attn_conv"),
        (&layer.post_ffn_conv, hidden, "post_ffn_conv"),
    ] {
        if let Some(conv) = conv {
            if conv.channels() != expected_ch || conv.kernel() == 0 || conv.kernel() > 16 {
                return Err(what(&format!(
                    "{label}: unsupported channels {} or kernel {}",
                    conv.channels(),
                    conv.kernel()
                )));
            }
            if let DepthwiseConv::Dynamic(dyn_conv) = conv {
                check_weight_shape(
                    &dyn_conv.weight_proj,
                    hidden,
                    dyn_conv.heads * dyn_conv.kernel,
                    label,
                )?;
                require_device_weight(&dyn_conv.weight_proj, &format!("layer {index} {label}"))?;
            }
        }
    }
    if let Some(ctrl) = &layer.controllers {
        for (gate, label) in [
            (&ctrl.attn, "ctrl.attn"),
            (&ctrl.key, "ctrl.key"),
            (&ctrl.value, "ctrl.value"),
            (&ctrl.mlp, "ctrl.mlp"),
        ] {
            let rank = gate.down.rows();
            if rank == 0 {
                return Err(what(&format!("{label}: zero gate rank")));
            }
            check_weight_shape(&gate.down, 2 * hidden, rank, label)?;
            check_weight_shape(&gate.forget, rank, hidden, label)?;
            check_weight_shape(&gate.gain, rank, hidden, label)?;
            for w in [&gate.down, &gate.forget, &gate.gain] {
                require_device_weight(w, &format!("layer {index} {label}"))?;
            }
        }
    }
    Ok(())
}

/// Accounts for all device-resident matrices belonging to block-residual /
/// looped features on `layer`.
pub(super) fn account_block_layer_weights(
    layer: &Layer,
    seen: &mut WeightSeen,
    total: &mut usize,
) -> Result<(), DeviceError> {
    if let Some(rb) = &layer.relative_bias {
        account_weight(&rb.w, seen, total)?;
    }
    if let Some(sink) = &layer.attn_sink {
        account_weight(sink, seen, total)?;
    }
    for conv in [
        &layer.key_conv,
        &layer.value_conv,
        &layer.post_attn_conv,
        &layer.post_ffn_conv,
    ]
    .into_iter()
    .flatten()
    {
        if let DepthwiseConv::Dynamic(d) = conv {
            account_weight(&d.weight_proj, seen, total)?;
        }
    }
    if let Some(ctrl) = &layer.controllers {
        for gate in [&ctrl.attn, &ctrl.key, &ctrl.value, &ctrl.mlp] {
            account_weight(&gate.down, seen, total)?;
            account_weight(&gate.forget, seen, total)?;
            account_weight(&gate.gain, seen, total)?;
        }
    }
    Ok(())
}

/// Accounts for auxiliary f32 buffers belonging to block-residual / looped
/// features (both model-level and per-layer, including per-visit conv states).
pub(super) fn planned_looped_aux_bytes(
    instance: &Instance,
    passes: usize,
) -> Result<(usize, usize), DeviceError> {
    let mut bytes = 0usize;
    let mut count = 0usize;
    let mut add = |elems: usize| -> Result<(), DeviceError> {
        bytes = bytes
            .checked_add(
                elems
                    .checked_mul(4)
                    .ok_or_else(|| shape("residency", "looped aux size overflows usize"))?,
            )
            .ok_or_else(|| shape("residency", "looped aux size overflows usize"))?;
        count += 1;
        Ok(())
    };

    if let Some(norm) = &instance.embedding_norm {
        add(norm.len())?;
    }
    if let Some(q) = &instance.attention_residual_output_query {
        add(q.len())?;
    }
    if let Some(mq) = &instance.message_queries {
        let layers = instance.layers.len();
        let loop_start = instance.config.loop_layer_start.min(layers);
        let loop_end = instance.config.loop_layer_end.min(layers);
        let hidden = instance.config.embedding_length;
        let loop_len = loop_end.saturating_sub(loop_start);
        if loop_len * 4 * hidden > mq.values.len() {
            return Err(shape(
                "message_queries",
                "message queries shorter than loop layers",
            ));
        }
        for _ in 0..loop_len {
            add(4 * hidden)?;
        }
    }
    for (index, layer) in instance.layers.iter().enumerate() {
        if let Some(br) = &layer.block_residual {
            if let Some(attn) = &br.attn {
                add(attn.len())?;
            }
            add(br.ffn.len())?;
        }
        if let Some(norm) = &layer.key_input_norm {
            add(norm.len())?;
        }
        if let Some(norm) = &layer.value_input_norm {
            add(norm.len())?;
        }
        if let Some(q_clip) = &layer.q_l2_clip {
            add(q_clip.len())?;
        }
        if let Some(rb) = &layer.relative_bias {
            add(rb.clip_scale.len())?;
            add(rb.proj.len())?;
        }
        let visits = layer_visit_count(instance, index, passes);
        for conv in [
            &layer.key_conv,
            &layer.value_conv,
            &layer.post_attn_conv,
            &layer.post_ffn_conv,
        ]
        .into_iter()
        .flatten()
        {
            let w_elems = match conv {
                DepthwiseConv::Static(k) => k.data.len(),
                DepthwiseConv::Dynamic(d) => d.static_w.len(),
            };
            add(w_elems)?;
            let state_elems = conv.state_len();
            if state_elems > 0 {
                for _ in 0..visits {
                    add(state_elems)?;
                }
            }
        }
    }
    Ok((bytes, count))
}

fn upload_gate(
    cuda: &Cuda,
    gate: &MessageGate,
    cache: &mut WeightCache,
) -> Result<DeviceMessageGate, DeviceError> {
    Ok(DeviceMessageGate {
        down: upload_weight(cuda, &gate.down, cache)?,
        forget: upload_weight(cuda, &gate.forget, cache)?,
        gain: upload_weight(cuda, &gate.gain, cache)?,
        rank: gate.down.rows(),
    })
}

fn upload_depthwise_conv(
    cuda: &Cuda,
    conv: &DepthwiseConv,
    cache: &mut WeightCache,
) -> Result<DeviceDepthwiseConv, DeviceError> {
    match conv {
        DepthwiseConv::Static(k) => Ok(DeviceDepthwiseConv::Static {
            weight: cuda.alloc_from(&k.data)?,
            channels: k.rows,
            kernel: k.cols,
        }),
        DepthwiseConv::Dynamic(d) => Ok(DeviceDepthwiseConv::Dynamic {
            static_w: cuda.alloc_from(&d.static_w)?,
            weight_proj: upload_weight(cuda, &d.weight_proj, cache)?,
            heads: d.heads,
            head_dim: d.head_dim,
            kernel: d.kernel,
        }),
    }
}

/// Uploads the optional block-residual / looped parameters of `layer`.
pub(super) fn upload_block_layer(
    cuda: &Cuda,
    layer: &Layer,
    cache: &mut WeightCache,
) -> Result<Option<Box<DeviceBlockLayer>>, DeviceError> {
    let has_any = layer.block_residual.is_some()
        || layer.controllers.is_some()
        || layer.key_input_norm.is_some()
        || layer.value_input_norm.is_some()
        || layer.key_conv.is_some()
        || layer.value_conv.is_some()
        || layer.post_attn_conv.is_some()
        || layer.post_ffn_conv.is_some()
        || layer.q_l2_clip.is_some()
        || layer.relative_bias.is_some()
        || layer.attn_sink.is_some();
    if !has_any {
        return Ok(None);
    }
    let block_residual = match &layer.block_residual {
        Some(br) => Some(DeviceBlockResidual {
            attn: match &br.attn {
                Some(attn) => Some(upload_values(cuda, attn)?),
                None => None,
            },
            attn_rows: br.attn_rows,
            ffn: upload_values(cuda, &br.ffn)?,
        }),
        None => None,
    };
    let controllers = match &layer.controllers {
        Some(c) => Some(DeviceLayerControllers {
            attn: upload_gate(cuda, &c.attn, cache)?,
            key: upload_gate(cuda, &c.key, cache)?,
            value: upload_gate(cuda, &c.value, cache)?,
            mlp: upload_gate(cuda, &c.mlp, cache)?,
        }),
        None => None,
    };
    let relative_bias = match &layer.relative_bias {
        Some(rb) => {
            let extent = rb.extent;
            let total = rb.proj.values.len();
            let d_rel = total.checked_div(extent).unwrap_or(0);
            let mut transposed = vec![0.0f32; total];
            for r in 0..d_rel {
                for dist in 0..extent {
                    transposed[dist * d_rel + r] = rb.proj.values[r * extent + dist];
                }
            }
            Some(DeviceRelativeBias {
                w: upload_weight(cuda, &rb.w, cache)?,
                clip_scale: upload_values(cuda, &rb.clip_scale)?,
                proj: cuda.alloc_from(&transposed)?,
                extent,
            })
        }
        None => None,
    };
    Ok(Some(Box::new(DeviceBlockLayer {
        full: layer.attn_type == "full_attention",
        block_residual,
        controllers,
        key_input_norm: match &layer.key_input_norm {
            Some(v) => Some(upload_values(cuda, v)?),
            None => None,
        },
        value_input_norm: match &layer.value_input_norm {
            Some(v) => Some(upload_values(cuda, v)?),
            None => None,
        },
        key_conv: match &layer.key_conv {
            Some(c) => Some(upload_depthwise_conv(cuda, c, cache)?),
            None => None,
        },
        value_conv: match &layer.value_conv {
            Some(c) => Some(upload_depthwise_conv(cuda, c, cache)?),
            None => None,
        },
        post_attn_conv: match &layer.post_attn_conv {
            Some(c) => Some(upload_depthwise_conv(cuda, c, cache)?),
            None => None,
        },
        post_ffn_conv: match &layer.post_ffn_conv {
            Some(c) => Some(upload_depthwise_conv(cuda, c, cache)?),
            None => None,
        },
        q_l2_clip: match &layer.q_l2_clip {
            Some(v) => Some(upload_values(cuda, v)?),
            None => None,
        },
        relative_bias,
        attn_sink: match &layer.attn_sink {
            Some(w) => Some(upload_weight(cuda, w, cache)?),
            None => None,
        },
    })))
}

pub(super) fn copy_d2d(
    cuda: &Cuda,
    dst: &DeviceBuffer,
    dst_offset: usize,
    src: &DeviceBuffer,
    src_offset: usize,
    len: usize,
) -> Result<(), DeviceError> {
    dst.copy_device_range(cuda, dst, dst_offset, src, src_offset, len)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn project(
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
    matvec_selected(cuda, blas, mode, weight, out, x, bf16, x_quant, x_scale)
}

/// Projects several weights sharing the same input `x`, converting `x` to BF16
/// once when one or more weights are `DenseBf16`, and fusing compatible
/// quantized (`q8`/`k4`/`nq4`/`tq`) projections via [`try_dp4a_group`].
#[allow(clippy::too_many_arguments)]
fn project_group_decode(
    cuda: &Cuda,
    blas: &Blas,
    mode: Int8Decode,
    x: &DeviceBuffer,
    targets: &mut [(&Resident, &mut DeviceBuffer)],
    bf16: &mut DeviceBuffer,
    x_quant: &mut DeviceBuffer,
    x_scale: &mut DeviceBuffer,
    ready: Option<usize>,
) -> Result<(), DeviceError> {
    let (bf16_targets, mut other_targets): (Vec<_>, Vec<_>) = targets
        .iter_mut()
        .map(|(w, y)| (*w, &mut **y))
        .partition(|(w, _)| matches!(w.layout, ResidentLayout::DenseBf16));
    let mut bf16_ready_cols = 0usize;
    for (weight, out) in bf16_targets {
        if weight.rows <= 512 && weight.stride == weight.cols {
            small_bf16_matvec_f32(
                cuda,
                &weight.buffers.primary,
                x,
                out,
                weight.rows,
                weight.cols,
            )?;
            continue;
        }
        if bf16_ready_cols != weight.cols {
            convert_f32_to_bf16_n(cuda, bf16, x, weight.cols)?;
            bf16_ready_cols = weight.cols;
        }
        blas.matvec_bf16(
            out,
            &weight.buffers.primary,
            bf16,
            weight.rows,
            weight.cols,
            weight.stride,
        )?;
    }
    if !other_targets.is_empty()
        && !try_dp4a_group(cuda, mode, &mut other_targets, x, x_quant, x_scale, ready)?
    {
        let mut cur_ready = ready;
        for (weight, out) in other_targets {
            matvec_selected_ready(
                cuda, blas, mode, weight, out, x, bf16, x_quant, x_scale, cur_ready,
            )?;
            if mode == Int8Decode::Fast && quantised_width(weight) == Some(weight.cols) {
                cur_ready = Some(weight.cols);
            }
        }
    }
    Ok(())
}

/// Batched equivalent of [`project_group_decode`]: converts `x` (`[n, cols]`)
/// to BF16 once per shared input width across all `DenseBf16` targets and
/// reuses quantized activations across quantized targets sharing `x` and layout.
fn project_group_batch(
    op: Op,
    gemm: &Gemm<'_>,
    gemm_scratch: &mut GemmScratch,
    x: &DeviceBuffer,
    targets: &mut [(&Resident, &mut DeviceBuffer)],
    n: usize,
) -> Result<(), DeviceError> {
    let mut bf16_ready_cols = 0usize;
    let mut quant_held: Option<(usize, usize, usize, bool)> = None;
    for (weight, out) in targets.iter_mut() {
        if n > 1 && matches!(weight.layout, ResidentLayout::DenseBf16) {
            let need = n * weight.cols;
            let staged = gemm_scratch
                .bf16
                .iter_mut()
                .find(|buffer| buffer.len() >= need)
                .ok_or_else(|| {
                    shape(
                        &weight.name,
                        format!("no BF16 staging buffer of at least {need} elements"),
                    )
                })?;
            if bf16_ready_cols != weight.cols {
                convert_f32_to_bf16_n(gemm.cuda, staged, x, need)?;
                bf16_ready_cols = weight.cols;
            }
            let gemm_shape = GemmShape {
                rows: weight.rows,
                n,
                cols: weight.cols,
                stride: weight.stride,
            };
            gemm.blas
                .gemm_bf16(out, &weight.buffers.primary, staged, gemm_shape)?;
        } else {
            let had_matching_quant = quant_held == Some((x.address(), n, weight.cols, false));
            let partial_aq4 = !gemm.single_term_mma()
                && matches!(
                    weight.layout,
                    ResidentLayout::RawAq4 { group, .. }
                        if !(group >= 32 && group.is_power_of_two())
                );
            if quant_held.is_some() {
                gemm_scratch.reuse.held = quant_held;
                gemm.project_again(op, gemm_scratch, weight, x, out, n)?;
            } else {
                gemm.project(op, gemm_scratch, weight, x, out, n)?;
            }
            if partial_aq4 && !had_matching_quant {
                quant_held = None;
                gemm_scratch.reuse.held = None;
            } else if let Some(held) = gemm_scratch.reuse.held {
                quant_held = Some(held);
            }
        }
    }
    Ok(())
}

/// Stores one K/V row at `cache_pos` and runs biased cached decode attention.
#[allow(clippy::too_many_arguments)]
fn store_and_attend_row(
    cuda: &Cuda,
    cache: &mut DeviceKv,
    q: &mut DeviceBuffer,
    k_row: &DeviceBuffer,
    v_row: &DeviceBuffer,
    attn_out: &mut DeviceBuffer,
    splits: &mut crate::AttentionSplits,
    position: usize,
    start: usize,
    dev_step: Option<(&DeviceBuffer, usize, usize)>,
    kv_dim: usize,
    head_dim: usize,
    heads: usize,
    kv_heads: usize,
    scale: f32,
    softcap: f32,
    extras: AttentionBiasInputs<'_>,
) -> Result<(), DeviceError> {
    store_and_attend_row_epilogue(
        cuda, cache, q, k_row, v_row, attn_out, splits, position, start, dev_step, kv_dim,
        head_dim, heads, kv_heads, scale, softcap, extras, None, None, false,
    )
}

#[allow(clippy::too_many_arguments)]
fn store_and_attend_row_epilogue(
    cuda: &Cuda,
    cache: &mut DeviceKv,
    q: &mut DeviceBuffer,
    k_row: &DeviceBuffer,
    v_row: &DeviceBuffer,
    attn_out: &mut DeviceBuffer,
    splits: &mut crate::AttentionSplits,
    position: usize,
    start: usize,
    dev_step: Option<(&DeviceBuffer, usize, usize)>,
    kv_dim: usize,
    head_dim: usize,
    heads: usize,
    kv_heads: usize,
    scale: f32,
    softcap: f32,
    extras: AttentionBiasInputs<'_>,
    epilogue: Option<AttentionOutEpilogue<'_>>,
    key_valid: Option<&DeviceBuffer>,
    skip_kv_store: bool,
) -> Result<(), DeviceError> {
    let cache_pos = position % cache.cache_len;
    if let DeviceKvStorage::Fp4 {
        k,
        k_scales,
        v,
        v_scales,
        ..
    } = &mut cache.storage
    {
        if !skip_kv_store {
            if let Some((step_meta, _, _)) = dev_step {
                store_kv_pairs_fp4_dev(
                    cuda,
                    k,
                    k_scales,
                    v,
                    v_scales,
                    k_row,
                    v_row,
                    Some((q, heads)),
                    step_meta,
                    cache.cache_len,
                    kv_heads,
                    head_dim,
                    kv_dim,
                )?;
            } else {
                store_kv_pairs_fp4(
                    cuda,
                    k,
                    k_scales,
                    v,
                    v_scales,
                    k_row,
                    v_row,
                    Some((q, heads)),
                    cache_pos,
                    kv_heads,
                    head_dim,
                    kv_dim,
                )?;
            }
        } else {
            hadamard_heads(cuda, q, heads, head_dim, true)?;
        }
        crate::attention_decode_fp4_opts(
            cuda,
            q,
            0,
            attn_out,
            0,
            splits,
            crate::Fp4CacheView {
                k,
                v,
                k_scales,
                v_scales,
                cache_len: cache.cache_len,
            },
            dev_step.is_none().then_some((position, start)),
            dev_step,
            kv_dim,
            head_dim,
            heads,
            kv_heads,
            cache.ring,
            scale,
            softcap,
            extras,
            None,
            key_valid,
        )?;
        hadamard_out_epilogue(cuda, attn_out, heads, head_dim, epilogue)?;
        return Ok(());
    }
    if !skip_kv_store {
        match &mut cache.storage {
            DeviceKvStorage::F16 { k, v } => {
                if let Some((step_meta, _, _)) = dev_step {
                    store_kv_pairs_f16_dev(
                        cuda,
                        k,
                        v,
                        k_row,
                        v_row,
                        step_meta,
                        cache.cache_len,
                        kv_dim,
                    )?;
                } else {
                    store_kv_pairs_f16(cuda, k, v, k_row, v_row, cache_pos, kv_dim)?;
                }
            }
            DeviceKvStorage::Q8 {
                k,
                k_scales,
                v,
                v_scales,
                blocks_per_row,
            } => {
                if let Some((step_meta, _, _)) = dev_step {
                    store_kv_pairs_q8_row_broadcast_dev(
                        cuda,
                        k,
                        k_scales,
                        v,
                        v_scales,
                        k_row,
                        v_row,
                        step_meta,
                        cache.cache_len,
                        kv_dim,
                        *blocks_per_row,
                    )?;
                } else {
                    store_kv_pairs_q8_row_broadcast(
                        cuda,
                        k,
                        k_scales,
                        v,
                        v_scales,
                        k_row,
                        v_row,
                        cache_pos,
                        kv_dim,
                        *blocks_per_row,
                    )?;
                }
            }
            DeviceKvStorage::Fp4 { .. } => unreachable!("handled above"),
            DeviceKvStorage::Specache(_) => {
                return Err(unsupported("looped decoder does not support SpeCache"));
            }
        }
    }

    let pos_start = dev_step.is_none().then_some((position, start));
    let (kf16, vf16, kq8, vq8, ksc, vsc, use_q8, bpr) = match &cache.storage {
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
        DeviceKvStorage::Fp4 { .. } => unreachable!("handled above"),
        DeviceKvStorage::Specache(_) => {
            return Err(unsupported("looped decoder does not support SpeCache"));
        }
    };
    if let Some(epi) = epilogue {
        attention_decode_mixed_biased_epilogue(
            cuda,
            q,
            attn_out,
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
            kv_dim,
            head_dim,
            heads,
            kv_heads,
            cache.cache_len,
            bpr,
            cache.ring,
            scale,
            softcap,
            extras,
            epi,
        )?;
    } else if let Some((step_meta, window, n_chunks)) = dev_step {
        attention_decode_mixed_biased_dev(
            cuda,
            q,
            attn_out,
            splits,
            kf16,
            vf16,
            kq8,
            vq8,
            ksc,
            vsc,
            use_q8,
            use_q8,
            step_meta,
            window,
            n_chunks,
            kv_dim,
            head_dim,
            heads,
            kv_heads,
            cache.cache_len,
            bpr,
            cache.ring,
            scale,
            softcap,
            extras,
        )?;
    } else if key_valid.is_some() {
        attention_decode_mixed_biased_masked(
            cuda,
            q,
            attn_out,
            splits,
            kf16,
            vf16,
            kq8,
            vq8,
            ksc,
            vsc,
            use_q8,
            use_q8,
            position,
            start,
            kv_dim,
            head_dim,
            heads,
            kv_heads,
            cache.cache_len,
            bpr,
            cache.ring,
            scale,
            softcap,
            extras,
            key_valid,
        )?;
    } else {
        attention_decode_mixed_biased(
            cuda,
            q,
            attn_out,
            splits,
            kf16,
            vf16,
            kq8,
            vq8,
            ksc,
            vsc,
            use_q8,
            use_q8,
            position,
            start,
            kv_dim,
            head_dim,
            heads,
            kv_heads,
            cache.cache_len,
            bpr,
            cache.ring,
            scale,
            softcap,
            extras,
        )?;
    }
    Ok(())
}

/// Saves the rows appended by the pass just run (skipping the first appended
/// row) plus its last hidden state for the next pass's message queries.
#[allow(clippy::too_many_arguments)]
fn save_previous_rows_opt(
    cuda: &Cuda,
    dst_rows: Option<&DeviceBuffer>,
    dst_hidden: &DeviceBuffer,
    src_rows: &DeviceBuffer,
    src_hidden: &DeviceBuffer,
    pre_count: usize,
    block_count: usize,
    max_rows: usize,
    elems: usize,
    row_stride: usize,
    previous_count: &mut usize,
) -> Result<(), DeviceError> {
    let start = pre_count + 1;
    let count = block_count.saturating_sub(start);
    if count > max_rows {
        return Err(shape(
            "block_rows",
            format!("previous-pass block rows {count} exceed {max_rows}"),
        ));
    }
    if count > 0 {
        let dst_rows = dst_rows
            .ok_or_else(|| shape("block_rows", "missing previous-pass block rows buffer"))?;
        for row in 0..count {
            copy_d2d(
                cuda,
                dst_rows,
                row * row_stride,
                src_rows,
                (start + row) * row_stride,
                elems,
            )?;
        }
    }
    *previous_count = count;
    copy_d2d(cuda, dst_hidden, 0, src_hidden, 0, elems)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn save_previous_rows(
    cuda: &Cuda,
    dst_rows: &DeviceBuffer,
    dst_hidden: &DeviceBuffer,
    src_rows: &DeviceBuffer,
    src_hidden: &DeviceBuffer,
    pre_count: usize,
    block_count: usize,
    max_rows: usize,
    elems: usize,
    row_stride: usize,
    previous_count: &mut usize,
) -> Result<(), DeviceError> {
    save_previous_rows_opt(
        cuda,
        Some(dst_rows),
        dst_hidden,
        src_rows,
        src_hidden,
        pre_count,
        block_count,
        max_rows,
        elems,
        row_stride,
        previous_count,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_depthwise_conv_in_place(
    cuda: &Cuda,
    blas: &Blas,
    mode: Int8Decode,
    conv: &DeviceDepthwiseConv,
    dynamic_input: Option<&DeviceBuffer>,
    data: &mut DeviceBuffer,
    state: &mut Option<DeviceBuffer>,
    dynamic_row: &mut DeviceBuffer,
    bf16: &mut DeviceBuffer,
    x_quant: &mut DeviceBuffer,
    x_scale: &mut DeviceBuffer,
) -> Result<(), DeviceError> {
    match conv {
        DeviceDepthwiseConv::Static {
            weight,
            channels,
            kernel,
        } => {
            if *kernel > 1 {
                let st = state
                    .as_mut()
                    .ok_or_else(|| unsupported("missing static short-conv state"))?;
                causal_short_conv_static_in_place(cuda, data, weight, st, 1, *channels, *kernel)?;
            } else {
                return Err(unsupported("causal short-conv kernel == 1 not supported"));
            }
        }
        DeviceDepthwiseConv::Dynamic {
            static_w,
            weight_proj,
            heads,
            head_dim,
            kernel,
        } => {
            let dyn_in = dynamic_input.unwrap_or(data);
            if let Some((w, rows, cols)) = weight_proj.bf16_matrix()
                && rows <= 512
            {
                small_bf16_matvec_f32(cuda, w, dyn_in, dynamic_row, rows, cols)?;
            } else {
                project(
                    cuda,
                    blas,
                    mode,
                    weight_proj,
                    dynamic_row,
                    dyn_in,
                    bf16,
                    x_quant,
                    x_scale,
                )?;
            }
            let st = state
                .as_mut()
                .ok_or_else(|| unsupported("missing dynamic short-conv state"))?;
            causal_short_conv_dynamic_in_place(
                cuda,
                data,
                static_w,
                dynamic_row,
                st,
                1,
                *heads,
                *head_dim,
                *kernel,
            )?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_message_gate(
    cuda: &Cuda,
    blas: &Blas,
    mode: Int8Decode,
    gate: &DeviceMessageGate,
    input: &mut DeviceBuffer,
    message_all: &DeviceBuffer,
    message_slot: usize,
    hidden: usize,
    eps: f32,
    ls_gate_concat: &mut DeviceBuffer,
    ls_gate_rank: &mut DeviceBuffer,
    ls_gate_forget: &mut DeviceBuffer,
    ls_gate_gain: &mut DeviceBuffer,
    bf16: &mut DeviceBuffer,
    x_quant: &mut DeviceBuffer,
    x_scale: &mut DeviceBuffer,
) -> Result<(), DeviceError> {
    let msg_offset = message_slot * hidden;
    let is_dense = |w: &Resident| {
        matches!(
            w.layout,
            ResidentLayout::DenseBf16 | ResidentLayout::DenseF32
        )
    };
    if is_dense(&gate.down) && gate.down.stride == 2 * hidden {
        message_gate_down(
            cuda,
            ls_gate_rank,
            input,
            message_all,
            msg_offset,
            &gate.down.buffers.primary,
            eps,
            hidden,
            gate.rank,
        )?;
    } else {
        rms0_concat_pair(
            cuda,
            ls_gate_concat,
            input,
            message_all,
            msg_offset,
            eps,
            hidden,
            1,
        )?;
        project(
            cuda,
            blas,
            mode,
            &gate.down,
            ls_gate_rank,
            ls_gate_concat,
            bf16,
            x_quant,
            x_scale,
        )?;
    }

    let same_dense = matches!(
        (&gate.forget.layout, &gate.gain.layout),
        (ResidentLayout::DenseBf16, ResidentLayout::DenseBf16)
            | (ResidentLayout::DenseF32, ResidentLayout::DenseF32)
    );
    if gate.rank <= 256
        && same_dense
        && gate.forget.stride == gate.rank
        && gate.gain.stride == gate.rank
    {
        message_gate_up_blend(
            cuda,
            input,
            message_all,
            msg_offset,
            ls_gate_rank,
            &gate.forget.buffers.primary,
            &gate.gain.buffers.primary,
            hidden,
            gate.rank,
        )?;
    } else {
        project_group_decode(
            cuda,
            blas,
            mode,
            ls_gate_rank,
            &mut [(&gate.forget, ls_gate_forget), (&gate.gain, ls_gate_gain)],
            bf16,
            x_quant,
            x_scale,
            None,
        )?;

        tanh_gated_blend_in_place(
            cuda,
            input,
            message_all,
            msg_offset,
            ls_gate_forget,
            ls_gate_gain,
            hidden,
        )?;
    }
    Ok(())
}

fn record_looped_hidden_tap(
    cuda: &Cuda,
    taps: &mut Option<DeviceLoopedTaps>,
    sidecar_capture: Option<(&mut SidecarCapture, SidecarCaptureSlot)>,
    exec_visit: usize,
    src: &DeviceBuffer,
    n: usize,
    hidden: usize,
) -> Result<(), DeviceError> {
    if let Some(dt) = taps {
        dt.record(cuda, exec_visit, src, n)?;
    }
    if let Some((cap, slot)) = sidecar_capture
        && let Some(bufs) = cap.slot_buffers_mut(slot)
    {
        bufs.record_hidden(cuda, exec_visit, src, n, hidden, hidden)?;
    }
    Ok(())
}

/// Executes one token through the block-residual / looped decoder path with
/// optional device-side `step_meta` for whole-token CUDA graph capture.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_looped_core_layers(
    cuda: &Cuda,
    blas: &Blas,
    layers: &mut [DeviceLayer],
    scratch: &mut Scratch,
    output: &Resident,
    lm_head_screen: Option<(&crate::LmHeadScreen, bool)>,
    output_norm: &DeviceBuffer,
    looped: &mut DeviceLooped,
    hidden: usize,
    eps: f32,
    lm_head_multiplier: f32,
    final_logit_softcap: f32,
    attn_logit_softcap: f32,
    mode: Int8Decode,
    position: usize,
    dev_meta: Option<&DeviceBuffer>,
    mut graphs: Option<&mut GraphCache>,
    mut taps: Option<&mut Vec<Vec<f32>>>,
    mut sidecar_capture: Option<&mut SidecarCapture>,
) -> Result<bool, DeviceError> {
    if let Some(norm) = &looped.embedding_norm {
        rmsnorm(cuda, &mut scratch.norm, &scratch.x, norm, eps)?;
        copy_d2d(cuda, &scratch.x, 0, &scratch.norm, 0, hidden)?;
    }

    if let Some(taps) = taps.as_deref_mut() {
        let mut row = vec![0.0; hidden];
        scratch.x.download(cuda, &mut row)?;
        taps.push(row);
    }

    let _token = PhaseScope::new(cuda, Phase::Token);

    let mut block_count = 0usize;

    let layer_count = layers.len();
    let loop_start = looped.loop_start.min(layer_count);
    let loop_end = looped.loop_end.min(layer_count);
    let passes = looped.passes;
    looped.verify_start = None;
    looped.verify_len = 0;
    looped.ring_saved.clear();
    if let Some(dt) = &mut looped.taps {
        dt.rows = 0;
    }
    let mut exec_visit = 0usize;

    // Pre-loop layers (visit 0, no messages).
    for index in 0..loop_start {
        record_looped_hidden_tap(
            cuda,
            &mut looped.taps,
            sidecar_capture
                .as_deref_mut()
                .map(|c| (c, SidecarCaptureSlot::Decode)),
            exec_visit,
            &scratch.x,
            1,
            hidden,
        )?;
        run_looped_layer(
            cuda,
            blas,
            &mut layers[index],
            &mut looped.visits[index][0],
            &mut looped.scratch,
            scratch,
            graphs.as_deref_mut(),
            dev_meta,
            index,
            position,
            eps,
            attn_logit_softcap,
            mode,
            hidden,
            looped.block_residual_layers,
            looped.d_rel,
            looped.qk_l2_clip_threshold,
            looped.rel_l2_clip_threshold,
            looped.log_scaling_alpha,
            looped.log_scaling_n_floor,
            false,
            &mut block_count,
        )?;
        if let Some(taps) = taps.as_deref_mut() {
            let mut row = vec![0.0; hidden];
            scratch.x.download(cuda, &mut row)?;
            taps.push(row);
        }
        exec_visit += 1;
    }

    if loop_start < loop_end {
        copy_d2d(cuda, &looped.scratch.pre_hidden, 0, &scratch.x, 0, hidden)?;
        let pre_count = block_count;
        let mut previous_count = 0usize;

        // First loop pass (visit 0, no messages).
        for index in loop_start..loop_end {
            record_looped_hidden_tap(
                cuda,
                &mut looped.taps,
                sidecar_capture
                    .as_deref_mut()
                    .map(|c| (c, SidecarCaptureSlot::Decode)),
                exec_visit,
                &scratch.x,
                1,
                hidden,
            )?;
            run_looped_layer(
                cuda,
                blas,
                &mut layers[index],
                &mut looped.visits[index][0],
                &mut looped.scratch,
                scratch,
                graphs.as_deref_mut(),
                dev_meta,
                index,
                position,
                eps,
                attn_logit_softcap,
                mode,
                hidden,
                looped.block_residual_layers,
                looped.d_rel,
                looped.qk_l2_clip_threshold,
                looped.rel_l2_clip_threshold,
                looped.log_scaling_alpha,
                looped.log_scaling_n_floor,
                false,
                &mut block_count,
            )?;
            if let Some(taps) = taps.as_deref_mut() {
                let mut row = vec![0.0; hidden];
                scratch.x.download(cuda, &mut row)?;
                taps.push(row);
            }
            exec_visit += 1;
        }
        save_previous_rows(
            cuda,
            &looped.scratch.previous_rows,
            &looped.scratch.previous_hidden,
            &looped.scratch.block_rows,
            &scratch.x,
            pre_count,
            block_count,
            looped.scratch.max_rows,
            hidden,
            hidden,
            &mut previous_count,
        )?;

        // Later passes restart from the pre-loop state and take messages
        // from the previous pass.
        for pass in 1..passes {
            copy_d2d(cuda, &scratch.x, 0, &looped.scratch.pre_hidden, 0, hidden)?;
            block_count = pre_count;
            for index in loop_start..loop_end {
                record_looped_hidden_tap(
                    cuda,
                    &mut looped.taps,
                    sidecar_capture
                        .as_deref_mut()
                        .map(|c| (c, SidecarCaptureSlot::Decode)),
                    exec_visit,
                    &scratch.x,
                    1,
                    hidden,
                )?;
                let loop_idx = index - loop_start;
                let mq = looped.message_queries.get(loop_idx).ok_or_else(|| {
                    unsupported(format!("loop layer {loop_idx} has no message queries"))
                })?;
                let rows = previous_count + 1;
                {
                    let _m = span!(
                        cuda,
                        Op::BlockResidual,
                        Cost::traffic(0),
                        "L{index} message_out"
                    );
                    block_residual_multi(
                        cuda,
                        if previous_count > 0 {
                            Some(&looped.scratch.previous_rows)
                        } else {
                            None
                        },
                        &looped.scratch.previous_hidden,
                        mq,
                        &mut looped.scratch.message_out,
                        BLOCK_RESIDUAL_EPS,
                        rows,
                        4,
                        1,
                        hidden,
                        hidden,
                        hidden,
                    )?;
                }
                run_looped_layer(
                    cuda,
                    blas,
                    &mut layers[index],
                    &mut looped.visits[index][pass],
                    &mut looped.scratch,
                    scratch,
                    graphs.as_deref_mut(),
                    dev_meta,
                    index,
                    position,
                    eps,
                    attn_logit_softcap,
                    mode,
                    hidden,
                    looped.block_residual_layers,
                    looped.d_rel,
                    looped.qk_l2_clip_threshold,
                    looped.rel_l2_clip_threshold,
                    looped.log_scaling_alpha,
                    looped.log_scaling_n_floor,
                    true,
                    &mut block_count,
                )?;
                if let Some(taps) = taps.as_deref_mut() {
                    let mut row = vec![0.0; hidden];
                    scratch.x.download(cuda, &mut row)?;
                    taps.push(row);
                }
                exec_visit += 1;
            }
            save_previous_rows(
                cuda,
                &looped.scratch.previous_rows,
                &looped.scratch.previous_hidden,
                &looped.scratch.block_rows,
                &scratch.x,
                pre_count,
                block_count,
                looped.scratch.max_rows,
                hidden,
                hidden,
                &mut previous_count,
            )?;
        }
    }

    // Post-loop layers (visit 0, no messages).
    for index in loop_end..layer_count {
        record_looped_hidden_tap(
            cuda,
            &mut looped.taps,
            sidecar_capture
                .as_deref_mut()
                .map(|c| (c, SidecarCaptureSlot::Decode)),
            exec_visit,
            &scratch.x,
            1,
            hidden,
        )?;
        run_looped_layer(
            cuda,
            blas,
            &mut layers[index],
            &mut looped.visits[index][0],
            &mut looped.scratch,
            scratch,
            graphs.as_deref_mut(),
            dev_meta,
            index,
            position,
            eps,
            attn_logit_softcap,
            mode,
            hidden,
            looped.block_residual_layers,
            looped.d_rel,
            looped.qk_l2_clip_threshold,
            looped.rel_l2_clip_threshold,
            looped.log_scaling_alpha,
            looped.log_scaling_n_floor,
            false,
            &mut block_count,
        )?;
        if let Some(taps) = taps.as_deref_mut() {
            let mut row = vec![0.0; hidden];
            scratch.x.download(cuda, &mut row)?;
            taps.push(row);
        }
        exec_visit += 1;
    }

    // Final block-attention residual, output norm, lm_head, softcap.
    run_looped_head(
        cuda,
        blas,
        scratch,
        output,
        lm_head_screen,
        output_norm,
        looped,
        hidden,
        eps,
        lm_head_multiplier,
        final_logit_softcap,
        mode,
        block_count,
        exec_visit,
        sidecar_capture,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_looped_head(
    cuda: &Cuda,
    blas: &Blas,
    scratch: &mut Scratch,
    output: &Resident,
    lm_head_screen: Option<(&crate::LmHeadScreen, bool)>,
    output_norm: &DeviceBuffer,
    looped: &mut DeviceLooped,
    hidden: usize,
    eps: f32,
    lm_head_multiplier: f32,
    final_logit_softcap: f32,
    mode: Int8Decode,
    block_count: usize,
    exec_visit: usize,
    mut sidecar_capture: Option<&mut SidecarCapture>,
) -> Result<bool, DeviceError> {
    let _p = PhaseScope::new(cuda, Phase::OutputNorm);
    let lm_ready = super::lm_head_quantised_width_for_screen(output, mode, lm_head_screen);
    let section = span!(
        cuda,
        Op::BlockResidual,
        cost::norm(hidden, lm_ready),
        "output_block_residual [1x{hidden}]"
    );
    let final_rows = block_count + 1;
    block_residual_rmsnorm_quant(
        cuda,
        if block_count > 0 {
            Some(&looped.scratch.block_rows)
        } else {
            None
        },
        &scratch.x,
        &looped.output_residual_query,
        &mut scratch.norm,
        None,
        output_norm,
        BLOCK_RESIDUAL_EPS,
        eps,
        final_rows,
        hidden,
        hidden,
        lm_ready.map(|cols| QuantTarget {
            xq: &mut scratch.x_quant,
            xs: &mut scratch.x_scale,
            cols,
        }),
    )?;
    drop(section);
    record_looped_hidden_tap(
        cuda,
        &mut looped.taps,
        sidecar_capture
            .as_deref_mut()
            .map(|c| (c, SidecarCaptureSlot::Decode)),
        exec_visit,
        &scratch.norm,
        1,
        hidden,
    )?;
    if let Some(bufs) = sidecar_capture.and_then(|c| c.slot_buffers_mut(SidecarCaptureSlot::Decode))
    {
        bufs.record_final_hidden(cuda, &scratch.norm, 1, hidden)?;
    }
    drop(_p);

    super::run_lm_head(
        cuda,
        blas,
        mode,
        output,
        lm_head_screen,
        scratch,
        lm_ready,
        lm_head_multiplier,
        final_logit_softcap,
    )
}

#[allow(clippy::too_many_arguments)]
fn compute_looped_pooled_host(
    cuda: &Cuda,
    looped: &mut DeviceLooped,
    x: &DeviceBuffer,
    block_count: usize,
    hidden: usize,
) -> Result<Vec<f32>, DeviceError> {
    let rows = block_count + 1;
    block_residual_multi_into(
        cuda,
        if block_count > 0 {
            Some(&looped.scratch.block_rows)
        } else {
            None
        },
        x,
        &looped.output_residual_query,
        &mut [&mut looped.scratch.q_input],
        BLOCK_RESIDUAL_EPS,
        rows,
        1,
        1,
        hidden,
        hidden,
    )?;
    let mut out = vec![0.0f32; hidden];
    looped.scratch.q_input.download(cuda, &mut out)?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn compute_looped_messages(
    cuda: &Cuda,
    looped: &mut DeviceLooped,
    index: usize,
    loop_idx: usize,
    previous_count: usize,
    hidden: usize,
) -> Result<(), DeviceError> {
    let mq = looped
        .message_queries
        .get(loop_idx)
        .ok_or_else(|| unsupported(format!("loop layer {loop_idx} has no message queries")))?;
    let rows = previous_count + 1;
    let _m = span!(
        cuda,
        Op::BlockResidual,
        Cost::traffic(0),
        "L{index} message_out"
    );
    block_residual_multi(
        cuda,
        if previous_count > 0 {
            Some(&looped.scratch.previous_rows)
        } else {
            None
        },
        &looped.scratch.previous_hidden,
        mq,
        &mut looped.scratch.message_out,
        BLOCK_RESIDUAL_EPS,
        rows,
        4,
        1,
        hidden,
        hidden,
        hidden,
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn probe_first_loop_gate_delta(
    cuda: &Cuda,
    blas: &Blas,
    mode: Int8Decode,
    layer: &DeviceLayer,
    looped: &mut DeviceLooped,
    scratch: &mut Scratch,
    loop_start: usize,
    previous_count: usize,
    hidden: usize,
    eps: f32,
) -> Result<f32, DeviceError> {
    compute_looped_messages(cuda, looped, loop_start, 0, previous_count, hidden)?;
    let blk = layer
        .block
        .as_ref()
        .ok_or_else(|| unsupported("loop layer missing block metadata"))?;
    let ctrl = blk
        .controllers
        .as_ref()
        .ok_or_else(|| unsupported("loop layer missing message controllers"))?;
    copy_d2d(
        cuda,
        &looped.scratch.q_input,
        0,
        &looped.scratch.pre_hidden,
        0,
        hidden,
    )?;
    run_message_gate(
        cuda,
        blas,
        mode,
        &ctrl.attn,
        &mut looped.scratch.q_input,
        &looped.scratch.message_out,
        0,
        hidden,
        eps,
        &mut looped.scratch.gate_concat,
        &mut looped.scratch.gate_rank,
        &mut looped.scratch.gate_forget,
        &mut looped.scratch.gate_gain,
        &mut scratch.bf16_act,
        &mut scratch.x_quant,
        &mut scratch.x_scale,
    )?;
    let mut pre_h = vec![0.0f32; hidden];
    let mut gated_h = vec![0.0f32; hidden];
    looped.scratch.pre_hidden.download(cuda, &mut pre_h)?;
    looped.scratch.q_input.download(cuda, &mut gated_h)?;
    Ok(vec_l2_and_cos(&gated_h, &pre_h).1)
}

fn snapshot_post_conv(
    cuda: &Cuda,
    looped: &DeviceLooped,
    loop_end: usize,
    layer_count: usize,
) -> Result<Vec<[Option<DeviceBuffer>; 4]>, DeviceError> {
    let mut snap = Vec::with_capacity(layer_count.saturating_sub(loop_end));
    for layer_visits in &looped.visits[loop_end..layer_count] {
        let mut slots: [Option<DeviceBuffer>; 4] = [None, None, None, None];
        for (slot, src_opt) in layer_visits[0].conv.iter().enumerate() {
            if let Some(src) = src_opt {
                let dst = cuda.alloc_f32(src.len())?;
                copy_d2d(cuda, &dst, 0, src, 0, src.len())?;
                slots[slot] = Some(dst);
            }
        }
        snap.push(slots);
    }
    Ok(snap)
}

fn restore_post_conv(
    cuda: &Cuda,
    looped: &mut DeviceLooped,
    loop_end: usize,
    snap: &[[Option<DeviceBuffer>; 4]],
) -> Result<(), DeviceError> {
    for (offset, saved) in snap.iter().enumerate() {
        let visit = &mut looped.visits[loop_end + offset][0];
        for (slot, src_opt) in saved.iter().enumerate() {
            if let (Some(src), Some(dst)) = (src_opt, visit.conv[slot].as_ref()) {
                copy_d2d(cuda, dst, 0, src, 0, src.len())?;
            }
        }
    }
    Ok(())
}

/// Runs one token through the looped decoder with adaptive per-token early exit.
#[allow(clippy::too_many_arguments)]
fn run_looped_core_adaptive(
    cuda: &Cuda,
    blas: &Blas,
    layers: &mut [DeviceLayer],
    scratch: &mut Scratch,
    output: &Resident,
    output_norm: &DeviceBuffer,
    looped: &mut DeviceLooped,
    hidden: usize,
    eps: f32,
    lm_head_multiplier: f32,
    final_logit_softcap: f32,
    attn_logit_softcap: f32,
    mode: Int8Decode,
    position: usize,
    rule: AdaptiveExitRule,
    kv_policy: KvSkipPolicy,
    keep_vocab: usize,
) -> Result<usize, DeviceError> {
    if let Some(norm) = &looped.embedding_norm {
        rmsnorm(cuda, &mut scratch.norm, &scratch.x, norm, eps)?;
        copy_d2d(cuda, &scratch.x, 0, &scratch.norm, 0, hidden)?;
    }

    let mut block_count = 0usize;
    let layer_count = layers.len();
    let loop_start = looped.loop_start.min(layer_count);
    let loop_end = looped.loop_end.min(layer_count);
    let max_passes = looped.passes;
    looped.verify_start = None;
    looped.verify_len = 0;

    let run_layer = |looped: &mut DeviceLooped,
                     layers: &mut [DeviceLayer],
                     scratch: &mut Scratch,
                     index: usize,
                     pass: usize,
                     has_messages: bool,
                     block_count: &mut usize|
     -> Result<(), DeviceError> {
        if let Some(buf) = looped.visits[index][pass].kv_valid.as_mut() {
            let slot = position % buf.len();
            set_u8_at(cuda, buf, slot, 1)?;
        }
        run_looped_layer(
            cuda,
            blas,
            &mut layers[index],
            &mut looped.visits[index][pass],
            &mut looped.scratch,
            scratch,
            None,
            None,
            index,
            position,
            eps,
            attn_logit_softcap,
            mode,
            hidden,
            looped.block_residual_layers,
            looped.d_rel,
            looped.qk_l2_clip_threshold,
            looped.rel_l2_clip_threshold,
            looped.log_scaling_alpha,
            looped.log_scaling_n_floor,
            has_messages,
            block_count,
        )
    };

    for index in 0..loop_start {
        run_layer(looped, layers, scratch, index, 0, false, &mut block_count)?;
    }

    if loop_start >= loop_end {
        for index in loop_end..layer_count {
            run_layer(looped, layers, scratch, index, 0, false, &mut block_count)?;
        }
        let _ = run_looped_head(
            cuda,
            blas,
            scratch,
            output,
            None,
            output_norm,
            looped,
            hidden,
            eps,
            lm_head_multiplier,
            final_logit_softcap,
            mode,
            block_count,
            layer_count,
            None,
        )?;
        return Ok(1);
    }

    let pre_pooled = if matches!(rule, AdaptiveExitRule::PooledRelL2 { .. }) {
        Some(compute_looped_pooled_host(
            cuda,
            looped,
            &scratch.x,
            block_count,
            hidden,
        )?)
    } else {
        None
    };

    copy_d2d(cuda, &looped.scratch.pre_hidden, 0, &scratch.x, 0, hidden)?;
    let pre_count = block_count;
    let mut previous_count = 0usize;

    for index in loop_start..loop_end {
        run_layer(looped, layers, scratch, index, 0, false, &mut block_count)?;
    }

    let mut executed_passes = 1usize;
    let mut p1_top1 = 0usize;
    let mut saved_prev = false;
    let mut h_p1 = Vec::new();
    let mut pooled_p1 = Vec::new();
    let mut logits_ready = false;

    let post_conv_snap = if matches!(rule, AdaptiveExitRule::PostLoopMargin { .. }) {
        Some(snapshot_post_conv(cuda, looped, loop_end, layer_count)?)
    } else {
        None
    };

    let try_post_exit = |looped: &mut DeviceLooped,
                         layers: &mut [DeviceLayer],
                         scratch: &mut Scratch,
                         block_count: &mut usize,
                         min_margin: f32,
                         snap: &[[Option<DeviceBuffer>; 4]]|
     -> Result<bool, DeviceError> {
        let saved_x = cuda.alloc_f32(hidden)?;
        copy_d2d(cuda, &saved_x, 0, &scratch.x, 0, hidden)?;
        let saved_bc = *block_count;
        let saved_br = if saved_bc > 0 {
            let b = cuda.alloc_f32(saved_bc * hidden)?;
            copy_d2d(
                cuda,
                &b,
                0,
                &looped.scratch.block_rows,
                0,
                saved_bc * hidden,
            )?;
            Some(b)
        } else {
            None
        };
        for index in loop_end..layer_count {
            run_layer(looped, layers, scratch, index, 0, false, block_count)?;
        }
        let _ = run_looped_head(
            cuda,
            blas,
            scratch,
            output,
            None,
            output_norm,
            looped,
            hidden,
            eps,
            lm_head_multiplier,
            final_logit_softcap,
            mode,
            *block_count,
            layer_count,
            None,
        )?;
        let row = &mut scratch.host_logits[..keep_vocab];
        scratch.logits.download_f32_prefix(cuda, row)?;
        let (_, margin) = top1_and_margin(row);
        if margin >= min_margin {
            return Ok(true);
        }
        restore_post_conv(cuda, looped, loop_end, snap)?;
        copy_d2d(cuda, &scratch.x, 0, &saved_x, 0, hidden)?;
        *block_count = saved_bc;
        if let Some(b) = saved_br {
            copy_d2d(
                cuda,
                &looped.scratch.block_rows,
                0,
                &b,
                0,
                saved_bc * hidden,
            )?;
        }
        Ok(false)
    };

    let eval_head_margin = |looped: &mut DeviceLooped,
                            scratch: &mut Scratch,
                            block_count: usize|
     -> Result<(usize, f32), DeviceError> {
        let _ = run_looped_head(
            cuda,
            blas,
            scratch,
            output,
            None,
            output_norm,
            looped,
            hidden,
            eps,
            lm_head_multiplier,
            final_logit_softcap,
            mode,
            block_count,
            layer_count,
            None,
        )?;
        let row = &mut scratch.host_logits[..keep_vocab];
        scratch.logits.download_f32_prefix(cuda, row)?;
        Ok(top1_and_margin(row))
    };

    let exit_after_p1 = if max_passes <= 1 {
        true
    } else {
        match rule {
            AdaptiveExitRule::Fixed(n) => n <= 1,
            AdaptiveExitRule::ResidualRelL2 { p1_max, .. } => {
                h_p1.resize(hidden, 0.0);
                scratch.x.download(cuda, &mut h_p1)?;
                let mut pre_h = vec![0.0f32; hidden];
                looped.scratch.pre_hidden.download(cuda, &mut pre_h)?;
                let (_, rel, _) = vec_l2_and_cos(&h_p1, &pre_h);
                p1_max > 0.0 && rel <= p1_max
            }
            AdaptiveExitRule::ResidualCosine { p1_min, .. } => {
                h_p1.resize(hidden, 0.0);
                scratch.x.download(cuda, &mut h_p1)?;
                let mut pre_h = vec![0.0f32; hidden];
                looped.scratch.pre_hidden.download(cuda, &mut pre_h)?;
                let (_, _, cos) = vec_l2_and_cos(&h_p1, &pre_h);
                p1_min <= 1.0 && cos >= p1_min
            }
            AdaptiveExitRule::PooledRelL2 { p1_max, .. } => {
                pooled_p1 =
                    compute_looped_pooled_host(cuda, looped, &scratch.x, block_count, hidden)?;
                let (_, rel, _) = vec_l2_and_cos(&pooled_p1, pre_pooled.as_ref().unwrap());
                p1_max > 0.0 && rel <= p1_max
            }
            AdaptiveExitRule::MsgGateDelta { p1_max, .. } => {
                save_previous_rows(
                    cuda,
                    &looped.scratch.previous_rows,
                    &looped.scratch.previous_hidden,
                    &looped.scratch.block_rows,
                    &scratch.x,
                    pre_count,
                    block_count,
                    looped.scratch.max_rows,
                    hidden,
                    hidden,
                    &mut previous_count,
                )?;
                saved_prev = true;
                let gd = probe_first_loop_gate_delta(
                    cuda,
                    blas,
                    mode,
                    &layers[loop_start],
                    looped,
                    scratch,
                    loop_start,
                    previous_count,
                    hidden,
                    eps,
                )?;
                p1_max > 0.0 && gd <= p1_max
            }
            AdaptiveExitRule::DirectLogitMargin { p1_min, .. }
            | AdaptiveExitRule::DirectLogitAgree { p1_min, .. } => {
                let (top1, margin) = eval_head_margin(looped, scratch, block_count)?;
                p1_top1 = top1;
                p1_min > 0.0 && margin >= p1_min
            }
            AdaptiveExitRule::PostLoopMargin { p1_min, .. } => {
                if p1_min <= 0.0 {
                    false
                } else {
                    let hit = try_post_exit(
                        looped,
                        layers,
                        scratch,
                        &mut block_count,
                        p1_min,
                        post_conv_snap.as_ref().unwrap(),
                    )?;
                    logits_ready = hit;
                    hit
                }
            }
        }
    };

    if !exit_after_p1 && max_passes >= 2 {
        if !saved_prev {
            save_previous_rows(
                cuda,
                &looped.scratch.previous_rows,
                &looped.scratch.previous_hidden,
                &looped.scratch.block_rows,
                &scratch.x,
                pre_count,
                block_count,
                looped.scratch.max_rows,
                hidden,
                hidden,
                &mut previous_count,
            )?;
        }
        copy_d2d(cuda, &scratch.x, 0, &looped.scratch.pre_hidden, 0, hidden)?;
        block_count = pre_count;
        for index in loop_start..loop_end {
            compute_looped_messages(
                cuda,
                looped,
                index,
                index - loop_start,
                previous_count,
                hidden,
            )?;
            run_layer(looped, layers, scratch, index, 1, true, &mut block_count)?;
        }
        executed_passes = 2;
        let mut saved_prev_p2 = false;

        let exit_after_p2 = if max_passes <= 2 {
            true
        } else {
            match rule {
                AdaptiveExitRule::Fixed(n) => n <= 2,
                AdaptiveExitRule::ResidualRelL2 { p2_max, .. } => {
                    let mut h_p2 = vec![0.0f32; hidden];
                    scratch.x.download(cuda, &mut h_p2)?;
                    let (_, rel, _) = vec_l2_and_cos(&h_p2, &h_p1);
                    p2_max > 0.0 && rel <= p2_max
                }
                AdaptiveExitRule::ResidualCosine { p2_min, .. } => {
                    let mut h_p2 = vec![0.0f32; hidden];
                    scratch.x.download(cuda, &mut h_p2)?;
                    let (_, _, cos) = vec_l2_and_cos(&h_p2, &h_p1);
                    p2_min <= 1.0 && cos >= p2_min
                }
                AdaptiveExitRule::PooledRelL2 { p2_max, .. } => {
                    let pooled_p2 =
                        compute_looped_pooled_host(cuda, looped, &scratch.x, block_count, hidden)?;
                    let (_, rel, _) = vec_l2_and_cos(&pooled_p2, &pooled_p1);
                    p2_max > 0.0 && rel <= p2_max
                }
                AdaptiveExitRule::MsgGateDelta { p2_max, .. } => {
                    save_previous_rows(
                        cuda,
                        &looped.scratch.previous_rows,
                        &looped.scratch.previous_hidden,
                        &looped.scratch.block_rows,
                        &scratch.x,
                        pre_count,
                        block_count,
                        looped.scratch.max_rows,
                        hidden,
                        hidden,
                        &mut previous_count,
                    )?;
                    saved_prev_p2 = true;
                    let gd = probe_first_loop_gate_delta(
                        cuda,
                        blas,
                        mode,
                        &layers[loop_start],
                        looped,
                        scratch,
                        loop_start,
                        previous_count,
                        hidden,
                        eps,
                    )?;
                    p2_max > 0.0 && gd <= p2_max
                }
                AdaptiveExitRule::DirectLogitMargin { p2_min, .. } => {
                    let (_, margin) = eval_head_margin(looped, scratch, block_count)?;
                    p2_min > 0.0 && margin >= p2_min
                }
                AdaptiveExitRule::DirectLogitAgree { p2_min, .. } => {
                    let (top1, margin) = eval_head_margin(looped, scratch, block_count)?;
                    top1 == p1_top1 && margin >= p2_min
                }
                AdaptiveExitRule::PostLoopMargin { p2_min, .. } => {
                    if p2_min <= 0.0 {
                        false
                    } else {
                        let hit = try_post_exit(
                            looped,
                            layers,
                            scratch,
                            &mut block_count,
                            p2_min,
                            post_conv_snap.as_ref().unwrap(),
                        )?;
                        logits_ready = hit;
                        hit
                    }
                }
            }
        };

        if !exit_after_p2 {
            for pass in 2..max_passes {
                if (pass == 2 && !saved_prev_p2) || pass > 2 {
                    save_previous_rows(
                        cuda,
                        &looped.scratch.previous_rows,
                        &looped.scratch.previous_hidden,
                        &looped.scratch.block_rows,
                        &scratch.x,
                        pre_count,
                        block_count,
                        looped.scratch.max_rows,
                        hidden,
                        hidden,
                        &mut previous_count,
                    )?;
                }
                copy_d2d(cuda, &scratch.x, 0, &looped.scratch.pre_hidden, 0, hidden)?;
                block_count = pre_count;
                for index in loop_start..loop_end {
                    compute_looped_messages(
                        cuda,
                        looped,
                        index,
                        index - loop_start,
                        previous_count,
                        hidden,
                    )?;
                    run_layer(looped, layers, scratch, index, pass, true, &mut block_count)?;
                }
                executed_passes = pass + 1;
            }
        }
    }

    if executed_passes < max_passes && kv_policy == KvSkipPolicy::MaskedSkip {
        for layer_visits in &mut looped.visits[loop_start..loop_end] {
            for visit in layer_visits.iter_mut().skip(executed_passes) {
                if let Some(buf) = visit.kv_valid.as_mut() {
                    let slot = position % buf.len();
                    set_u8_at(cuda, buf, slot, 0)?;
                }
            }
        }
    }

    if !logits_ready {
        for index in loop_end..layer_count {
            run_layer(looped, layers, scratch, index, 0, false, &mut block_count)?;
        }
        let _ = run_looped_head(
            cuda,
            blas,
            scratch,
            output,
            None,
            output_norm,
            looped,
            hidden,
            eps,
            lm_head_multiplier,
            final_logit_softcap,
            mode,
            block_count,
            layer_count,
            None,
        )?;
    }

    Ok(executed_passes)
}

impl DeviceModel {
    /// Executes one token through the block-residual / looped decoder path.
    pub(super) fn run_looped_core(
        &mut self,
        head_output: HeadOutput,
        taps: Option<&mut Vec<Vec<f32>>>,
    ) -> Result<bool, DeviceError> {
        let DeviceModel {
            graphs,
            blas,
            cuda,
            layers,
            scratch,
            output,
            lm_head_screen,
            head_input,
            looped,
            sidecar_capture,
            dims,
            unpadded_vocab_size,
            rms_epsilon,
            lm_head_multiplier,
            final_logit_softcap,
            attn_logit_softcap,
            int8_decode,
            pos: model_pos,
            ..
        } = self;
        let output_norm = head_input
            .norm()
            .ok_or_else(|| shape("output_norm", "looped model requires a single output norm"))?;
        let looped = looped
            .as_mut()
            .ok_or_else(|| unsupported("missing looped decoder state"))?;
        let position = *model_pos;
        if let Some((rule, policy)) = looped.adaptive {
            if sidecar_capture.is_some() {
                return Err(unsupported(
                    "sidecar drafter is not supported with adaptive looping",
                ));
            }
            let keep_vocab = if *unpadded_vocab_size > 0 && *unpadded_vocab_size < dims.vocab {
                *unpadded_vocab_size
            } else {
                dims.vocab
            };
            let executed = run_looped_core_adaptive(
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
                position,
                rule,
                policy,
                keep_vocab,
            )?;
            looped.adaptive_stats.record(executed);
            *model_pos += 1;
            return Ok(false);
        }
        let active_capture = if head_output == HeadOutput::None {
            None
        } else {
            if let Some(cap) = sidecar_capture.as_mut() {
                cap.prepare_slot(cuda, SidecarCaptureSlot::Decode, 1, dims.hidden)?;
            }
            sidecar_capture.as_mut()
        };
        let screen_req = match head_output {
            HeadOutput::FullLogits | HeadOutput::None => None,
            HeadOutput::Argmax => lm_head_screen.as_ref().map(|s| (s, false)),
            HeadOutput::ScreenedTopK => lm_head_screen.as_ref().map(|s| (s, true)),
        };
        let screened = run_looped_core_layers(
            cuda,
            blas,
            layers,
            scratch,
            output,
            screen_req,
            output_norm,
            looped,
            dims.hidden,
            *rms_epsilon,
            *lm_head_multiplier,
            *final_logit_softcap,
            *attn_logit_softcap,
            *int8_decode,
            position,
            None,
            Some(graphs),
            taps,
            active_capture,
        )?;
        *model_pos += 1;
        if head_output != HeadOutput::None && self.sidecar.is_some() {
            self.commit_sidecar_taps(position, 1, SidecarCaptureSlot::Decode, false)?;
        }
        Ok(screened)
    }
}

#[allow(clippy::too_many_arguments)]
fn run_looped_layer(
    cuda: &Cuda,
    blas: &Blas,
    layer: &mut DeviceLayer,
    visit: &mut DeviceVisitState,
    ls: &mut LoopedScratch,
    scratch: &mut Scratch,
    mut graphs: Option<&mut GraphCache>,
    dev_meta: Option<&DeviceBuffer>,
    index: usize,
    position: usize,
    eps: f32,
    attn_logit_softcap: f32,
    mode: Int8Decode,
    hidden: usize,
    block_residual_layers: usize,
    d_rel: usize,
    qk_l2_clip_threshold: f32,
    rel_l2_clip_threshold: f32,
    log_scaling_alpha: f32,
    log_scaling_n_floor: usize,
    has_messages: bool,
    block_count: &mut usize,
) -> Result<(), DeviceError> {
    let blk = layer
        .block
        .as_ref()
        .ok_or_else(|| unsupported(format!("layer {index}: missing block-residual state")))?;
    let attn: &DeviceAttention = layer
        .attention
        .as_ref()
        .ok_or_else(|| unsupported(format!("layer {index}: missing attention block")))?;
    let heads = attn.head_count;
    let kv_heads = attn.kv_heads;
    let head_dim = attn.head_dim;
    let q_dim = attn.q_dim;
    let kv_dim = attn.kv_stride;

    copy_d2d(cuda, &ls.layer_input, 0, &scratch.x, 0, hidden)?;

    let queries = blk
        .block_residual
        .as_ref()
        .ok_or_else(|| unsupported(format!("layer {index}: missing block residual queries")))?;
    let (attn_norm, _) = layer.single_norms()?;
    let q_ready = (mode == Int8Decode::Fast)
        .then(|| quantised_width(&attn.wq))
        .flatten();
    let shared_qkv_input = !blk.full && !has_messages;
    let fused_in_norm = queries
        .attn
        .as_ref()
        .is_some_and(|_| queries.attn_rows == 1)
        && !has_messages;

    if let Some(attn_q) = &queries.attn
        && fused_in_norm
    {
        let section = span!(
            cuda,
            Op::BlockResidual,
            cost::norm(hidden, q_ready),
            "L{index} block_residual_in"
        );
        let rows = *block_count + 1;
        block_residual_rmsnorm_quant(
            cuda,
            if *block_count > 0 {
                Some(&ls.block_rows)
            } else {
                None
            },
            &ls.layer_input,
            attn_q,
            &mut ls.q_normed,
            blk.full.then_some(&mut ls.k_input),
            attn_norm,
            BLOCK_RESIDUAL_EPS,
            eps,
            rows,
            hidden,
            hidden,
            q_ready.map(|cols| QuantTarget {
                xq: &mut scratch.x_quant,
                xs: &mut scratch.x_scale,
                cols,
            }),
        )?;
        if blk.full {
            copy_d2d(cuda, &ls.v_input, 0, &ls.k_input, 0, hidden)?;
        } else {
            if matches!(blk.key_conv, Some(DeviceDepthwiseConv::Dynamic { .. })) {
                copy_d2d(cuda, &ls.k_normed, 0, &ls.q_normed, 0, hidden)?;
            }
            if matches!(blk.value_conv, Some(DeviceDepthwiseConv::Dynamic { .. })) {
                copy_d2d(cuda, &ls.v_normed, 0, &ls.q_normed, 0, hidden)?;
            }
        }
        drop(section);
    } else {
        let section = span!(
            cuda,
            Op::BlockResidual,
            Cost::traffic(0),
            "L{index} block_residual_in"
        );
        match &queries.attn {
            None => {
                copy_d2d(cuda, &ls.q_input, 0, &ls.layer_input, 0, hidden)?;
                copy_d2d(cuda, &ls.k_input, 0, &ls.layer_input, 0, hidden)?;
                copy_d2d(cuda, &ls.v_input, 0, &ls.layer_input, 0, hidden)?;
            }
            Some(attn_q) => {
                let rows = *block_count + 1;
                // One query feeds Q, K and V alike; three feed one each.
                block_residual_multi_into(
                    cuda,
                    if *block_count > 0 {
                        Some(&ls.block_rows)
                    } else {
                        None
                    },
                    &ls.layer_input,
                    attn_q,
                    &mut [&mut ls.q_input, &mut ls.k_input, &mut ls.v_input],
                    BLOCK_RESIDUAL_EPS,
                    rows,
                    queries.attn_rows,
                    1,
                    hidden,
                    hidden,
                )?;
            }
        }
        drop(section);

        // 1b. Cross-pass message gates on Q, K, V inputs.
        if has_messages {
            let _mg = span!(
                cuda,
                Op::MessageGate,
                Cost::traffic(0),
                "L{index} message_gate_in"
            );
            let ctrl = blk.controllers.as_ref().ok_or_else(|| {
                unsupported(format!("layer {index}: missing message controllers"))
            })?;
            let is_dense = |w: &Resident| {
                matches!(
                    w.layout,
                    ResidentLayout::DenseBf16 | ResidentLayout::DenseF32
                )
            };
            let gates = [&ctrl.attn, &ctrl.key, &ctrl.value];
            let r0 = gates[0].rank;
            let batch_down = gates.iter().all(|g| {
                g.rank == r0
                    && is_dense(&g.down)
                    && g.down.stride == 2 * hidden
                    && g.down.layout == gates[0].down.layout
            });
            let batch_up = r0 <= 256
                && gates.iter().all(|g| {
                    g.rank == r0
                        && is_dense(&g.forget)
                        && g.forget.layout == gates[0].forget.layout
                        && g.gain.layout == gates[0].forget.layout
                        && g.forget.stride == r0
                        && g.gain.stride == r0
                });
            if batch_down && batch_up {
                message_gate_down_batch3(
                    cuda,
                    &mut ls.gate_rank,
                    &mut ls.q_input,
                    &mut ls.k_input,
                    &mut ls.v_input,
                    &ls.message_out,
                    [
                        &gates[0].down.buffers.primary,
                        &gates[1].down.buffers.primary,
                        &gates[2].down.buffers.primary,
                    ],
                    eps,
                    hidden,
                    r0,
                )?;
                message_gate_up_blend_batch3(
                    cuda,
                    &mut ls.q_input,
                    &mut ls.k_input,
                    &mut ls.v_input,
                    &ls.message_out,
                    &ls.gate_rank,
                    [
                        &gates[0].forget.buffers.primary,
                        &gates[1].forget.buffers.primary,
                        &gates[2].forget.buffers.primary,
                    ],
                    [
                        &gates[0].gain.buffers.primary,
                        &gates[1].gain.buffers.primary,
                        &gates[2].gain.buffers.primary,
                    ],
                    hidden,
                    r0,
                )?;
            } else {
                for (slot, gate, target) in [
                    (0usize, &ctrl.attn, &mut ls.q_input),
                    (1, &ctrl.key, &mut ls.k_input),
                    (2, &ctrl.value, &mut ls.v_input),
                ] {
                    run_message_gate(
                        cuda,
                        blas,
                        mode,
                        gate,
                        target,
                        &ls.message_out,
                        slot,
                        hidden,
                        eps,
                        &mut ls.gate_concat,
                        &mut ls.gate_rank,
                        &mut ls.gate_forget,
                        &mut ls.gate_gain,
                        &mut scratch.bf16_act,
                        &mut scratch.x_quant,
                        &mut scratch.x_scale,
                    )?;
                }
            }
        }

        let section = span!(
            cuda,
            Op::RmsNorm,
            cost::norm(hidden, q_ready),
            "L{index} input_norms [1x{hidden}]"
        );
        // 2. Q input norm (K and V norms fuse quantization just before wk/wv when distinct).
        let _p = PhaseScope::new(cuda, Phase::AttnNorm);
        ResidualRmsNorm {
            x: &mut ls.q_input,
            branch: None,
            post_weight: None,
            scale: 1.0,
            norm_weight: attn_norm,
            out: &mut ls.q_normed,
            quant: q_ready.map(|cols| QuantTarget {
                xq: &mut scratch.x_quant,
                xs: &mut scratch.x_scale,
                cols,
            }),
            eps,
            n: hidden,
            round_x: false,
            round_norm: false,
        }
        .run(cuda)?;
        if shared_qkv_input {
            if matches!(blk.key_conv, Some(DeviceDepthwiseConv::Dynamic { .. })) {
                copy_d2d(cuda, &ls.k_normed, 0, &ls.q_normed, 0, hidden)?;
            }
            if matches!(blk.value_conv, Some(DeviceDepthwiseConv::Dynamic { .. })) {
                copy_d2d(cuda, &ls.v_normed, 0, &ls.q_normed, 0, hidden)?;
            }
        }
        drop(_p);
        drop(section);
    }

    let section = span!(
        cuda,
        Op::QkvProj,
        cost::matvec(&attn.wq)
            .plus(attn.wk.as_ref().map_or(Cost::traffic(0), cost::matvec))
            .plus(attn.wv.as_ref().map_or(Cost::traffic(0), cost::matvec))
            .plus(
                blk.relative_bias
                    .as_ref()
                    .map_or(Cost::traffic(0), |rb| cost::matvec(&rb.w))
            )
            .plus(
                blk.attn_sink
                    .as_ref()
                    .map_or(Cost::traffic(0), cost::matvec)
            )
            .plus(attn.gate.as_ref().map_or(Cost::traffic(0), cost::matvec)),
        "L{index} qkv_proj [1x{hidden}]"
    );
    // 3. Projections from q_normed (grouped so BF16 conversion runs once),
    // plus fused norm+quant and projection for K/V when K/V have distinct inputs.
    let _p = PhaseScope::new(cuda, Phase::QkvProj);
    let wk = attn
        .wk
        .as_ref()
        .ok_or_else(|| unsupported(format!("layer {index}: missing wk")))?;
    let wv = attn
        .wv
        .as_ref()
        .ok_or_else(|| unsupported(format!("layer {index}: missing wv")))?;
    {
        let mut q_targets: Vec<(&Resident, &mut DeviceBuffer)> = Vec::with_capacity(6);
        q_targets.push((&attn.wq, &mut scratch.q));
        if shared_qkv_input {
            q_targets.push((wk, &mut scratch.k));
            q_targets.push((wv, &mut scratch.v));
        }
        if let Some(rb) = &blk.relative_bias {
            q_targets.push((&rb.w, &mut ls.rel));
        }
        if let Some(sink_w) = &blk.attn_sink {
            q_targets.push((sink_w, &mut ls.sinks));
        }
        if let Some(gate_w) = &attn.gate {
            q_targets.push((gate_w, &mut scratch.gate));
        }
        project_group_decode(
            cuda,
            blas,
            mode,
            &ls.q_normed,
            &mut q_targets,
            &mut scratch.bf16_act,
            &mut scratch.x_quant,
            &mut scratch.x_scale,
            q_ready,
        )?;
    }
    if !shared_qkv_input {
        let (k_norm_w, v_norm_w) = if blk.full {
            (
                blk.key_input_norm
                    .as_ref()
                    .ok_or_else(|| unsupported(format!("layer {index}: missing key input norm")))?,
                blk.value_input_norm.as_ref().ok_or_else(|| {
                    unsupported(format!("layer {index}: missing value input norm"))
                })?,
            )
        } else {
            (attn_norm, attn_norm)
        };
        let k_ready = (mode == Int8Decode::Fast)
            .then(|| quantised_width(wk))
            .flatten();
        ResidualRmsNorm {
            x: &mut ls.k_input,
            branch: None,
            post_weight: None,
            scale: 1.0,
            norm_weight: k_norm_w,
            out: &mut ls.k_normed,
            quant: k_ready.map(|cols| QuantTarget {
                xq: &mut scratch.x_quant,
                xs: &mut scratch.x_scale,
                cols,
            }),
            eps,
            n: hidden,
            round_x: false,
            round_norm: false,
        }
        .run(cuda)?;
        matvec_selected_ready(
            cuda,
            blas,
            mode,
            wk,
            &mut scratch.k,
            &ls.k_normed,
            &mut scratch.bf16_act,
            &mut scratch.x_quant,
            &mut scratch.x_scale,
            k_ready,
        )?;
        let v_ready = (mode == Int8Decode::Fast)
            .then(|| quantised_width(wv))
            .flatten();
        ResidualRmsNorm {
            x: &mut ls.v_input,
            branch: None,
            post_weight: None,
            scale: 1.0,
            norm_weight: v_norm_w,
            out: &mut ls.v_normed,
            quant: v_ready.map(|cols| QuantTarget {
                xq: &mut scratch.x_quant,
                xs: &mut scratch.x_scale,
                cols,
            }),
            eps,
            n: hidden,
            round_x: false,
            round_norm: false,
        }
        .run(cuda)?;
        matvec_selected_ready(
            cuda,
            blas,
            mode,
            wv,
            &mut scratch.v,
            &ls.v_normed,
            &mut scratch.bf16_act,
            &mut scratch.x_quant,
            &mut scratch.x_scale,
            v_ready,
        )?;
    }

    drop(section);
    let section = span!(
        cuda,
        Op::QkNormRope,
        Cost::traffic(0),
        "L{index} kv_conv_clip"
    );
    let mut stored_kv_in_prep = false;
    let can_fuse_local_prep = !blk.full
        && qk_l2_clip_threshold > 0.0
        && head_dim <= 512
        && head_dim.is_multiple_of(32)
        && matches!(visit.kv.storage, DeviceKvStorage::Q8 { .. })
        && matches!(
            (&blk.key_conv, &blk.value_conv, &visit.conv),
            (
                Some(DeviceDepthwiseConv::Static { kernel: kk, .. }),
                Some(DeviceDepthwiseConv::Static { kernel: vk, .. }),
                [Some(_), Some(_), ..]
            ) if (2..=4).contains(kk) && kk == vk
        );
    if can_fuse_local_prep
        && let (
            Some(DeviceDepthwiseConv::Static {
                weight: k_w,
                kernel: kk,
                ..
            }),
            Some(DeviceDepthwiseConv::Static { weight: v_w, .. }),
            [Some(k_state), Some(v_state), ..],
            DeviceKvStorage::Q8 {
                k: k_q,
                k_scales: k_sc,
                v: v_q,
                v_scales: v_sc,
                blocks_per_row,
            },
        ) = (
            &blk.key_conv,
            &blk.value_conv,
            &mut visit.conv,
            &mut visit.kv.storage,
        )
    {
        let rel_pair = blk
            .relative_bias
            .as_ref()
            .filter(|_| rel_l2_clip_threshold > 0.0)
            .map(|rb| (&mut ls.rel, &rb.clip_scale));
        let (rel_buf, rel_clip) = match rel_pair {
            Some((r, rc)) => (Some(r), Some(rc)),
            None => (None, None),
        };
        inkling_local_qkvr_prep_store_q8(
            cuda,
            &mut scratch.q,
            blk.q_l2_clip.as_ref(),
            &mut scratch.k,
            k_w,
            k_state,
            &mut scratch.v,
            v_w,
            v_state,
            rel_buf,
            rel_clip,
            k_q,
            k_sc,
            v_q,
            v_sc,
            dev_meta,
            position % visit.kv.cache_len,
            visit.kv.cache_len,
            kv_dim,
            *blocks_per_row,
            heads,
            kv_heads,
            head_dim,
            d_rel,
            *kk,
            qk_l2_clip_threshold,
            rel_l2_clip_threshold,
            eps,
        )?;
        stored_kv_in_prep = true;
    } else {
        // 4. Key & value causal depthwise convs, K L2 clip, V unweighted RMSNorm.
        if let Some(conv) = &blk.key_conv {
            run_depthwise_conv_in_place(
                cuda,
                blas,
                mode,
                conv,
                Some(&ls.k_normed),
                &mut scratch.k,
                &mut visit.conv[0],
                &mut ls.dynamic_row,
                &mut scratch.bf16_act,
                &mut scratch.x_quant,
                &mut scratch.x_scale,
            )?;
        }
        if qk_l2_clip_threshold > 0.0 {
            l2_clip_headwise_in_place(
                cuda,
                &mut scratch.k,
                None,
                head_dim,
                kv_heads,
                kv_heads,
                qk_l2_clip_threshold,
            )?;
        }
        if let Some(conv) = &blk.value_conv {
            run_depthwise_conv_in_place(
                cuda,
                blas,
                mode,
                conv,
                Some(&ls.v_normed),
                &mut scratch.v,
                &mut visit.conv[1],
                &mut ls.dynamic_row,
                &mut scratch.bf16_act,
                &mut scratch.x_quant,
                &mut scratch.x_scale,
            )?;
        }
        rms0_headwise_in_place(cuda, &mut scratch.v, eps, head_dim, kv_heads)?;

        // 5. Query scaled L2 clip and full-layer position log scale.
        let use_log_scale = blk.full && log_scaling_alpha != 0.0 && log_scaling_n_floor > 0;
        if let Some(q_clip) = &blk.q_l2_clip
            && qk_l2_clip_threshold > 0.0
        {
            if use_log_scale {
                if let Some(meta) = dev_meta {
                    l2_clip_log_scale_headwise_in_place_dev(
                        cuda,
                        &mut scratch.q,
                        Some(q_clip),
                        head_dim,
                        heads,
                        heads,
                        qk_l2_clip_threshold,
                        meta,
                        log_scaling_alpha,
                        log_scaling_n_floor,
                    )?;
                } else {
                    l2_clip_log_scale_headwise_in_place(
                        cuda,
                        &mut scratch.q,
                        Some(q_clip),
                        head_dim,
                        heads,
                        heads,
                        qk_l2_clip_threshold,
                        position,
                        log_scaling_alpha,
                        log_scaling_n_floor,
                    )?;
                }
            } else {
                l2_clip_headwise_in_place(
                    cuda,
                    &mut scratch.q,
                    Some(q_clip),
                    head_dim,
                    heads,
                    heads,
                    qk_l2_clip_threshold,
                )?;
            }
        }

        // 6. Relative-position bias clip and full-layer position log scale.
        if let Some(rb) = &blk.relative_bias {
            if use_log_scale {
                if let Some(meta) = dev_meta {
                    l2_clip_log_scale_headwise_in_place_dev(
                        cuda,
                        &mut ls.rel,
                        Some(&rb.clip_scale),
                        d_rel,
                        heads,
                        heads,
                        rel_l2_clip_threshold,
                        meta,
                        log_scaling_alpha,
                        log_scaling_n_floor,
                    )?;
                } else {
                    l2_clip_log_scale_headwise_in_place(
                        cuda,
                        &mut ls.rel,
                        Some(&rb.clip_scale),
                        d_rel,
                        heads,
                        heads,
                        rel_l2_clip_threshold,
                        position,
                        log_scaling_alpha,
                        log_scaling_n_floor,
                    )?;
                }
            } else {
                l2_clip_headwise_in_place(
                    cuda,
                    &mut ls.rel,
                    Some(&rb.clip_scale),
                    d_rel,
                    heads,
                    heads,
                    rel_l2_clip_threshold,
                )?;
            }
        }
    }
    drop(_p);

    drop(section);
    let section = span!(cuda, Op::Attention, Cost::traffic(0), "L{index} attn");
    // 7. KV store and biased cached attention (optionally fusing output sigmoid gate + Q8 quant).
    let _p = PhaseScope::new(cuda, Phase::AttnHeads);
    let start = if attn.window > 0 {
        position.saturating_sub(attn.window - 1)
    } else {
        0
    };
    let extras = AttentionBiasInputs {
        sinks: blk.attn_sink.as_ref().map(|_| &ls.sinks),
        rel_bias: blk
            .relative_bias
            .as_ref()
            .map(|rb| (&ls.rel, &rb.proj, d_rel, rb.extent)),
    };
    let dev_step = dev_meta.map(|meta| {
        let positions = if attn.window > 0 {
            (position + 1).min(attn.window)
        } else {
            position + 1
        };
        let n_chunks = decode_chunks(
            positions,
            decode_head_warps(heads, kv_heads, head_dim),
            cuda.sm_count(),
        );
        (meta, attn.window, n_chunks)
    });
    let wants_o_ready = mode == Int8Decode::Fast && quantised_width(&attn.wo) == Some(q_dim);
    let has_gate = attn.gate.is_some();
    let fuse_out_epilogue = visit.kv_valid.is_none()
        && supports_fused_out_gate_quant(head_dim, kv_dim)
        && (has_gate || wants_o_ready);
    store_and_attend_row_epilogue(
        cuda,
        &mut visit.kv,
        &mut scratch.q,
        &scratch.k,
        &scratch.v,
        &mut scratch.attn_out,
        &mut scratch.attn_splits,
        position,
        start,
        dev_step,
        kv_dim,
        head_dim,
        heads,
        kv_heads,
        attn.scale,
        attn_logit_softcap,
        extras,
        fuse_out_epilogue.then(|| AttentionOutEpilogue {
            gate: has_gate.then_some(&scratch.gate),
            per_head: false,
            xq: wants_o_ready.then_some(&mut scratch.x_quant),
            xs: wants_o_ready.then_some(&mut scratch.x_scale),
        }),
        visit.kv_valid.as_ref(),
        stored_kv_in_prep,
    )?;
    drop(_p);

    drop(section);
    let section = span!(cuda, Op::OProj, cost::matvec(&attn.wo), "L{index} o_proj");
    // 8. Output sigmoid gate (fallback if not fused into attention) and O projection.
    let _p = PhaseScope::new(cuda, Phase::OProj);
    let mut o_ready = (fuse_out_epilogue && wants_o_ready).then_some(q_dim);
    if !fuse_out_epilogue && has_gate {
        o_ready = wants_o_ready.then_some(q_dim);
        mul_sigmoid_quant(
            cuda,
            &mut scratch.attn_out,
            &scratch.gate,
            q_dim,
            o_ready.map(|cols| QuantTarget {
                xq: &mut scratch.x_quant,
                xs: &mut scratch.x_scale,
                cols,
            }),
        )?;
    }
    matvec_selected_ready(
        cuda,
        blas,
        mode,
        &attn.wo,
        &mut scratch.proj,
        &scratch.attn_out,
        &mut scratch.bf16_act,
        &mut scratch.x_quant,
        &mut scratch.x_scale,
        o_ready,
    )?;
    drop(_p);

    drop(section);
    let section = span!(
        cuda,
        Op::Residual,
        Cost::traffic(0),
        "L{index} attn_residual"
    );
    // 9. Post-attention conv and block-boundary residual update.
    let boundary = index.is_multiple_of(block_residual_layers.max(1));
    if boundary && *block_count >= ls.max_rows {
        return Err(shape(
            "block_rows",
            format!("layer {index}: block-state stack overflow"),
        ));
    }
    if let Some(DeviceDepthwiseConv::Static { weight, kernel, .. }) = &blk.post_attn_conv {
        let conv_state = visit.conv[2]
            .as_mut()
            .ok_or_else(|| shape("short_conv", "missing post_attn conv state"))?;
        let boundary_dst = boundary.then(|| {
            let off = *block_count * hidden;
            *block_count += 1;
            (&mut ls.block_rows, off)
        });
        causal_short_conv_static_residual(
            cuda,
            &mut ls.residual,
            &scratch.proj,
            weight,
            conv_state,
            &ls.layer_input,
            boundary_dst,
            1,
            hidden,
            *kernel,
        )?;
    } else {
        if let Some(conv) = &blk.post_attn_conv {
            run_depthwise_conv_in_place(
                cuda,
                blas,
                mode,
                conv,
                None,
                &mut scratch.proj,
                &mut visit.conv[2],
                &mut ls.dynamic_row,
                &mut scratch.bf16_act,
                &mut scratch.x_quant,
                &mut scratch.x_scale,
            )?;
        }
        if boundary {
            copy_d2d(
                cuda,
                &ls.block_rows,
                *block_count * hidden,
                &ls.layer_input,
                0,
                hidden,
            )?;
            *block_count += 1;
            copy_d2d(cuda, &ls.residual, 0, &scratch.proj, 0, hidden)?;
        } else {
            copy_d2d(cuda, &ls.residual, 0, &ls.layer_input, 0, hidden)?;
            add_vectors_n(cuda, &mut ls.residual, &scratch.proj, hidden)?;
        }
    }

    drop(section);
    let ffn_ready = ffn_quantised_width(layer, mode);
    // 10. MLP input block residual, optional message gate, FFN norm, FFN, post-FFN conv.
    let mlp_rows = *block_count + 1;
    let (_, ffn_norm) = layer.single_norms()?;
    if !has_messages {
        let section = span!(
            cuda,
            Op::BlockResidual,
            cost::norm(hidden, ffn_ready),
            "L{index} block_residual_mlp"
        );
        let _p = PhaseScope::new(cuda, Phase::FfnNorm);
        block_residual_rmsnorm_quant(
            cuda,
            if *block_count > 0 {
                Some(&ls.block_rows)
            } else {
                None
            },
            &ls.residual,
            &queries.ffn,
            &mut ls.mlp_normed,
            None,
            ffn_norm,
            BLOCK_RESIDUAL_EPS,
            eps,
            mlp_rows,
            hidden,
            hidden,
            ffn_ready.map(|cols| QuantTarget {
                xq: &mut scratch.x_quant,
                xs: &mut scratch.x_scale,
                cols,
            }),
        )?;
        drop(_p);
        drop(section);
    } else {
        let section = span!(
            cuda,
            Op::BlockResidual,
            Cost::traffic(0),
            "L{index} block_residual_mlp"
        );
        block_residual_multi(
            cuda,
            if *block_count > 0 {
                Some(&ls.block_rows)
            } else {
                None
            },
            &ls.residual,
            &queries.ffn,
            &mut ls.mlp_input,
            BLOCK_RESIDUAL_EPS,
            mlp_rows,
            1,
            1,
            hidden,
            hidden,
            hidden,
        )?;
        drop(section);
        let _mg = span!(
            cuda,
            Op::MessageGate,
            Cost::traffic(0),
            "L{index} message_gate_mlp"
        );
        let ctrl = blk
            .controllers
            .as_ref()
            .ok_or_else(|| unsupported(format!("layer {index}: missing message controllers")))?;
        let can_fuse_mg_norm = ctrl.mlp.rank <= 256
            && matches!(
                (&ctrl.mlp.forget.layout, &ctrl.mlp.gain.layout),
                (ResidentLayout::DenseBf16, ResidentLayout::DenseBf16)
                    | (ResidentLayout::DenseF32, ResidentLayout::DenseF32)
            )
            && ctrl.mlp.forget.stride == ctrl.mlp.rank
            && ctrl.mlp.gain.stride == ctrl.mlp.rank
            && ffn_ready.is_none_or(|cols| cols == hidden);
        if can_fuse_mg_norm {
            let msg_offset = 3 * hidden;
            if matches!(
                ctrl.mlp.down.layout,
                ResidentLayout::DenseBf16 | ResidentLayout::DenseF32
            ) && ctrl.mlp.down.stride == 2 * hidden
            {
                message_gate_down(
                    cuda,
                    &mut ls.gate_rank,
                    &ls.mlp_input,
                    &ls.message_out,
                    msg_offset,
                    &ctrl.mlp.down.buffers.primary,
                    eps,
                    hidden,
                    ctrl.mlp.rank,
                )?;
            } else {
                rms0_concat_pair(
                    cuda,
                    &mut ls.gate_concat,
                    &ls.mlp_input,
                    &ls.message_out,
                    msg_offset,
                    eps,
                    hidden,
                    1,
                )?;
                project(
                    cuda,
                    blas,
                    mode,
                    &ctrl.mlp.down,
                    &mut ls.gate_rank,
                    &ls.gate_concat,
                    &mut scratch.bf16_act,
                    &mut scratch.x_quant,
                    &mut scratch.x_scale,
                )?;
            }
            message_gate_up_blend_rmsnorm_quant(
                cuda,
                &mut ls.mlp_input,
                &mut ls.mlp_normed,
                &ls.message_out,
                msg_offset,
                &ls.gate_rank,
                &ctrl.mlp.forget.buffers.primary,
                &ctrl.mlp.gain.buffers.primary,
                ffn_norm,
                eps,
                hidden,
                ctrl.mlp.rank,
                ffn_ready.map(|cols| QuantTarget {
                    xq: &mut scratch.x_quant,
                    xs: &mut scratch.x_scale,
                    cols,
                }),
            )?;
            drop(_mg);
        } else {
            run_message_gate(
                cuda,
                blas,
                mode,
                &ctrl.mlp,
                &mut ls.mlp_input,
                &ls.message_out,
                3,
                hidden,
                eps,
                &mut ls.gate_concat,
                &mut ls.gate_rank,
                &mut ls.gate_forget,
                &mut ls.gate_gain,
                &mut scratch.bf16_act,
                &mut scratch.x_quant,
                &mut scratch.x_scale,
            )?;
            drop(_mg);
            let section = span!(
                cuda,
                Op::RmsNorm,
                cost::norm(hidden, ffn_ready),
                "L{index} ffn_norm [1x{hidden}]"
            );
            let _p = PhaseScope::new(cuda, Phase::FfnNorm);
            ResidualRmsNorm {
                x: &mut ls.mlp_input,
                branch: None,
                post_weight: None,
                scale: 1.0,
                norm_weight: ffn_norm,
                out: &mut ls.mlp_normed,
                quant: ffn_ready.map(|cols| QuantTarget {
                    xq: &mut scratch.x_quant,
                    xs: &mut scratch.x_scale,
                    cols,
                }),
                eps,
                n: hidden,
                round_x: false,
                round_norm: false,
            }
            .run(cuda)?;
            drop(_p);
            drop(section);
        }
    }
    let _p = PhaseScope::new(cuda, Phase::Ffn);
    let mut ran_routed = false;
    match &mut layer.ffn {
        DeviceFfn::HostRouted(host) => {
            let _r = span!(
                cuda,
                Op::RoutedFfn,
                Cost::traffic(0),
                "L{index} routed_ffn [1 row]"
            );
            let pre_quant = ffn_ready.map(|_| (&scratch.x_quant, &scratch.x_scale));
            host.run_with_shared_ready(
                cuda,
                blas,
                mode,
                &ls.mlp_normed,
                &mut scratch.proj,
                pre_quant,
                Some(&mut scratch.cold_stage),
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
            let pre_quant = ffn_ready.map(|_| (&scratch.x_quant, &scratch.x_scale));
            routed.run_graphed(
                cuda,
                blas,
                mode,
                index,
                &ls.mlp_normed,
                &mut scratch.proj,
                pre_quant,
                graphs.as_deref_mut(),
            )?;
            ran_routed = true;
        }
        DeviceFfn::Dense(_) | DeviceFfn::HostDense(_) => {}
    }
    if !ran_routed {
        copy_d2d(cuda, &scratch.norm, 0, &ls.mlp_normed, 0, hidden)?;
        run_ffn(cuda, blas, scratch, layer, hidden, mode, ffn_ready, graphs)?;
    }
    drop(_p);

    let section = span!(
        cuda,
        Op::Residual,
        Cost::traffic(0),
        "L{index} ffn_residual"
    );
    if let Some(DeviceDepthwiseConv::Static { weight, kernel, .. }) = &blk.post_ffn_conv {
        let conv_state = visit.conv[3]
            .as_mut()
            .ok_or_else(|| shape("short_conv", "missing post_ffn conv state"))?;
        causal_short_conv_static_residual(
            cuda,
            &mut scratch.x,
            &scratch.proj,
            weight,
            conv_state,
            &ls.residual,
            None,
            1,
            hidden,
            *kernel,
        )?;
    } else {
        if let Some(conv) = &blk.post_ffn_conv {
            run_depthwise_conv_in_place(
                cuda,
                blas,
                mode,
                conv,
                None,
                &mut scratch.proj,
                &mut visit.conv[3],
                &mut ls.dynamic_row,
                &mut scratch.bf16_act,
                &mut scratch.x_quant,
                &mut scratch.x_scale,
            )?;
        }

        copy_d2d(cuda, &scratch.x, 0, &ls.residual, 0, hidden)?;
        add_vectors_n(cuda, &mut scratch.x, &scratch.proj, hidden)?;
    }
    drop(section);
    Ok(())
}

/// Default prompt chunk size cap for looped block-residual batched prefill.
/// Sized so a typical prompt fits in one or two balanced chunks when scratch
/// allocates, streaming host-resident experts far fewer times than 256-row
/// chunks while still stepping down gracefully under tight VRAM.
const LOOPED_PREFILL_CHUNK: usize = 1024;

/// Maximum device byte budget for the tiled relative-position bias table
/// (`[attn_tile_cap, heads, extent]` f32). Capping the table to 6 MiB bounds
/// `rel_table` to a fixed 64-row tile on Inkling-2-Mini (`96 KiB/tok`) instead
/// of scaling linearly with the outer prefill chunk `cap`.
const REL_TABLE_MAX_BYTES: usize = 6 << 20;

/// Minimum sub-chunk rows for tiled attention when capping `rel_table`.
/// Matches `WARP_ROWS * 16 = 64` so Ampere MMA attention tiles stay full.
const REL_TABLE_MIN_TILE_ROWS: usize = 64;

/// Cross-pass scratch only allocated when the looped block runs more than one pass.
struct LoopedMultiPassBatch {
    pre_hidden: DeviceBuffer,
    previous_rows: Option<DeviceBuffer>,
    max_prev_rows: usize,
    previous_hidden: DeviceBuffer,
    message_out: DeviceBuffer,
    gate_rank: DeviceBuffer,
}

/// Reusable device scratch for batched prefill of up to `cap` tokens.
///
/// Disjoint intra-layer `[cap, hidden]` intermediates share the five-buffer
/// pool `h` (`q/k/v_input`, `q/k/v_normed`, `proj`, `residual`, `mlp_input`,
/// `mlp_normed`, `gate_forget`, `gate_gain`, and final `block_outs`), while
/// `x` stays immutable across each layer until the final FFN residual update
/// (eliminating `layer_input`) and `attn_out` doubles as `gate_concat` during
/// message-gate phases when attention output is dead.
struct LoopedBatch {
    cap: usize,
    /// Sub-chunk row limit for tiled attention (`rel_table`, `q8_ring`, `fp4_ring`).
    attn_tile_cap: usize,
    x: DeviceBuffer,
    h: [DeviceBuffer; 5],
    q: DeviceBuffer,
    k: DeviceBuffer,
    v: DeviceBuffer,
    attn_out: DeviceBuffer,
    gate: Option<DeviceBuffer>,
    rel: Option<DeviceBuffer>,
    sinks: Option<DeviceBuffer>,
    dynamic_rows: Option<DeviceBuffer>,
    block_rows: DeviceBuffer,
    multi_pass: Option<LoopedMultiPassBatch>,
    row_in: DeviceBuffer,
    row_out: DeviceBuffer,
    gemm: GemmScratch,
    moe: MoeBatchScratch,
    max_rows: usize,
    /// Attention takes the tiled kernels where they apply; off, it takes the
    /// per-row batch kernel (`DeviceModel::force_untiled_prefill_attention`).
    tiled: bool,
    /// `[attn_tile_cap, heads, extent]` relative-bias table the tiled kernels
    /// read, for models with a relative bias.
    rel_table: Option<DeviceBuffer>,
    /// Staging for a q8 chunk that wraps a sliding-window ring.
    q8_ring: Option<Q8ChunkStaging>,
    /// Staging for an fp4 chunk that wraps a sliding-window ring.
    fp4_ring: Option<Fp4ChunkStaging>,
}

impl LoopedBatch {
    fn new(
        cuda: &Cuda,
        model: &DeviceModel,
        cap: usize,
        allow_stream: bool,
    ) -> Result<Self, CudaError> {
        if model.inject_batch_alloc_failure {
            cuda.alloc_u8(usize::MAX / 2)?;
        }
        let dims = &model.dims;
        let looped = model
            .looped
            .as_deref()
            .expect("LoopedBatch requires looped state");
        let hidden = dims.hidden;
        let max_q_dim = dims.max_q_dim;
        let max_kv_stride = dims.max_kv_stride;
        let max_heads = dims.head_count.max(1);
        let max_rel = looped.scratch.rel.len().max(1);
        let max_dynamic = looped.scratch.dynamic_row.len().max(1);
        let max_rank = looped.scratch.gate_rank.len().max(1);
        let max_rows = looped.scratch.max_rows;
        let has_attn_gate = model
            .layers
            .iter()
            .any(|l| l.attention.as_ref().is_some_and(|a| a.gate.is_some()));
        let has_sinks = model
            .layers
            .iter()
            .any(|l| l.block.as_ref().is_some_and(|b| b.attn_sink.is_some()));
        let has_dynamic_conv = model.layers.iter().any(|l| {
            l.block.as_ref().is_some_and(|b| {
                [
                    b.key_conv.as_ref(),
                    b.value_conv.as_ref(),
                    b.post_attn_conv.as_ref(),
                    b.post_ffn_conv.as_ref(),
                ]
                .into_iter()
                .flatten()
                .any(|c| matches!(c, DeviceDepthwiseConv::Dynamic { .. }))
            })
        });
        let loop_start = looped.loop_start.min(model.layers.len());
        let loop_end = looped.loop_end.min(model.layers.len());
        let has_multi_pass = loop_start < loop_end && looped.passes > 1;
        let max_extent = model
            .layers
            .iter()
            .filter_map(|layer| layer.block.as_ref()?.relative_bias.as_ref())
            .map(|rb| rb.extent)
            .max();
        let attn_tile_cap = match max_extent {
            Some(extent) => {
                let per_tok = max_heads.saturating_mul(extent).saturating_mul(4).max(1);
                (REL_TABLE_MAX_BYTES / per_tok).clamp(REL_TABLE_MIN_TILE_ROWS.min(cap), cap)
            }
            None => cap,
        };
        let rel_table = match max_extent {
            Some(extent) => Some(cuda.alloc_f32(attn_tile_cap * max_heads * extent)?),
            None => None,
        };
        let q8_ring = if model.kv_type() == DeviceKvType::Q8
            && model
                .layers
                .iter()
                .any(|layer| layer.attention.as_ref().is_some_and(|a| a.window > 0))
        {
            Some(Q8ChunkStaging::new(cuda, attn_tile_cap, max_kv_stride)?)
        } else {
            None
        };
        let fp4_ring = if model.kv_type() == DeviceKvType::Fp4
            && model
                .layers
                .iter()
                .any(|layer| layer.attention.as_ref().is_some_and(|a| a.window > 0))
        {
            Some(Fp4ChunkStaging::new(cuda, attn_tile_cap, max_kv_stride)?)
        } else {
            None
        };

        let widest = if has_multi_pass {
            dims.max_activation().max(2 * hidden).max(max_rank)
        } else {
            dims.max_activation()
        };
        let blocks = widest.div_ceil(32);
        let two_term = model.mma_terms == MmaTerms::Two;
        let bf16 = vec![cuda.alloc_bf16(cap * widest)?];
        let gemm = GemmScratch {
            bf16,
            xq: cuda.alloc_i8(cap * blocks * 32)?,
            xsc: cuda.alloc_f32(cap * blocks)?,
            // Single-term MMA never writes residual activations; a 1-element
            // allocation keeps the 256-byte cudaMalloc alignment that `hilo`
            // checks without reserving the full `[cap, blocks * 32]` buffer.
            xq2: cuda.alloc_i8(if two_term { cap * blocks * 32 } else { 1 })?,
            xsc2: cuda.alloc_f32(if two_term { cap * blocks } else { 1 })?,
            reuse: Default::default(),
        };

        let gate = has_attn_gate
            .then(|| cuda.alloc_f32(cap * max_q_dim))
            .transpose()?;
        let rel = max_extent
            .is_some()
            .then(|| cuda.alloc_f32(cap * max_rel))
            .transpose()?;
        let sinks = has_sinks
            .then(|| cuda.alloc_f32(cap * max_heads))
            .transpose()?;
        let dynamic_rows = has_dynamic_conv
            .then(|| cuda.alloc_f32(cap * max_dynamic))
            .transpose()?;
        let multi_pass = if has_multi_pass {
            let step = looped.block_residual_layers.max(1);
            let loop_boundaries = (loop_start..loop_end)
                .filter(|index| index.is_multiple_of(step))
                .count();
            // `save_previous_rows` skips the first boundary appended inside the
            // loop pass (`start = pre_count + 1`).
            let max_prev_rows = loop_boundaries.saturating_sub(1);
            let previous_rows = (max_prev_rows > 0)
                .then(|| cuda.alloc_f32(max_prev_rows * cap * hidden))
                .transpose()?;
            Some(LoopedMultiPassBatch {
                pre_hidden: cuda.alloc_f32(cap * hidden)?,
                previous_rows,
                max_prev_rows,
                previous_hidden: cuda.alloc_f32(cap * hidden)?,
                message_out: cuda.alloc_f32(4 * cap * hidden)?,
                gate_rank: cuda.alloc_f32(cap * max_rank)?,
            })
        } else {
            None
        };
        let attn_out_width = if has_multi_pass {
            max_q_dim.max(2 * hidden)
        } else {
            max_q_dim
        };

        let batch = Self {
            cap,
            attn_tile_cap,
            x: cuda.alloc_f32(cap * hidden)?,
            h: [
                cuda.alloc_f32(cap * hidden)?,
                cuda.alloc_f32(cap * hidden)?,
                cuda.alloc_f32(cap * hidden)?,
                cuda.alloc_f32(cap * hidden)?,
                cuda.alloc_f32(cap * hidden)?,
            ],
            q: cuda.alloc_f32(cap * max_q_dim)?,
            k: cuda.alloc_f32(cap * max_kv_stride)?,
            v: cuda.alloc_f32(cap * max_kv_stride)?,
            attn_out: cuda.alloc_f32(cap * attn_out_width)?,
            gate,
            rel,
            sinks,
            dynamic_rows,
            block_rows: cuda.alloc_f32(max_rows * cap * hidden)?,
            multi_pass,
            row_in: cuda.alloc_f32(hidden)?,
            row_out: cuda.alloc_f32(hidden)?,
            gemm,
            moe: MoeBatchScratch::preallocate(cuda, model, cap, allow_stream)?,
            max_rows,
            tiled: !model.untiled_prefill_attention,
            rel_table,
            q8_ring,
            fp4_ring,
        };
        super::ensure_prefill_headroom(cuda)?;
        Ok(batch)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum LoopedLogitsMode {
    None,
    LastRow,
    AllRows,
    AllRowsArgmax,
}

impl DeviceModel {
    /// Batched chunked prefill for block-residual / looped decoders.
    ///
    /// Runs every dense projection through batched GEMM, causal short convs
    /// across the chunk, batched attention when the KV ring does not wrap, and
    /// expert-grouped MoE (`moe_block_seq`) for host-routed layers. The output
    /// head runs only on the final token of the final chunk.
    pub(super) fn prefill_looped(
        &mut self,
        tokens: &[u32],
        suppress_sidecar: bool,
        compute_logits: bool,
    ) -> Result<Vec<f32>, DeviceError> {
        let n = tokens.len();
        if n < 2 {
            return self.prefill_serial(
                tokens,
                None,
                "fewer than two tokens: batched prefill needs at least two rows".into(),
                suppress_sidecar,
                compute_logits,
            );
        }
        // Release any cached verify / decode scratch before reusing or probing
        // the prefill chunk size so multi-turn prefills never hold two
        // `LoopedBatch`es at once. Preserve any already-allocated prefill batch
        // across calls when VRAM headroom permits to avoid repeated
        // `cudaMalloc`/`cudaFree` churn on every prefill.
        let cached_prefill = if !self.inject_batch_alloc_failure {
            let cached = self
                .looped
                .as_deref_mut()
                .and_then(|l| l.prefill_batch.take());
            self.evict_idle_verify_buffers();
            cached
        } else {
            None
        };
        let tap_cap_limit = self
            .looped
            .as_deref()
            .and_then(|l| l.taps.as_ref())
            .map(|t| t.cap);
        let max_cap = match self.prefill_batch_rows_cap {
            0 => n.min(LOOPED_PREFILL_CHUNK),
            limit => n.min(limit),
        };
        let max_cap = match tap_cap_limit {
            Some(tcap) => max_cap.min(tcap),
            None => max_cap,
        };
        // Step down by balanced chunk counts (`ceil(n / chunks)`) before
        // halving, so an 840-token prompt tries 420 -> 280 -> 210 rather than
        // dropping straight from 256 to 128 and doubling host-expert passes.
        // Allocate any active sidecar batch taps inside the probe so both
        // `ensure_pooled` and `ensure_prefill_headroom` account for them.
        let reused_batch = if let Some(mut b) = cached_prefill {
            let can_reuse = !self.inject_batch_alloc_failure
                && b.cap >= max_cap
                && self
                    .prepare_sidecar_batch_slot(suppress_sidecar, max_cap)
                    .is_ok()
                && self
                    .cuda
                    .mem_info()
                    .is_ok_and(|(free, _)| free >= super::PREFILL_WORKSPACE_HEADROOM);
            if can_reuse {
                b.tiled = !self.untiled_prefill_attention;
                Some(b)
            } else {
                self.release_sidecar_batch_slot();
                drop(b);
                None
            }
        } else {
            None
        };
        let mut batch = match reused_batch {
            Some(b) => b,
            None => match self.probe_looped_prefill_batch(
                n,
                max_cap,
                suppress_sidecar,
                super::PREFILL_WORKSPACE_HEADROOM,
            ) {
                Ok(b) => Box::new(b),
                Err(error) => {
                    let reason =
                        format!("looped batch scratch for {n} rows did not allocate: {error}");
                    return self.prefill_serial(
                        tokens,
                        None,
                        reason,
                        suppress_sidecar,
                        compute_logits,
                    );
                }
            },
        };
        let chunk_rows = batch.cap.min(max_cap).max(1);
        let total_chunks = n.div_ceil(chunk_rows);
        let start_pos = self.pos;
        let run_result = (|| -> Result<Vec<f32>, DeviceError> {
            if let Some(looped) = self.looped.as_deref_mut()
                && looped.has_adaptive()
            {
                if start_pos == 0 {
                    looped.reset_kv_valid(&self.cuda)?;
                } else {
                    looped.mark_kv_valid_range(&self.cuda, start_pos, n)?;
                }
            }
            let mut logits = Vec::new();
            for (chunk_idx, chunk) in tokens.chunks(chunk_rows).enumerate() {
                let is_last = chunk_idx + 1 == total_chunks;
                let chunk_start = self.pos;
                let mode = if is_last && compute_logits {
                    LoopedLogitsMode::LastRow
                } else {
                    LoopedLogitsMode::None
                };
                let sidecar_slot =
                    if !suppress_sidecar && let Some(cap) = self.sidecar_capture.as_mut() {
                        cap.prepare_slot(
                            &self.cuda,
                            SidecarCaptureSlot::Batch,
                            chunk.len(),
                            self.dims.hidden,
                        )?;
                        Some(SidecarCaptureSlot::Batch)
                    } else {
                        None
                    };
                let (mut rows, _) = self.prefill_looped_chunk(
                    chunk,
                    &mut batch,
                    LoopedBatchTarget::Prefill {
                        start_pos: chunk_start,
                    },
                    mode,
                    None,
                    false,
                    sidecar_slot,
                )?;
                self.inject_mtp_taps_if_active(chunk_start, chunk.len())?;
                if let Some(slot) = sidecar_slot {
                    self.commit_sidecar_taps(chunk_start, chunk.len(), slot, false)?;
                }
                if is_last {
                    logits = rows.pop().unwrap_or_default();
                }
            }
            Ok(logits)
        })();
        self.release_sidecar_batch_slot();
        if run_result.is_ok()
            && self
                .cuda
                .mem_info()
                .is_ok_and(|(free, _)| free >= super::PREFILL_WORKSPACE_HEADROOM)
            && let Some(looped) = self.looped.as_deref_mut()
        {
            looped.prefill_batch = Some(batch);
        }
        let logits = run_result?;
        self.prefill_stats = PrefillStats {
            batched: true,
            prompt_tokens: n,
            chunks: total_chunks,
            chunk_rows,
            fallback_reason: None,
        };
        Ok(logits)
    }

    fn probe_looped_prefill_batch(
        &mut self,
        n: usize,
        max_cap: usize,
        suppress_sidecar: bool,
        min_free_headroom: usize,
    ) -> Result<LoopedBatch, DeviceError> {
        let mut chunks_try = n.div_ceil(max_cap.max(1)).max(1);
        let mut cap = max_cap;
        loop {
            let attempt = self
                .prepare_sidecar_batch_slot(suppress_sidecar, cap)
                .and_then(|()| {
                    let batch = LoopedBatch::new(&self.cuda, self, cap, true)?;
                    let (free, _) = self.cuda.mem_info()?;
                    if free < min_free_headroom {
                        return Err(CudaError::invalid(
                            "prefill batch",
                            format!(
                                "insufficient free VRAM after batch scratch ({free} B < {min_free_headroom} B)"
                            ),
                        )
                        .into());
                    }
                    Ok(batch)
                });
            match attempt {
                Ok(b) => return Ok(b),
                Err(_) if cap > 2 => {
                    self.release_sidecar_batch_slot();
                    chunks_try += 1;
                    let balanced = n.div_ceil(chunks_try).min(max_cap);
                    cap = if balanced < cap {
                        balanced.max(2)
                    } else {
                        (cap / 2).max(2)
                    };
                }
                Err(error) => {
                    self.release_sidecar_batch_slot();
                    return Err(error);
                }
            }
        }
    }

    /// Runs a speculative verification batch of `tokens` (`1..=max_verify_batch`)
    /// through the looped model using the persistent verify scratch, recording
    /// conv rollback history and hidden taps, and returns trimmed logits for
    /// every row.
    pub(super) fn verify_tokens_looped(
        &mut self,
        tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>, DeviceError> {
        let (rows, _) =
            self.verify_tokens_looped_with_sidecar(tokens, LoopedLogitsMode::AllRows, None)?;
        Ok(rows)
    }

    /// Sync-free greedy variant of [`Self::verify_tokens_looped`] that reduces
    /// `[n, keep_vocab]` logits via device argmax and downloads only `n` `i32`s.
    pub(super) fn verify_tokens_looped_argmax(
        &mut self,
        tokens: &[u32],
    ) -> Result<Vec<i32>, DeviceError> {
        let (_, ids) =
            self.verify_tokens_looped_with_sidecar(tokens, LoopedLogitsMode::AllRowsArgmax, None)?;
        Ok(ids)
    }

    pub(super) fn verify_tokens_looped_with_sidecar(
        &mut self,
        tokens: &[u32],
        logits_mode: LoopedLogitsMode,
        sidecar_slot: Option<SidecarCaptureSlot>,
    ) -> Result<(Vec<Vec<f32>>, Vec<i32>), DeviceError> {
        let n = tokens.len();
        if n == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let max_verify = self.looped.as_deref().map_or(0, |l| l.max_verify_batch);
        if max_verify == 0 || n > max_verify {
            return Err(shape(
                "verify_tokens_looped",
                format!("batch length {n} outside 1..={max_verify}"),
            ));
        }
        if self.pos + n > self.dims.max_context {
            return Err(DeviceError::ContextExceeded {
                pos: self.pos + n,
                max: self.dims.max_context,
            });
        }
        let start = self.pos;
        if self
            .looped
            .as_deref()
            .is_some_and(DeviceLooped::has_ring_kv)
        {
            let mut saved = self
                .looped
                .as_deref_mut()
                .map(|l| std::mem::take(&mut l.ring_saved))
                .unwrap_or_default();
            let save_res = (|| -> Result<(), DeviceError> {
                let looped = self
                    .looped
                    .as_deref()
                    .ok_or_else(|| unsupported("missing looped decoder state"))?;
                for (layer_idx, layer_visits) in looped.visits.iter().enumerate() {
                    for (visit_idx, visit) in layer_visits.iter().enumerate() {
                        if visit.kv.ring {
                            super::prefill::save_cache_ring_rows(
                                &self.cuda, &mut saved, layer_idx, visit_idx, &visit.kv, start, n,
                            )?;
                        }
                    }
                }
                Ok(())
            })();
            if let Some(looped) = self.looped.as_deref_mut() {
                looped.ring_saved = saved;
            }
            save_res?;
        }
        let mut batch = match self
            .looped
            .as_deref_mut()
            .and_then(|l| l.verify_batch.take())
        {
            Some(b) => b,
            // Verify runs with `stream = !record_rollback = false`, so never
            // reserve the 64 MiB `TablePrefillArena` on `verify_batch`.
            // Drop any cached prefill batch first so verify and prefill never
            // hold two `LoopedBatch`es simultaneously under tight VRAM.
            None => {
                if let Some(looped) = self.looped.as_deref_mut() {
                    looped.prefill_batch = None;
                }
                Box::new(LoopedBatch::new(&self.cuda, self, max_verify, false)?)
            }
        };
        batch.tiled = !self.untiled_prefill_attention;
        let result = self.prefill_looped_chunk(
            tokens,
            &mut batch,
            LoopedBatchTarget::Prefill { start_pos: start },
            logits_mode,
            None,
            true,
            sidecar_slot,
        );
        if let Some(looped) = self.looped.as_deref_mut() {
            looped.verify_batch = Some(batch);
            if result.is_ok() {
                looped.verify_start = Some(start);
                looped.verify_len = n;
            }
        }
        result
    }

    /// Restores position and all `(layer, visit, conv_slot)` states to
    /// `start + accepted` after [`Self::verify_tokens_looped`]. Keeps the
    /// rollback buffer active for further truncation until the next forward,
    /// prefill, checkpoint restore, or reset.
    pub(super) fn rollback_verify_looped(&mut self, accepted: usize) -> Result<(), DeviceError> {
        let cuda = &self.cuda;
        let looped = self
            .looped
            .as_deref_mut()
            .ok_or_else(|| unsupported("rollback_verify_looped requires looped state"))?;
        let Some(start) = looped.verify_start else {
            return Err(shape(
                "rollback_verify_looped",
                "called without an active verify batch",
            ));
        };
        let total = looped.verify_len;
        if accepted > total {
            return Err(shape(
                "rollback_verify_looped",
                format!("accepted {accepted} exceeds verify batch length {total}"),
            ));
        }
        self.pos = start + accepted;
        looped.verify_len = accepted;
        if accepted == total {
            return Ok(());
        }
        for layer_visits in &mut looped.visits {
            for visit in layer_visits {
                for slot in 0..4 {
                    if let (Some(st), Some(rb)) = (
                        visit.conv[slot].as_ref(),
                        visit.conv_rollback[slot].as_ref(),
                    ) {
                        let ch = visit.conv_channels[slot];
                        copy_d2d(cuda, st, 0, rb, accepted * ch, st.len())?;
                    }
                }
            }
        }
        for rows in &looped.ring_saved {
            if let Some(visit) = looped
                .visits
                .get(rows.layer)
                .and_then(|v| v.get(rows.visit))
                && visit.kv.ring
            {
                super::prefill::restore_cache_ring_rows(
                    cuda, &visit.kv, rows, start, accepted, total,
                )?;
            }
        }
        Ok(())
    }

    /// Truncates the most recent looped verify batch to absolute position `pos`.
    pub(super) fn truncate_verify_looped(&mut self, pos: usize) -> Result<(), DeviceError> {
        let looped = self
            .looped
            .as_deref()
            .ok_or_else(|| unsupported("truncate_verify_looped requires looped state"))?;
        let Some(start) = looped.verify_start else {
            return Err(shape(
                "truncate_verify_looped",
                "called without an active verify batch",
            ));
        };
        if pos < start || pos > start + looped.verify_len {
            return Err(shape(
                "truncate_verify_looped",
                format!(
                    "pos {pos} outside active verify range {start}..={}",
                    start + looped.verify_len
                ),
            ));
        }
        self.rollback_verify_looped(pos - start)
    }

    pub(super) fn step_batch_looped(
        &mut self,
        seqs: &mut [&mut DeviceSequenceState],
        tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>, DeviceError> {
        let n = tokens.len();
        let vocab = self.output.rows;
        let mut decode_cache = {
            let need_alloc = self
                .looped
                .as_deref()
                .and_then(|l| l.decode_batch.as_deref())
                .is_none_or(|cache| cache.cap < n);
            if need_alloc {
                let cap = n.next_power_of_two().max(4);
                let batch = LoopedBatch::new(&self.cuda, self, cap, false)?;
                let logits = self.cuda.alloc_f32(cap * vocab)?;
                Box::new(LoopedDecodeCache { cap, batch, logits })
            } else {
                self.looped
                    .as_deref_mut()
                    .and_then(|l| l.decode_batch.take())
                    .expect("looped decode batch cache")
            }
        };
        decode_cache.batch.tiled = false;
        let _stage = StageGuard::new(&self.cuda, Stage::Decode, n);
        let run_res = self.prefill_looped_chunk(
            tokens,
            &mut decode_cache.batch,
            LoopedBatchTarget::Decode { seqs },
            LoopedLogitsMode::AllRows,
            Some(&mut decode_cache.logits),
            false,
            None,
        );
        if let Some(looped) = self.looped.as_deref_mut() {
            looped.decode_batch = Some(decode_cache);
        }
        if run_res.is_err() {
            let _ = self.cuda.synchronize();
        }
        let (rows, _) = run_res?;
        for seq in seqs.iter_mut() {
            seq.pos += 1;
        }
        Ok(rows)
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill_looped_chunk(
        &mut self,
        tokens: &[u32],
        batch: &mut LoopedBatch,
        mut target: LoopedBatchTarget<'_, '_>,
        logits_mode: LoopedLogitsMode,
        ext_logits: Option<&mut DeviceBuffer>,
        record_rollback: bool,
        sidecar_slot: Option<SidecarCaptureSlot>,
    ) -> Result<(Vec<Vec<f32>>, Vec<i32>), DeviceError> {
        let n = tokens.len();
        let hidden = self.dims.hidden;
        let vocab = self.dims.vocab;
        let is_decode = matches!(target, LoopedBatchTarget::Decode { .. });
        let eps = self.rms_epsilon;
        let mode = self.int8_decode;
        let keep_vocab = self.output_vocab_len();

        // Gather embeddings on host before opening the GPU upload span so
        // cold mmap page faults are not billed to GPU embed time.
        let mut host = vec![0.0f32; n * hidden];
        let mut row_buf = Vec::with_capacity(hidden);
        for (i, &token) in tokens.iter().enumerate() {
            host_embedding_row(&self.embedding, token, &mut row_buf)?;
            if self.embedding_multiplier != 0.0 && self.embedding_multiplier != 1.0 {
                for v in &mut row_buf {
                    *v *= self.embedding_multiplier;
                }
            }
            if self.mu_p_scale != 1.0 {
                for v in &mut row_buf {
                    *v *= self.mu_p_scale;
                }
            }
            host[i * hidden..(i + 1) * hidden].copy_from_slice(&row_buf);
        }
        let upload_bytes = std::mem::size_of_val(host.as_slice());
        let embed = span!(
            &self.cuda,
            Op::Embed,
            Cost::traffic(upload_bytes),
            "embed [{n}x{hidden}]"
        );
        batch.x.upload_f32_at(&self.cuda, 0, &host)?;
        drop(embed);

        let DeviceModel {
            blas,
            cuda,
            layers,
            scratch,
            output,
            head_input,
            looped,
            sidecar_capture,
            lm_head_multiplier,
            final_logit_softcap,
            attn_logit_softcap,
            pos: model_pos,
            mma_terms,
            ..
        } = self;
        let output_norm = head_input
            .norm()
            .ok_or_else(|| shape("output_norm", "looped model requires a single output norm"))?;

        let looped = looped
            .as_mut()
            .ok_or_else(|| unsupported("missing looped decoder state"))?;
        let gemm = Gemm::new(cuda, blas, *mma_terms);
        let row_stride = batch.cap * hidden;
        let tok_elems = n * hidden;

        if let Some(norm) = &looped.embedding_norm {
            let _n = span!(
                cuda,
                Op::RmsNorm,
                cost::rmsnorm(n, hidden),
                "embedding_norm [{n}x{hidden}]"
            );
            rmsnorm_rows(cuda, &mut batch.h[0], &batch.x, norm, eps, hidden, n)?;
            copy_d2d(cuda, &batch.x, 0, &batch.h[0], 0, tok_elems)?;
        }

        if let Some(dt) = &mut looped.taps {
            dt.rows = 0;
        }
        let mut block_count = 0usize;
        let layer_count = layers.len();
        let loop_start = looped.loop_start.min(layer_count);
        let loop_end = looped.loop_end.min(layer_count);
        let passes = looped.passes;
        let mut exec_visit = 0usize;

        // Pre-loop layers.
        for index in 0..loop_start {
            if !is_decode {
                record_looped_hidden_tap(
                    cuda,
                    &mut looped.taps,
                    sidecar_capture.as_mut().zip(sidecar_slot),
                    exec_visit,
                    &batch.x,
                    n,
                    hidden,
                )?;
            }
            prefill_looped_layer(
                &gemm,
                &mut layers[index],
                &mut looped.visits[index][0],
                &mut looped.scratch,
                scratch,
                batch,
                index,
                0,
                n,
                target.reborrow(),
                eps,
                *attn_logit_softcap,
                mode,
                hidden,
                looped.block_residual_layers,
                looped.d_rel,
                looped.qk_l2_clip_threshold,
                looped.rel_l2_clip_threshold,
                looped.log_scaling_alpha,
                looped.log_scaling_n_floor,
                false,
                record_rollback,
                &mut block_count,
            )?;
            exec_visit += 1;
        }

        if loop_start < loop_end {
            let pre_count = block_count;
            let mut previous_count = 0usize;
            if passes > 1 {
                let mp = batch
                    .multi_pass
                    .as_ref()
                    .ok_or_else(|| unsupported("missing multi-pass scratch"))?;
                copy_d2d(cuda, &mp.pre_hidden, 0, &batch.x, 0, tok_elems)?;
            }

            for index in loop_start..loop_end {
                if !is_decode {
                    record_looped_hidden_tap(
                        cuda,
                        &mut looped.taps,
                        sidecar_capture.as_mut().zip(sidecar_slot),
                        exec_visit,
                        &batch.x,
                        n,
                        hidden,
                    )?;
                }
                prefill_looped_layer(
                    &gemm,
                    &mut layers[index],
                    &mut looped.visits[index][0],
                    &mut looped.scratch,
                    scratch,
                    batch,
                    index,
                    0,
                    n,
                    target.reborrow(),
                    eps,
                    *attn_logit_softcap,
                    mode,
                    hidden,
                    looped.block_residual_layers,
                    looped.d_rel,
                    looped.qk_l2_clip_threshold,
                    looped.rel_l2_clip_threshold,
                    looped.log_scaling_alpha,
                    looped.log_scaling_n_floor,
                    false,
                    record_rollback,
                    &mut block_count,
                )?;
                exec_visit += 1;
            }
            if passes > 1 {
                let _s = span!(
                    cuda,
                    Op::BlockResidual,
                    Cost::traffic(0),
                    "save_previous_rows"
                );
                let mp = batch
                    .multi_pass
                    .as_ref()
                    .ok_or_else(|| unsupported("missing multi-pass scratch"))?;
                save_previous_rows_opt(
                    cuda,
                    mp.previous_rows.as_ref(),
                    &mp.previous_hidden,
                    &batch.block_rows,
                    &batch.x,
                    pre_count,
                    block_count,
                    mp.max_prev_rows,
                    tok_elems,
                    row_stride,
                    &mut previous_count,
                )?;
            }

            for pass in 1..passes {
                {
                    let mp = batch
                        .multi_pass
                        .as_ref()
                        .ok_or_else(|| unsupported("missing multi-pass scratch"))?;
                    copy_d2d(cuda, &batch.x, 0, &mp.pre_hidden, 0, tok_elems)?;
                }
                block_count = pre_count;
                for index in loop_start..loop_end {
                    if !is_decode {
                        record_looped_hidden_tap(
                            cuda,
                            &mut looped.taps,
                            sidecar_capture.as_mut().zip(sidecar_slot),
                            exec_visit,
                            &batch.x,
                            n,
                            hidden,
                        )?;
                    }
                    let loop_idx = index - loop_start;
                    let mq = looped.message_queries.get(loop_idx).ok_or_else(|| {
                        unsupported(format!("loop layer {loop_idx} has no message queries"))
                    })?;
                    let rows = previous_count + 1;
                    {
                        let _mq = span!(
                            cuda,
                            Op::BlockResidual,
                            Cost::traffic(0),
                            "L{index} message_query"
                        );
                        let mp = batch
                            .multi_pass
                            .as_mut()
                            .ok_or_else(|| unsupported("missing multi-pass scratch"))?;
                        block_residual_multi(
                            cuda,
                            if previous_count > 0 {
                                mp.previous_rows.as_ref()
                            } else {
                                None
                            },
                            &mp.previous_hidden,
                            mq,
                            &mut mp.message_out,
                            BLOCK_RESIDUAL_EPS,
                            rows,
                            4,
                            n,
                            hidden,
                            row_stride,
                            row_stride,
                        )?;
                    }
                    prefill_looped_layer(
                        &gemm,
                        &mut layers[index],
                        &mut looped.visits[index][pass],
                        &mut looped.scratch,
                        scratch,
                        batch,
                        index,
                        pass,
                        n,
                        target.reborrow(),
                        eps,
                        *attn_logit_softcap,
                        mode,
                        hidden,
                        looped.block_residual_layers,
                        looped.d_rel,
                        looped.qk_l2_clip_threshold,
                        looped.rel_l2_clip_threshold,
                        looped.log_scaling_alpha,
                        looped.log_scaling_n_floor,
                        true,
                        record_rollback,
                        &mut block_count,
                    )?;
                    exec_visit += 1;
                }
                if pass + 1 < passes {
                    let _s = span!(
                        cuda,
                        Op::BlockResidual,
                        Cost::traffic(0),
                        "save_previous_rows"
                    );
                    let mp = batch
                        .multi_pass
                        .as_ref()
                        .ok_or_else(|| unsupported("missing multi-pass scratch"))?;
                    save_previous_rows_opt(
                        cuda,
                        mp.previous_rows.as_ref(),
                        &mp.previous_hidden,
                        &batch.block_rows,
                        &batch.x,
                        pre_count,
                        block_count,
                        mp.max_prev_rows,
                        tok_elems,
                        row_stride,
                        &mut previous_count,
                    )?;
                }
            }
        }

        // Post-loop layers.
        for index in loop_end..layer_count {
            if !is_decode {
                record_looped_hidden_tap(
                    cuda,
                    &mut looped.taps,
                    sidecar_capture.as_mut().zip(sidecar_slot),
                    exec_visit,
                    &batch.x,
                    n,
                    hidden,
                )?;
            }
            prefill_looped_layer(
                &gemm,
                &mut layers[index],
                &mut looped.visits[index][0],
                &mut looped.scratch,
                scratch,
                batch,
                index,
                0,
                n,
                target.reborrow(),
                eps,
                *attn_logit_softcap,
                mode,
                hidden,
                looped.block_residual_layers,
                looped.d_rel,
                looped.qk_l2_clip_threshold,
                looped.rel_l2_clip_threshold,
                looped.log_scaling_alpha,
                looped.log_scaling_n_floor,
                false,
                record_rollback,
                &mut block_count,
            )?;
            exec_visit += 1;
        }

        if !is_decode {
            *model_pos += n;
        }
        let sidecar_wants_final = !is_decode
            && sidecar_slot.is_some()
            && sidecar_capture.as_ref().is_some_and(|c| {
                c.tap_spec.needs_final_hidden || c.tap_spec.hidden_layers.contains(&exec_visit)
            });
        let want_final_tap = !is_decode
            && (looped.taps.as_ref().is_some_and(|dt| dt.wants(exec_visit)) || sidecar_wants_final);
        let compute_logits = logits_mode != LoopedLogitsMode::None;
        let all_logits = matches!(
            logits_mode,
            LoopedLogitsMode::AllRows | LoopedLogitsMode::AllRowsArgmax
        );
        if !compute_logits && !want_final_tap {
            return Ok((Vec::new(), Vec::new()));
        }

        let final_rows = block_count + 1;
        let lm_scale = branch_scale(*lm_head_multiplier);

        if all_logits || want_final_tap {
            let [block_outs, final_normed, ..] = &mut batch.h;
            // Compute final block residual + output norm for ALL `n` rows in parallel.
            let section = span!(
                cuda,
                Op::BlockResidual,
                Cost::traffic(0),
                "output_block_residual [{n}x{hidden}]"
            );
            block_residual_multi(
                cuda,
                if block_count > 0 {
                    Some(&batch.block_rows)
                } else {
                    None
                },
                &batch.x,
                &looped.output_residual_query,
                block_outs,
                BLOCK_RESIDUAL_EPS,
                final_rows,
                1,
                n,
                hidden,
                row_stride,
                row_stride,
            )?;
            rmsnorm_rows(cuda, final_normed, block_outs, output_norm, eps, hidden, n)?;
            drop(section);
            if !is_decode {
                record_looped_hidden_tap(
                    cuda,
                    &mut looped.taps,
                    sidecar_capture.as_mut().zip(sidecar_slot),
                    exec_visit,
                    final_normed,
                    n,
                    hidden,
                )?;
                if let (Some(slot), Some(cap)) = (sidecar_slot, sidecar_capture.as_mut())
                    && let Some(bufs) = cap.slot_buffers_mut(slot)
                {
                    bufs.record_final_hidden(cuda, final_normed, n, hidden)?;
                }
            }
            if !compute_logits {
                return Ok((Vec::new(), Vec::new()));
            }
            if all_logits {
                let verify_logits = match ext_logits {
                    Some(buf) => buf,
                    None => looped
                        .verify_logits
                        .as_mut()
                        .ok_or_else(|| unsupported("missing verify_logits buffer"))?,
                };
                let section = span!(
                    cuda,
                    Op::LmHead,
                    cost::matvec(output),
                    "lm_head [{n}x{hidden}]"
                );
                gemm.project(
                    Op::LmHead,
                    &mut batch.gemm,
                    output,
                    final_normed,
                    verify_logits,
                    n,
                )?;
                let total_elems = n * vocab;
                if logits_mode == LoopedLogitsMode::AllRowsArgmax {
                    if lm_scale < 0.0 {
                        scale_f32_in_place_n(cuda, verify_logits, lm_scale, total_elems)?;
                    }
                    let verify_argmax = looped
                        .verify_argmax
                        .as_mut()
                        .ok_or_else(|| unsupported("missing verify_argmax buffer"))?;
                    argmax_rows_into(cuda, verify_logits, n, keep_vocab, vocab, verify_argmax)?;
                    drop(section);
                    let mut ids = vec![0i32; n];
                    verify_argmax.download_i32_prefix(cuda, &mut ids)?;
                    return Ok((Vec::new(), ids));
                }
                if lm_scale != 1.0 {
                    scale_f32_in_place_n(cuda, verify_logits, lm_scale, total_elems)?;
                }
                if *final_logit_softcap > 0.0 {
                    logit_softcap_n(cuda, verify_logits, *final_logit_softcap, total_elems)?;
                }
                drop(section);
                // A single contiguous download can skip only the final row's padding.
                let mut flat = vec![0.0f32; (n - 1) * vocab + keep_vocab];
                verify_logits.download_f32_prefix(cuda, &mut flat)?;
                let mut rows = Vec::with_capacity(n);
                for r in 0..n {
                    let base = r * vocab;
                    rows.push(flat[base..base + keep_vocab].to_vec());
                }
                return Ok((rows, Vec::new()));
            }
            // Prompt prefill last chunk with taps enabled: reuse row `n - 1` of final_normed.
            copy_d2d(
                cuda,
                &scratch.norm,
                0,
                final_normed,
                (n - 1) * hidden,
                hidden,
            )?;
        } else {
            // Output head for the last position (n - 1) only.
            let last_off = (n - 1) * hidden;
            for row in 0..block_count {
                copy_d2d(
                    cuda,
                    &looped.scratch.block_rows,
                    row * hidden,
                    &batch.block_rows,
                    row * row_stride + last_off,
                    hidden,
                )?;
            }
            copy_d2d(cuda, &scratch.x, 0, &batch.x, last_off, hidden)?;

            let section = span!(
                cuda,
                Op::BlockResidual,
                Cost::traffic(0),
                "output_block_residual [1x{hidden}]"
            );
            block_residual_multi_into(
                cuda,
                if block_count > 0 {
                    Some(&looped.scratch.block_rows)
                } else {
                    None
                },
                &scratch.x,
                &looped.output_residual_query,
                &mut [&mut looped.scratch.mlp_input],
                BLOCK_RESIDUAL_EPS,
                final_rows,
                1,
                1,
                hidden,
                hidden,
            )?;
            rmsnorm(
                cuda,
                &mut scratch.norm,
                &looped.scratch.mlp_input,
                output_norm,
                eps,
            )?;
            drop(section);
        }

        let section = span!(
            cuda,
            Op::LmHead,
            cost::matvec(output),
            "lm_head [1x{hidden}]"
        );
        matvec_selected(
            cuda,
            blas,
            mode,
            output,
            &mut scratch.logits,
            &scratch.norm,
            &mut scratch.bf16_act,
            &mut scratch.x_quant,
            &mut scratch.x_scale,
        )?;
        if lm_scale != 1.0 {
            scale_f32_in_place(cuda, &mut scratch.logits, lm_scale)?;
        }
        if *final_logit_softcap > 0.0 {
            logit_softcap(cuda, &mut scratch.logits, *final_logit_softcap)?;
        }
        drop(section);
        let mut row = vec![0.0f32; keep_vocab];
        scratch.logits.download_f32_prefix(cuda, &mut row)?;
        Ok((vec![row], Vec::new()))
    }
}

#[allow(clippy::too_many_arguments)]
fn run_depthwise_conv_batch_in_place(
    gemm: &Gemm<'_>,
    gemm_scratch: &mut GemmScratch,
    conv: &DeviceDepthwiseConv,
    dynamic_input: Option<&DeviceBuffer>,
    data: &mut DeviceBuffer,
    state: &mut Option<DeviceBuffer>,
    rollback: Option<&DeviceBuffer>,
    dynamic_rows: Option<&mut DeviceBuffer>,
    n: usize,
) -> Result<(), DeviceError> {
    if let (Some(rb), Some(st)) = (rollback, state.as_ref()) {
        let ch = match conv {
            DeviceDepthwiseConv::Static { channels, .. } => *channels,
            DeviceDepthwiseConv::Dynamic {
                heads, head_dim, ..
            } => heads * head_dim,
        };
        copy_d2d(gemm.cuda, rb, 0, st, 0, st.len())?;
        copy_d2d(gemm.cuda, rb, st.len(), data, 0, n * ch)?;
    }
    match conv {
        DeviceDepthwiseConv::Static {
            weight,
            channels,
            kernel,
        } => {
            if *kernel > 1 {
                let st = state
                    .as_mut()
                    .ok_or_else(|| unsupported("missing static short-conv state"))?;
                causal_short_conv_static_in_place(
                    gemm.cuda, data, weight, st, n, *channels, *kernel,
                )?;
            } else {
                return Err(unsupported("causal short-conv kernel == 1 not supported"));
            }
        }
        DeviceDepthwiseConv::Dynamic {
            static_w,
            weight_proj,
            heads,
            head_dim,
            kernel,
        } => {
            let dynamic_rows =
                dynamic_rows.ok_or_else(|| unsupported("missing dynamic short-conv scratch"))?;
            let dyn_in = dynamic_input.unwrap_or(data);
            gemm.project(
                Op::QkNormRope,
                gemm_scratch,
                weight_proj,
                dyn_in,
                dynamic_rows,
                n,
            )?;
            let st = state
                .as_mut()
                .ok_or_else(|| unsupported("missing dynamic short-conv state"))?;
            causal_short_conv_dynamic_in_place(
                gemm.cuda,
                data,
                static_w,
                dynamic_rows,
                st,
                n,
                *heads,
                *head_dim,
                *kernel,
            )?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_message_gate_batch(
    gemm: &Gemm<'_>,
    gemm_scratch: &mut GemmScratch,
    gate: &DeviceMessageGate,
    input: &mut DeviceBuffer,
    message_all: &DeviceBuffer,
    message_slot: usize,
    row_stride: usize,
    hidden: usize,
    n: usize,
    eps: f32,
    gate_concat: &mut DeviceBuffer,
    gate_rank: &mut DeviceBuffer,
    gate_forget: &mut DeviceBuffer,
    gate_gain: &mut DeviceBuffer,
) -> Result<(), DeviceError> {
    let msg_offset = message_slot * row_stride;
    rms0_concat_pair(
        gemm.cuda,
        gate_concat,
        input,
        message_all,
        msg_offset,
        eps,
        hidden,
        n,
    )?;
    gemm.project(
        Op::BlockResidual,
        gemm_scratch,
        &gate.down,
        gate_concat,
        gate_rank,
        n,
    )?;
    project_group_batch(
        Op::BlockResidual,
        gemm,
        gemm_scratch,
        gate_rank,
        &mut [(&gate.forget, gate_forget), (&gate.gain, gate_gain)],
        n,
    )?;
    tanh_gated_blend_in_place(
        gemm.cuda,
        input,
        message_all,
        msg_offset,
        gate_forget,
        gate_gain,
        n * hidden,
    )?;
    Ok(())
}

enum LoopedBatchTarget<'a, 'b> {
    Prefill {
        start_pos: usize,
    },
    Decode {
        seqs: &'a mut [&'b mut DeviceSequenceState],
    },
}

impl<'b> LoopedBatchTarget<'_, 'b> {
    fn reborrow(&mut self) -> LoopedBatchTarget<'_, 'b> {
        match self {
            Self::Prefill { start_pos } => LoopedBatchTarget::Prefill {
                start_pos: *start_pos,
            },
            Self::Decode { seqs } => LoopedBatchTarget::Decode { seqs },
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_depthwise_conv_target_in_place(
    gemm: &Gemm<'_>,
    gemm_scratch: &mut GemmScratch,
    conv: &DeviceDepthwiseConv,
    dynamic_input: Option<&DeviceBuffer>,
    data: &mut DeviceBuffer,
    visit: &mut DeviceVisitState,
    index: usize,
    pass: usize,
    conv_slot: usize,
    target: &mut LoopedBatchTarget<'_, '_>,
    record_rollback: bool,
    dynamic_rows: Option<&mut DeviceBuffer>,
    n: usize,
) -> Result<(), DeviceError> {
    match target {
        LoopedBatchTarget::Prefill { .. } => run_depthwise_conv_batch_in_place(
            gemm,
            gemm_scratch,
            conv,
            dynamic_input,
            data,
            &mut visit.conv[conv_slot],
            record_rollback
                .then(|| visit.conv_rollback[conv_slot].as_ref())
                .flatten(),
            dynamic_rows,
            n,
        ),
        LoopedBatchTarget::Decode { seqs } => match conv {
            DeviceDepthwiseConv::Static {
                weight,
                channels,
                kernel,
            } => {
                if *kernel <= 1 {
                    return Err(unsupported("causal short-conv kernel == 1 not supported"));
                }
                for (row, seq) in seqs.iter_mut().enumerate() {
                    let seq_looped = seq
                        .looped
                        .as_mut()
                        .ok_or_else(|| shape("step_batch", "missing looped sequence state"))?;
                    let st = seq_looped.visits[index][pass].conv[conv_slot]
                        .as_mut()
                        .ok_or_else(|| unsupported("missing static short-conv state"))?;
                    let mut row_view = data.view(row * *channels, *channels)?;
                    causal_short_conv_static_in_place(
                        gemm.cuda,
                        &mut row_view,
                        weight,
                        st,
                        1,
                        *channels,
                        *kernel,
                    )?;
                }
                Ok(())
            }
            DeviceDepthwiseConv::Dynamic {
                static_w,
                weight_proj,
                heads,
                head_dim,
                kernel,
            } => {
                let dynamic_rows = dynamic_rows
                    .ok_or_else(|| unsupported("missing dynamic short-conv scratch"))?;
                let dyn_in = dynamic_input.unwrap_or(data);
                gemm.project(
                    Op::QkNormRope,
                    gemm_scratch,
                    weight_proj,
                    dyn_in,
                    dynamic_rows,
                    n,
                )?;
                let channels = heads * head_dim;
                let dyn_stride = heads * kernel;
                for (row, seq) in seqs.iter_mut().enumerate() {
                    let seq_looped = seq
                        .looped
                        .as_mut()
                        .ok_or_else(|| shape("step_batch", "missing looped sequence state"))?;
                    let st = seq_looped.visits[index][pass].conv[conv_slot]
                        .as_mut()
                        .ok_or_else(|| unsupported("missing dynamic short-conv state"))?;
                    let mut row_view = data.view(row * channels, channels)?;
                    let dyn_row = dynamic_rows.view(row * dyn_stride, dyn_stride)?;
                    causal_short_conv_dynamic_in_place(
                        gemm.cuda,
                        &mut row_view,
                        static_w,
                        &dyn_row,
                        st,
                        1,
                        *heads,
                        *head_dim,
                        *kernel,
                    )?;
                }
                Ok(())
            }
        },
    }
}

#[allow(clippy::too_many_arguments)]
fn prefill_looped_layer(
    gemm: &Gemm<'_>,
    layer: &mut DeviceLayer,
    visit: &mut DeviceVisitState,
    ls: &mut LoopedScratch,
    scratch: &mut Scratch,
    batch: &mut LoopedBatch,
    index: usize,
    pass: usize,
    n: usize,
    mut target: LoopedBatchTarget<'_, '_>,
    eps: f32,
    attn_logit_softcap: f32,
    mode: Int8Decode,
    hidden: usize,
    block_residual_layers: usize,
    d_rel: usize,
    qk_l2_clip_threshold: f32,
    rel_l2_clip_threshold: f32,
    log_scaling_alpha: f32,
    log_scaling_n_floor: usize,
    has_messages: bool,
    record_rollback: bool,
    block_count: &mut usize,
) -> Result<(), DeviceError> {
    let cuda = gemm.cuda;
    let blas = gemm.blas;
    let blk = layer
        .block
        .as_ref()
        .ok_or_else(|| unsupported(format!("layer {index}: missing block-residual state")))?;
    let attn: &DeviceAttention = layer
        .attention
        .as_ref()
        .ok_or_else(|| unsupported(format!("layer {index}: missing attention block")))?;
    let heads = attn.head_count;
    let kv_heads = attn.kv_heads;
    let head_dim = attn.head_dim;
    let q_dim = attn.q_dim;
    let kv_dim = attn.kv_stride;
    let tok_elems = n * hidden;
    let row_stride = batch.cap * hidden;
    let shared_qkv_input = !blk.full && !has_messages;

    let section = span!(
        cuda,
        Op::BlockResidual,
        Cost::traffic(0),
        "L{index} block_residual_in"
    );
    // 1. Attention input block residual (`h[0..3]` hold `q_input`, `k_input`, `v_input`).
    // `batch.x` stays unmodified until step 10 so no separate `layer_input` copy is needed.
    let queries = blk
        .block_residual
        .as_ref()
        .ok_or_else(|| unsupported(format!("layer {index}: missing block residual queries")))?;
    {
        let [q_in, k_in, v_in, ..] = &mut batch.h;
        match &queries.attn {
            None => {
                copy_d2d(cuda, q_in, 0, &batch.x, 0, tok_elems)?;
                if !shared_qkv_input {
                    copy_d2d(cuda, k_in, 0, &batch.x, 0, tok_elems)?;
                    copy_d2d(cuda, v_in, 0, &batch.x, 0, tok_elems)?;
                }
            }
            Some(attn_q) => {
                let rows = *block_count + 1;
                if shared_qkv_input && queries.attn_rows == 1 {
                    block_residual_multi_into(
                        cuda,
                        if *block_count > 0 {
                            Some(&batch.block_rows)
                        } else {
                            None
                        },
                        &batch.x,
                        attn_q,
                        &mut [q_in],
                        BLOCK_RESIDUAL_EPS,
                        rows,
                        1,
                        n,
                        hidden,
                        row_stride,
                    )?;
                } else {
                    // One query feeds Q, K and V alike; three feed one each.
                    block_residual_multi_into(
                        cuda,
                        if *block_count > 0 {
                            Some(&batch.block_rows)
                        } else {
                            None
                        },
                        &batch.x,
                        attn_q,
                        &mut [q_in, k_in, v_in],
                        BLOCK_RESIDUAL_EPS,
                        rows,
                        queries.attn_rows,
                        n,
                        hidden,
                        row_stride,
                    )?;
                }
            }
        }
    }

    // 1b. Cross-pass message gates on Q, K, V inputs.
    // `h[3]`/`h[4]` serve as `gate_forget`/`gate_gain`, and `attn_out` serves as `gate_concat`.
    if has_messages {
        let ctrl = blk
            .controllers
            .as_ref()
            .ok_or_else(|| unsupported(format!("layer {index}: missing message controllers")))?;
        let mp = batch
            .multi_pass
            .as_mut()
            .ok_or_else(|| unsupported(format!("layer {index}: missing multi-pass scratch")))?;
        let [q_in, k_in, v_in, gate_forget, gate_gain] = &mut batch.h;
        for (slot, gate, target) in [
            (0usize, &ctrl.attn, q_in),
            (1, &ctrl.key, k_in),
            (2, &ctrl.value, v_in),
        ] {
            run_message_gate_batch(
                gemm,
                &mut batch.gemm,
                gate,
                target,
                &mp.message_out,
                slot,
                row_stride,
                hidden,
                n,
                eps,
                &mut batch.attn_out,
                &mut mp.gate_rank,
                gate_forget,
                gate_gain,
            )?;
        }
    }

    drop(section);
    let section = span!(
        cuda,
        Op::RmsNorm,
        cost::rmsnorm(n, hidden),
        "L{index} input_norms [{n}x{hidden}]"
    );
    // 2. Input norms: `q_normed -> h[3]`, `k_normed -> h[4]`, `v_normed -> h[0]`
    // (reusing `h[0]` once `q_input` has been consumed).
    let (attn_norm, _) = layer.single_norms()?;
    {
        let [h0, h1, h2, h3, h4] = &mut batch.h;
        rmsnorm_rows(cuda, h3, h0, attn_norm, eps, hidden, n)?;
        if !shared_qkv_input {
            let (k_norm_w, v_norm_w) = if blk.full {
                (
                    blk.key_input_norm.as_ref().ok_or_else(|| {
                        unsupported(format!("layer {index}: missing key input norm"))
                    })?,
                    blk.value_input_norm.as_ref().ok_or_else(|| {
                        unsupported(format!("layer {index}: missing value input norm"))
                    })?,
                )
            } else {
                (attn_norm, attn_norm)
            };
            rmsnorm_rows(cuda, h4, h1, k_norm_w, eps, hidden, n)?;
            rmsnorm_rows(cuda, h0, h2, v_norm_w, eps, hidden, n)?;
        }
    }

    drop(section);
    // 3. Projections from q_normed (`h[3]`, grouped so BF16 conversion runs once),
    // plus separate K (`h[4]`) and V (`h[0]`) projections when K/V have distinct inputs.
    let wk = attn
        .wk
        .as_ref()
        .ok_or_else(|| unsupported(format!("layer {index}: missing wk")))?;
    let wv = attn
        .wv
        .as_ref()
        .ok_or_else(|| unsupported(format!("layer {index}: missing wv")))?;
    {
        let mut q_targets: Vec<(&Resident, &mut DeviceBuffer)> = Vec::with_capacity(6);
        q_targets.push((&attn.wq, &mut batch.q));
        if shared_qkv_input {
            q_targets.push((wk, &mut batch.k));
            q_targets.push((wv, &mut batch.v));
        }
        if let Some(rb) = &blk.relative_bias {
            let rel = batch.rel.as_mut().ok_or_else(|| {
                unsupported(format!("layer {index}: missing relative bias scratch"))
            })?;
            q_targets.push((&rb.w, rel));
        }
        if let Some(sink_w) = &blk.attn_sink {
            let sinks = batch
                .sinks
                .as_mut()
                .ok_or_else(|| unsupported(format!("layer {index}: missing attn sink scratch")))?;
            q_targets.push((sink_w, sinks));
        }
        if let Some(gate_w) = &attn.gate {
            let gate = batch
                .gate
                .as_mut()
                .ok_or_else(|| unsupported(format!("layer {index}: missing attn gate scratch")))?;
            q_targets.push((gate_w, gate));
        }
        project_group_batch(
            Op::QkvProj,
            gemm,
            &mut batch.gemm,
            &batch.h[3],
            &mut q_targets,
            n,
        )?;
    }
    if !shared_qkv_input {
        gemm.project(
            Op::QkvProj,
            &mut batch.gemm,
            wk,
            &batch.h[4],
            &mut batch.k,
            n,
        )?;
        gemm.project(
            Op::QkvProj,
            &mut batch.gemm,
            wv,
            &batch.h[0],
            &mut batch.v,
            n,
        )?;
    }

    let section = span!(
        cuda,
        Op::QkNormRope,
        Cost::traffic(0),
        "L{index} kv_conv_clip"
    );
    // 4. Key & value causal depthwise convs, K L2 clip, V unweighted RMSNorm.
    let k_norm_ref = if shared_qkv_input {
        &batch.h[3]
    } else {
        &batch.h[4]
    };
    let v_norm_ref = if shared_qkv_input {
        &batch.h[3]
    } else {
        &batch.h[0]
    };
    if let Some(conv) = &blk.key_conv {
        run_depthwise_conv_target_in_place(
            gemm,
            &mut batch.gemm,
            conv,
            Some(k_norm_ref),
            &mut batch.k,
            visit,
            index,
            pass,
            0,
            &mut target,
            record_rollback,
            batch.dynamic_rows.as_mut(),
            n,
        )?;
    }
    if qk_l2_clip_threshold > 0.0 {
        l2_clip_headwise_in_place(
            cuda,
            &mut batch.k,
            None,
            head_dim,
            kv_heads,
            n * kv_heads,
            qk_l2_clip_threshold,
        )?;
    }
    if let Some(conv) = &blk.value_conv {
        run_depthwise_conv_target_in_place(
            gemm,
            &mut batch.gemm,
            conv,
            Some(v_norm_ref),
            &mut batch.v,
            visit,
            index,
            pass,
            1,
            &mut target,
            record_rollback,
            batch.dynamic_rows.as_mut(),
            n,
        )?;
    }
    rms0_headwise_in_place(cuda, &mut batch.v, eps, head_dim, n * kv_heads)?;

    // 5. Query scaled L2 clip and full-layer position log scale.
    if let Some(q_clip) = &blk.q_l2_clip
        && qk_l2_clip_threshold > 0.0
    {
        l2_clip_headwise_in_place(
            cuda,
            &mut batch.q,
            Some(q_clip),
            head_dim,
            heads,
            n * heads,
            qk_l2_clip_threshold,
        )?;
        if blk.full && log_scaling_alpha != 0.0 && log_scaling_n_floor > 0 {
            match &target {
                LoopedBatchTarget::Prefill { start_pos } => {
                    log_scale_positions_in_place(
                        cuda,
                        &mut batch.q,
                        q_dim,
                        n,
                        *start_pos,
                        log_scaling_alpha,
                        log_scaling_n_floor,
                    )?;
                }
                LoopedBatchTarget::Decode { seqs } => {
                    for (row, seq) in seqs.iter().enumerate() {
                        let mut q_row = batch.q.view(row * q_dim, q_dim)?;
                        log_scale_positions_in_place(
                            cuda,
                            &mut q_row,
                            q_dim,
                            1,
                            seq.pos,
                            log_scaling_alpha,
                            log_scaling_n_floor,
                        )?;
                    }
                }
            }
        }
    }

    // 6. Relative-position bias clip and full-layer position log scale.
    let rel_width = heads * d_rel;
    if let Some(rb) = &blk.relative_bias {
        let rel = batch
            .rel
            .as_mut()
            .ok_or_else(|| unsupported(format!("layer {index}: missing relative bias scratch")))?;
        l2_clip_headwise_in_place(
            cuda,
            rel,
            Some(&rb.clip_scale),
            d_rel,
            heads,
            n * heads,
            rel_l2_clip_threshold,
        )?;
        if blk.full && log_scaling_alpha != 0.0 && log_scaling_n_floor > 0 {
            match &target {
                LoopedBatchTarget::Prefill { start_pos } => {
                    log_scale_positions_in_place(
                        cuda,
                        rel,
                        rel_width,
                        n,
                        *start_pos,
                        log_scaling_alpha,
                        log_scaling_n_floor,
                    )?;
                }
                LoopedBatchTarget::Decode { seqs } => {
                    for (row, seq) in seqs.iter().enumerate() {
                        let mut rel_row = rel.view(row * rel_width, rel_width)?;
                        log_scale_positions_in_place(
                            cuda,
                            &mut rel_row,
                            rel_width,
                            1,
                            seq.pos,
                            log_scaling_alpha,
                            log_scaling_n_floor,
                        )?;
                    }
                }
            }
        }
    }

    drop(section);
    let section = span!(cuda, Op::Attention, Cost::traffic(0), "L{index} attn");
    // 7. KV store and biased cached attention.
    if let LoopedBatchTarget::Decode { seqs } = &mut target {
        let extras = AttentionBiasInputs {
            sinks: blk.attn_sink.as_ref().map(|_| &ls.sinks),
            rel_bias: blk
                .relative_bias
                .as_ref()
                .map(|rb| (&ls.rel, &rb.proj, d_rel, rb.extent)),
        };
        for (row, seq) in seqs.iter_mut().enumerate() {
            let pos = seq.pos;
            let start = if attn.window > 0 {
                pos.saturating_sub(attn.window - 1)
            } else {
                0
            };
            let seq_looped = seq
                .looped
                .as_mut()
                .ok_or_else(|| shape("step_batch", "missing looped sequence state"))?;
            let seq_cache = &mut seq_looped.visits[index][pass].kv;
            copy_d2d(cuda, &scratch.q, 0, &batch.q, row * q_dim, q_dim)?;
            copy_d2d(cuda, &scratch.k, 0, &batch.k, row * kv_dim, kv_dim)?;
            copy_d2d(cuda, &scratch.v, 0, &batch.v, row * kv_dim, kv_dim)?;
            if blk.attn_sink.is_some() {
                let sinks = batch.sinks.as_ref().ok_or_else(|| {
                    unsupported(format!("layer {index}: missing attn sink scratch"))
                })?;
                copy_d2d(cuda, &ls.sinks, 0, sinks, row * heads, heads)?;
            }
            if blk.relative_bias.is_some() {
                let rel = batch.rel.as_ref().ok_or_else(|| {
                    unsupported(format!("layer {index}: missing relative bias scratch"))
                })?;
                copy_d2d(cuda, &ls.rel, 0, rel, row * rel_width, rel_width)?;
            }
            store_and_attend_row(
                cuda,
                seq_cache,
                &mut scratch.q,
                &scratch.k,
                &scratch.v,
                &mut scratch.attn_out,
                &mut scratch.attn_splits,
                pos,
                start,
                None,
                kv_dim,
                head_dim,
                heads,
                kv_heads,
                attn.scale,
                attn_logit_softcap,
                extras,
            )?;
            copy_d2d(
                cuda,
                &batch.attn_out,
                row * q_dim,
                &scratch.attn_out,
                0,
                q_dim,
            )?;
        }
    } else {
        let LoopedBatchTarget::Prefill { start_pos } = target else {
            unreachable!();
        };
        let cache = &mut visit.kv;
        let window_start = if attn.window > 0 {
            start_pos.saturating_sub(attn.window - 1)
        } else {
            0
        };
        let last_pos = start_pos + n - 1;
        let fits_batch = !cache.ring || (last_pos - window_start < cache.cache_len);
        // The tiled kernels attend the chunk from its own rows and store it after,
        // so a chunk may wrap a sliding-window ring as long as the window fits.
        let no_wrap = start_pos + n <= cache.cache_len;
        let window_ring = attn.window > 0 && attn.window <= cache.cache_len;
        let tiled = batch.tiled
            && (no_wrap || window_ring)
            && attention_prefill_f16_supported(cuda, head_dim, heads, kv_heads)?;
        let rotate_fp4_batch =
            matches!(cache.storage, DeviceKvStorage::Fp4 { .. }) && (tiled || fits_batch);
        if rotate_fp4_batch {
            hadamard_heads(cuda, &mut batch.q, n * heads, head_dim, true)?;
        }

        if tiled {
            let tile_step = batch.attn_tile_cap.max(1);
            for off in (0..n).step_by(tile_step) {
                let sub = (n - off).min(tile_step);
                let sub_start = start_pos + off;
                let sub_no_wrap = sub_start + sub <= cache.cache_len;
                let q_sub = batch.q.view(off * q_dim, sub * q_dim)?;
                let k_sub = batch.k.view(off * kv_dim, sub * kv_dim)?;
                let v_sub = batch.v.view(off * kv_dim, sub * kv_dim)?;
                let mut out_sub = batch.attn_out.view(off * q_dim, sub * q_dim)?;
                let rel = match (
                    &blk.relative_bias,
                    batch.rel.as_ref(),
                    batch.rel_table.as_mut(),
                ) {
                    (Some(rb), Some(rel_buf), Some(table)) => {
                        let rel_sub = rel_buf.view(off * rel_width, sub * rel_width)?;
                        let active_extent =
                            PrefillBias::active_rel_extent(rb.extent, sub_start, sub, attn.window);
                        rel_bias_table(
                            cuda,
                            &rel_sub,
                            &rb.proj,
                            table,
                            sub,
                            heads,
                            d_rel,
                            active_extent,
                        )?;
                        Some((&*table, active_extent))
                    }
                    (Some(_), _, _) => {
                        return Err(unsupported(format!(
                            "layer {index}: relative bias without scratch or bias table"
                        )));
                    }
                    (None, _, _) => None,
                };
                let sinks_sub = match &blk.attn_sink {
                    Some(_) => {
                        let s = batch.sinks.as_ref().ok_or_else(|| {
                            unsupported(format!("layer {index}: missing attn sink scratch"))
                        })?;
                        Some(s.view(off * heads, sub * heads)?)
                    }
                    None => None,
                };
                let bias = PrefillBias {
                    sinks: sinks_sub.as_deref(),
                    rel,
                };
                match &mut cache.storage {
                    DeviceKvStorage::F16 { k, v } => {
                        attention_prefill_f16(
                            cuda,
                            &q_sub,
                            Some(&k_sub),
                            Some(&v_sub),
                            k,
                            v,
                            &mut out_sub,
                            sub,
                            sub_start,
                            kv_dim,
                            head_dim,
                            heads,
                            kv_heads,
                            cache.cache_len,
                            attn.scale,
                            attn_logit_softcap,
                            attn.window,
                            bias,
                        )?;
                        // After the launch: it reads the sub-chunk from `k_sub`/`v_sub`
                        // and only older positions from the ring, which this store
                        // populates before the next sub-chunk runs.
                        store_kv_f16_rows(
                            cuda,
                            k,
                            v,
                            &k_sub,
                            &v_sub,
                            sub_start,
                            sub.saturating_sub(cache.cache_len),
                            sub,
                            kv_dim,
                            cache.cache_len,
                        )?;
                    }
                    DeviceKvStorage::Q8 {
                        k,
                        k_scales,
                        v,
                        v_scales,
                        blocks_per_row,
                    } if !sub_no_wrap => {
                        let staging = batch.q8_ring.as_mut().ok_or_else(|| {
                            unsupported(format!("layer {index}: missing q8 ring staging"))
                        })?;
                        attention_prefill_q8_ring(
                            cuda,
                            &q_sub,
                            &k_sub,
                            &v_sub,
                            k,
                            v,
                            k_scales,
                            v_scales,
                            staging,
                            &mut out_sub,
                            sub,
                            sub_start,
                            kv_dim,
                            head_dim,
                            heads,
                            kv_heads,
                            cache.cache_len,
                            *blocks_per_row,
                            attn.scale,
                            attn_logit_softcap,
                            attn.window,
                            bias,
                        )?;
                    }
                    DeviceKvStorage::Q8 {
                        k,
                        k_scales,
                        v,
                        v_scales,
                        blocks_per_row,
                    } => {
                        // The store comes first: the launch reads the sub-chunk back
                        // from the quantised cache, as decode will.
                        store_kv_q8_rows(
                            cuda,
                            k,
                            k_scales,
                            v,
                            v_scales,
                            &k_sub,
                            &v_sub,
                            sub_start,
                            0,
                            sub,
                            kv_dim,
                            *blocks_per_row,
                            cache.cache_len,
                        )?;
                        attention_prefill_q8(
                            cuda,
                            &q_sub,
                            k,
                            v,
                            k_scales,
                            v_scales,
                            &mut out_sub,
                            sub,
                            sub_start,
                            kv_dim,
                            head_dim,
                            heads,
                            kv_heads,
                            cache.cache_len,
                            *blocks_per_row,
                            attn.scale,
                            attn_logit_softcap,
                            attn.window,
                            bias,
                        )?;
                    }
                    DeviceKvStorage::Fp4 {
                        k,
                        k_scales,
                        v,
                        v_scales,
                        ..
                    } if !sub_no_wrap => {
                        let staging = batch.fp4_ring.as_mut().ok_or_else(|| {
                            unsupported(format!("layer {index}: missing fp4 ring staging"))
                        })?;
                        attention_prefill_fp4_ring(
                            cuda,
                            &q_sub,
                            &k_sub,
                            &v_sub,
                            k,
                            v,
                            k_scales,
                            v_scales,
                            staging,
                            &mut out_sub,
                            sub,
                            sub_start,
                            kv_dim,
                            head_dim,
                            heads,
                            kv_heads,
                            cache.cache_len,
                            attn.scale,
                            attn_logit_softcap,
                            attn.window,
                            bias,
                        )?;
                    }
                    DeviceKvStorage::Fp4 {
                        k,
                        k_scales,
                        v,
                        v_scales,
                        ..
                    } => {
                        store_kv_fp4_rows(
                            cuda,
                            k,
                            k_scales,
                            v,
                            v_scales,
                            &k_sub,
                            &v_sub,
                            sub_start,
                            0,
                            sub,
                            kv_heads,
                            head_dim,
                            kv_dim,
                            cache.cache_len,
                        )?;
                        attention_prefill_fp4(
                            cuda,
                            &q_sub,
                            k,
                            v,
                            k_scales,
                            v_scales,
                            &mut out_sub,
                            sub,
                            sub_start,
                            kv_dim,
                            head_dim,
                            heads,
                            kv_heads,
                            cache.cache_len,
                            attn.scale,
                            attn_logit_softcap,
                            attn.window,
                            bias,
                        )?;
                    }
                    DeviceKvStorage::Specache(_) => {
                        return Err(unsupported("looped decoder does not support SpeCache"));
                    }
                }
            }
        } else if fits_batch {
            let sinks = match &blk.attn_sink {
                Some(_) => Some(batch.sinks.as_ref().ok_or_else(|| {
                    unsupported(format!("layer {index}: missing attn sink scratch"))
                })?),
                None => None,
            };
            let rel_bias = match &blk.relative_bias {
                Some(rb) => {
                    let rel = batch.rel.as_ref().ok_or_else(|| {
                        unsupported(format!("layer {index}: missing relative bias scratch"))
                    })?;
                    Some((rel, &rb.proj, d_rel, rb.extent))
                }
                None => None,
            };
            let extras = AttentionBiasInputs { sinks, rel_bias };
            match &mut cache.storage {
                DeviceKvStorage::F16 { k, v } => {
                    store_kv_f16_rows(
                        cuda,
                        k,
                        v,
                        &batch.k,
                        &batch.v,
                        start_pos,
                        0,
                        n,
                        kv_dim,
                        cache.cache_len,
                    )?;
                    attention_batch_mixed_biased(
                        cuda,
                        &batch.q,
                        &mut batch.attn_out,
                        Some(k),
                        Some(v),
                        None,
                        None,
                        None,
                        None,
                        false,
                        false,
                        n,
                        start_pos,
                        kv_dim,
                        head_dim,
                        heads,
                        kv_heads,
                        cache.cache_len,
                        0,
                        attn.scale,
                        attn_logit_softcap,
                        attn.window,
                        cache.ring,
                        extras,
                    )?;
                }
                DeviceKvStorage::Q8 {
                    k,
                    k_scales,
                    v,
                    v_scales,
                    blocks_per_row,
                } => {
                    store_kv_q8_rows(
                        cuda,
                        k,
                        k_scales,
                        v,
                        v_scales,
                        &batch.k,
                        &batch.v,
                        start_pos,
                        0,
                        n,
                        kv_dim,
                        *blocks_per_row,
                        cache.cache_len,
                    )?;
                    attention_batch_mixed_biased(
                        cuda,
                        &batch.q,
                        &mut batch.attn_out,
                        None,
                        None,
                        Some(k),
                        Some(v),
                        Some(k_scales),
                        Some(v_scales),
                        true,
                        true,
                        n,
                        start_pos,
                        kv_dim,
                        head_dim,
                        heads,
                        kv_heads,
                        cache.cache_len,
                        *blocks_per_row,
                        attn.scale,
                        attn_logit_softcap,
                        attn.window,
                        cache.ring,
                        extras,
                    )?;
                }
                DeviceKvStorage::Fp4 {
                    k,
                    k_scales,
                    v,
                    v_scales,
                    ..
                } => {
                    store_kv_fp4_rows(
                        cuda,
                        k,
                        k_scales,
                        v,
                        v_scales,
                        &batch.k,
                        &batch.v,
                        start_pos,
                        0,
                        n,
                        kv_heads,
                        head_dim,
                        kv_dim,
                        cache.cache_len,
                    )?;
                    attention_batch_fp4_biased(
                        cuda,
                        &batch.q,
                        &mut batch.attn_out,
                        k,
                        v,
                        k_scales,
                        v_scales,
                        n,
                        start_pos,
                        kv_dim,
                        head_dim,
                        heads,
                        kv_heads,
                        cache.cache_len,
                        attn.scale,
                        attn_logit_softcap,
                        attn.window,
                        cache.ring,
                        extras,
                    )?;
                }
                DeviceKvStorage::Specache(_) => {
                    return Err(unsupported("looped decoder does not support SpeCache"));
                }
            }
        } else {
            // Sliding ring wraps within this chunk: store and attend one row at a time.
            let extras = AttentionBiasInputs {
                sinks: blk.attn_sink.as_ref().map(|_| &ls.sinks),
                rel_bias: blk
                    .relative_bias
                    .as_ref()
                    .map(|rb| (&ls.rel, &rb.proj, d_rel, rb.extent)),
            };
            for row in 0..n {
                let pos = start_pos + row;
                let start = if attn.window > 0 {
                    pos.saturating_sub(attn.window - 1)
                } else {
                    0
                };
                copy_d2d(cuda, &scratch.q, 0, &batch.q, row * q_dim, q_dim)?;
                copy_d2d(cuda, &scratch.k, 0, &batch.k, row * kv_dim, kv_dim)?;
                copy_d2d(cuda, &scratch.v, 0, &batch.v, row * kv_dim, kv_dim)?;
                if blk.attn_sink.is_some() {
                    let sinks = batch.sinks.as_ref().ok_or_else(|| {
                        unsupported(format!("layer {index}: missing attn sink scratch"))
                    })?;
                    copy_d2d(cuda, &ls.sinks, 0, sinks, row * heads, heads)?;
                }
                if blk.relative_bias.is_some() {
                    let rel = batch.rel.as_ref().ok_or_else(|| {
                        unsupported(format!("layer {index}: missing relative bias scratch"))
                    })?;
                    copy_d2d(cuda, &ls.rel, 0, rel, row * rel_width, rel_width)?;
                }
                store_and_attend_row(
                    cuda,
                    cache,
                    &mut scratch.q,
                    &scratch.k,
                    &scratch.v,
                    &mut scratch.attn_out,
                    &mut scratch.attn_splits,
                    pos,
                    start,
                    None,
                    kv_dim,
                    head_dim,
                    heads,
                    kv_heads,
                    attn.scale,
                    attn_logit_softcap,
                    extras,
                )?;
                copy_d2d(
                    cuda,
                    &batch.attn_out,
                    row * q_dim,
                    &scratch.attn_out,
                    0,
                    q_dim,
                )?;
            }
        }

        if rotate_fp4_batch {
            hadamard_heads(cuda, &mut batch.attn_out, n * heads, head_dim, false)?;
        }
    }

    drop(section);
    // 8. Output sigmoid gate and O projection (`proj` -> `h[0]`).
    if attn.gate.is_some() {
        let gate = batch
            .gate
            .as_ref()
            .ok_or_else(|| unsupported(format!("layer {index}: missing attn gate scratch")))?;
        mul_sigmoid(cuda, &mut batch.attn_out, gate, n * q_dim)?;
    }
    gemm.project(
        Op::OProj,
        &mut batch.gemm,
        &attn.wo,
        &batch.attn_out,
        &mut batch.h[0],
        n,
    )?;

    let section = span!(
        cuda,
        Op::Residual,
        Cost::traffic(0),
        "L{index} attn_residual"
    );
    // 9. Post-attention conv (`h[0]`) and block-boundary residual update (`residual` -> `h[1]`).
    if let Some(conv) = &blk.post_attn_conv {
        run_depthwise_conv_target_in_place(
            gemm,
            &mut batch.gemm,
            conv,
            None,
            &mut batch.h[0],
            visit,
            index,
            pass,
            2,
            &mut target,
            record_rollback,
            batch.dynamic_rows.as_mut(),
            n,
        )?;
    }
    let boundary = index.is_multiple_of(block_residual_layers.max(1));
    if boundary {
        if *block_count >= batch.max_rows {
            return Err(shape(
                "block_rows",
                format!("layer {index}: block-state stack overflow"),
            ));
        }
        copy_d2d(
            cuda,
            &batch.block_rows,
            *block_count * row_stride,
            &batch.x,
            0,
            tok_elems,
        )?;
        *block_count += 1;
        copy_d2d(cuda, &batch.h[1], 0, &batch.h[0], 0, tok_elems)?;
    } else {
        let [proj, residual, ..] = &mut batch.h;
        copy_d2d(cuda, residual, 0, &batch.x, 0, tok_elems)?;
        add_vectors_n(cuda, residual, proj, tok_elems)?;
    }

    drop(section);
    let section = span!(
        cuda,
        Op::BlockResidual,
        Cost::traffic(0),
        "L{index} block_residual_mlp"
    );
    // 10. MLP input block residual (`mlp_input` -> `h[0]`, keeping `residual` in `h[1]`),
    // optional message gate (`h[2]`/`h[3]` as forget/gain, `attn_out` as `gate_concat`),
    // FFN norm (`mlp_normed` -> `h[2]`), FFN (`proj` -> `h[0]`), post-FFN conv.
    let mlp_rows = *block_count + 1;
    {
        let [mlp_input, residual, ..] = &mut batch.h;
        block_residual_multi_into(
            cuda,
            if *block_count > 0 {
                Some(&batch.block_rows)
            } else {
                None
            },
            residual,
            &queries.ffn,
            &mut [mlp_input],
            BLOCK_RESIDUAL_EPS,
            mlp_rows,
            1,
            n,
            hidden,
            row_stride,
        )?;
    }
    if has_messages {
        let ctrl = blk
            .controllers
            .as_ref()
            .ok_or_else(|| unsupported(format!("layer {index}: missing message controllers")))?;
        let mp = batch
            .multi_pass
            .as_mut()
            .ok_or_else(|| unsupported(format!("layer {index}: missing multi-pass scratch")))?;
        let [mlp_input, _, gate_forget, gate_gain, _] = &mut batch.h;
        run_message_gate_batch(
            gemm,
            &mut batch.gemm,
            &ctrl.mlp,
            mlp_input,
            &mp.message_out,
            3,
            row_stride,
            hidden,
            n,
            eps,
            &mut batch.attn_out,
            &mut mp.gate_rank,
            gate_forget,
            gate_gain,
        )?;
    }

    drop(section);
    let section = span!(
        cuda,
        Op::RmsNorm,
        cost::rmsnorm(n, hidden),
        "L{index} ffn_norm [{n}x{hidden}]"
    );
    let (_, ffn_norm) = layer.single_norms()?;
    {
        let [mlp_input, _, mlp_normed, ..] = &mut batch.h;
        rmsnorm_rows(cuda, mlp_normed, mlp_input, ffn_norm, eps, hidden, n)?;
    }

    drop(section);
    let mut ran_routed = false;
    {
        let [proj, _, mlp_normed, ..] = &mut batch.h;
        match &mut layer.ffn {
            DeviceFfn::HostRouted(host) => {
                let _r = span!(
                    cuda,
                    Op::RoutedFfn,
                    Cost::traffic(0),
                    "L{index} routed_ffn [{n} rows]"
                );
                host.run_batch_streamed(
                    gemm,
                    &mut batch.moe,
                    mlp_normed,
                    proj,
                    n,
                    !record_rollback,
                )?;
                ran_routed = true;
            }
            DeviceFfn::DeviceRouted(routed) => {
                let _r = span!(
                    cuda,
                    Op::RoutedFfn,
                    Cost::traffic(0),
                    "L{index} routed_ffn [{n} rows]"
                );
                routed.run_batch(
                    gemm,
                    mode,
                    index,
                    &mut batch.moe,
                    mlp_normed,
                    proj,
                    &mut batch.row_in,
                    &mut batch.row_out,
                    hidden,
                    n,
                    None,
                )?;
                ran_routed = true;
            }
            DeviceFfn::Dense(_) | DeviceFfn::HostDense(_) => {}
        }
        if !ran_routed {
            for row in 0..n {
                copy_d2d(cuda, &scratch.norm, 0, mlp_normed, row * hidden, hidden)?;
                run_ffn(cuda, blas, scratch, layer, hidden, mode, None, None)?;
                copy_d2d(cuda, proj, row * hidden, &scratch.proj, 0, hidden)?;
            }
        }
    }

    let section = span!(
        cuda,
        Op::Residual,
        Cost::traffic(0),
        "L{index} ffn_residual"
    );
    if let Some(conv) = &blk.post_ffn_conv {
        run_depthwise_conv_target_in_place(
            gemm,
            &mut batch.gemm,
            conv,
            None,
            &mut batch.h[0],
            visit,
            index,
            pass,
            3,
            &mut target,
            record_rollback,
            batch.dynamic_rows.as_mut(),
            n,
        )?;
    }

    copy_d2d(cuda, &batch.x, 0, &batch.h[1], 0, tok_elems)?;
    add_vectors_n(cuda, &mut batch.x, &batch.h[0], tok_elems)?;
    drop(section);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn tiny_inkling_fixture() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../oracle/inkling/tiny-model/tiny.mcf")
    }

    fn load_tiny_inkling(cuda: Cuda) -> DeviceModel {
        let path = tiny_inkling_fixture();
        let opts = super::super::DeviceOptions {
            max_context: 64,
            host_routed_experts: true,
            ..super::super::DeviceOptions::default()
        };
        DeviceModel::load(cuda, &path, &opts).expect("load tiny inkling")
    }

    #[test]
    fn verify_batch_skips_prefill_arena_and_evicts_on_idle_and_prefill() {
        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let _gpu_guard = mantle_testkit::gpu_lock();
        let mut model = load_tiny_inkling(cuda);
        let vocab = model.dims.vocab;
        {
            let cuda = &model.cuda;
            let layers = &model.layers;
            let looped = model.looped.as_deref_mut().expect("looped");
            looped
                .prepare_verify(cuda, layers, 8, vocab)
                .expect("prepare verify");
        }
        let _ = model
            .verify_tokens_looped(&[1, 2, 3, 4])
            .expect("verify batch");
        {
            let looped = model.looped.as_deref().expect("looped");
            let vb = looped
                .verify_batch
                .as_ref()
                .expect("verify_batch allocated");
            assert!(
                !vb.moe.table.has_arena(),
                "verify_batch must not allocate the 64 MiB TablePrefillArena"
            );
        }

        // Idle eviction clears looped.verify_batch and reports idempotently.
        assert!(model.evict_idle_verify_buffers());
        assert!(
            model
                .looped
                .as_deref()
                .expect("looped")
                .verify_batch
                .is_none()
        );
        assert!(!model.evict_idle_verify_buffers());

        // Repopulate verify_batch and confirm prefill_looped evicts it proactively.
        model.reset().expect("reset");
        let _ = model
            .verify_tokens_looped(&[1, 2, 3, 4])
            .expect("verify batch 2");
        assert!(
            model
                .looped
                .as_deref()
                .expect("looped")
                .verify_batch
                .is_some()
        );
        let _ = model
            .prefill(&[5, 6, 7, 8, 9, 10, 11, 12])
            .expect("prefill after verify");
        assert!(
            model
                .looped
                .as_deref()
                .expect("looped")
                .verify_batch
                .is_none(),
            "prefill_looped must evict idle verify_batch before allocating prefill scratch"
        );
    }

    #[test]
    fn slim_looped_batch_and_tiled_attention_subchunks_match_serial() {
        let Ok(cuda_a) = Cuda::new() else {
            return;
        };
        let Ok(cuda_b) = Cuda::new() else {
            return;
        };
        let _gpu_guard = mantle_testkit::gpu_lock();
        let mut batched = load_tiny_inkling(cuda_a);
        let mut serial = load_tiny_inkling(cuda_b);
        // 20 tokens > sliding_window_size (8) and exercises all 3 loop passes,
        // cross-pass message gates, and ring KV wrapping.
        let tokens: Vec<u32> = (1..=20).collect();

        // Force small attention sub-chunks (attn_tile_cap = 4 < n = 20) to test
        // tiled attention sub-chunking alongside slimmed h[0..5] aliasing.
        let mut batch = LoopedBatch::new(&batched.cuda, &batched, tokens.len(), true)
            .expect("alloc looped batch");
        batch.attn_tile_cap = 4;
        let (mut rows, _) = batched
            .prefill_looped_chunk(
                &tokens,
                &mut batch,
                LoopedBatchTarget::Prefill { start_pos: 0 },
                LoopedLogitsMode::LastRow,
                None,
                false,
                None,
            )
            .expect("subchunked prefill");
        let got = rows.pop().expect("last logits");

        let mut want = Vec::new();
        for &tok in &tokens {
            want = serial.forward_token(tok).expect("serial forward");
        }
        assert_eq!(got.len(), want.len());
        let max_diff = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 5e-2,
            "slimmed/subchunked looped batch diverged from serial decode: max_diff={max_diff}"
        );
    }

    #[test]
    fn prefill_no_logits_impl_matches_prefill_state() {
        let Ok(cuda_a) = Cuda::new() else {
            return;
        };
        let Ok(cuda_b) = Cuda::new() else {
            return;
        };
        let _gpu_guard = mantle_testkit::gpu_lock();
        let mut with_logits = load_tiny_inkling(cuda_a);
        let mut no_logits = load_tiny_inkling(cuda_b);
        let prefix: Vec<u32> = (1..=12).collect();

        let _ = with_logits.prefill(&prefix).expect("prefill");
        no_logits
            .prefill_no_logits_impl(&prefix)
            .expect("prefill_no_logits_impl");
        assert_eq!(no_logits.position(), with_logits.position());

        let want = with_logits.forward_token(13).expect("next with_logits");
        let got = no_logits.forward_token(13).expect("next no_logits");
        assert_eq!(got.len(), want.len());
        for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(
                g.to_bits(),
                w.to_bits(),
                "logit mismatch at {i}: got={g} want={w}"
            );
        }
    }

    #[test]
    fn prefill_looped_probing_prepares_and_releases_sidecar_batch_taps() {
        use super::super::sidecar::{
            DeviceSidecarDrafter, SampleCandidateFn, SidecarCapturedTaps, SidecarTapSpec,
            SidecarTargetCtx,
        };
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };

        struct CountingSidecar {
            spec: SidecarTapSpec,
            committed: Arc<AtomicUsize>,
        }

        impl DeviceSidecarDrafter for CountingSidecar {
            fn kind_name(&self) -> &'static str {
                "test"
            }
            fn block_size(&self) -> usize {
                8
            }
            fn max_draft_tokens(&self) -> usize {
                7
            }
            fn position(&self) -> usize {
                self.committed.load(Ordering::Relaxed)
            }
            fn vram_bytes(&self) -> usize {
                0
            }
            fn tap_spec(&self) -> &SidecarTapSpec {
                &self.spec
            }
            fn on_target_commit(
                &mut self,
                _ctx: &SidecarTargetCtx<'_>,
                taps: &SidecarCapturedTaps<'_>,
            ) -> Result<(), DeviceError> {
                assert_eq!(taps.hidden_taps.len(), self.spec.hidden_layers.len());
                assert!(taps.final_hidden.is_some());
                self.committed.fetch_add(taps.seq_len, Ordering::Relaxed);
                Ok(())
            }
            fn on_verify_taps(
                &mut self,
                _ctx: &SidecarTargetCtx<'_>,
                _taps: &SidecarCapturedTaps<'_>,
            ) -> Result<(), DeviceError> {
                Ok(())
            }
            fn on_commit_block(
                &mut self,
                _ctx: &SidecarTargetCtx<'_>,
                _accepted_count: usize,
            ) -> Result<(), DeviceError> {
                Ok(())
            }
            fn draft_greedy(
                &mut self,
                _ctx: &SidecarTargetCtx<'_>,
                _scratch: &mut super::super::Scratch,
                _anchor: u32,
                _n: usize,
            ) -> Result<Vec<i32>, DeviceError> {
                Ok(Vec::new())
            }
            fn draft_stochastic(
                &mut self,
                _ctx: &SidecarTargetCtx<'_>,
                _scratch: &mut super::super::Scratch,
                _anchor: u32,
                _n: usize,
                _sample_candidates: &mut SampleCandidateFn<'_>,
            ) -> Result<Vec<i32>, DeviceError> {
                Ok(Vec::new())
            }
            fn truncate(&mut self, _cuda: &Cuda, pos: usize) -> Result<(), DeviceError> {
                self.committed.store(pos, Ordering::Relaxed);
                Ok(())
            }
            fn reset(&mut self, _cuda: &Cuda) -> Result<(), DeviceError> {
                self.committed.store(0, Ordering::Relaxed);
                Ok(())
            }
        }

        let Ok(cuda) = Cuda::new() else {
            return;
        };
        let _gpu_guard = mantle_testkit::gpu_lock();
        let mut model = load_tiny_inkling(cuda);
        let tap_spec = SidecarTapSpec {
            hidden_layers: vec![0, 1],
            aux_prev_layers: Vec::new(),
            qsa_layers: Vec::new(),
            gdn_layers: Vec::new(),
            needs_final_hidden: true,
        };
        let committed = Arc::new(AtomicUsize::new(0));
        let effective_layers = model.layers.len();
        let capture = super::super::SidecarCapture::new(
            &model.cuda,
            tap_spec.clone(),
            &model.layers,
            effective_layers,
            model.dims.hidden,
        )
        .expect("create sidecar capture");
        model.sidecar = Some(Box::new(CountingSidecar {
            spec: tap_spec,
            committed: Arc::clone(&committed),
        }));
        model.sidecar_capture = Some(capture);

        // Probing allocates `batch_taps` for the chosen `cap` BEFORE checking
        // headroom so `batch_taps` VRAM is counted inside the probe loop.
        let batch = model
            .probe_looped_prefill_batch(16, 16, false, super::super::PREFILL_WORKSPACE_HEADROOM)
            .expect("probe with sidecar capture");
        assert_eq!(batch.cap, 16);
        {
            let sc = model.sidecar_capture.as_ref().expect("sidecar capture");
            let taps = sc
                .batch_taps
                .as_ref()
                .expect("batch_taps allocated inside probe loop");
            assert_eq!(taps.rows_cap, 16);
            assert!(taps.byte_len() > 0);
        }
        drop(batch);

        // When headroom is insufficient, the probe steps down cleanly and
        // releases `batch_taps` instead of leaking it into VRAM.
        assert!(
            model
                .probe_looped_prefill_batch(16, 16, false, usize::MAX)
                .is_err(),
            "impossible headroom must fail probe"
        );
        assert!(
            model
                .sidecar_capture
                .as_ref()
                .expect("sidecar capture")
                .batch_taps
                .is_none(),
            "failed probe must release sidecar batch_taps"
        );

        // End-to-end batched prefill commits all taps and releases `batch_taps`.
        let tokens: Vec<u32> = (1..=12).collect();
        let _ = model.prefill(&tokens).expect("prefill with sidecar taps");
        assert!(model.prefill_stats.batched);
        assert_eq!(committed.load(Ordering::Relaxed), tokens.len());
        assert!(
            model
                .sidecar_capture
                .as_ref()
                .expect("sidecar capture")
                .batch_taps
                .is_none(),
            "prefill_looped must release sidecar batch_taps after committing chunks"
        );

        // Serial fallback path also commits all taps and leaves `batch_taps` cleared.
        model.reset().expect("reset");
        model.inject_batch_alloc_failure = true;
        let _ = model
            .prefill(&tokens)
            .expect("serial fallback with sidecar taps");
        assert!(!model.prefill_stats.batched);
        assert_eq!(committed.load(Ordering::Relaxed), tokens.len());
        assert!(
            model
                .sidecar_capture
                .as_ref()
                .expect("sidecar capture")
                .batch_taps
                .is_none(),
            "serial fallback must not retain sidecar batch_taps"
        );
    }
}
