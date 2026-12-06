//! Looped and block-attention-residual decoder execution on a CUDA device.
//!
//! Layers in a block-residual stack read their attention and FFN inputs from a
//! per-token softmax over saved boundary states plus the current running state.
//! When the config declares a loop range `[loop_start, loop_end)` with more
//! than one pass, each pass owns its own KV caches and causal convolution
//! states, and passes after the first mix messages from the previous pass into
//! the layer inputs through low-rank tanh-gated controllers.

use std::collections::HashMap;

use mantle_engine::profile::Phase;
use mantle_engine::runtime::{
    DepthwiseConv, Instance, Layer, MessageGate, MoEActivation, MoEExperts, MoELayer, StackedMat,
};

use super::{
    DeviceAttention, DeviceError, DeviceFfn, DeviceKv, DeviceKvStorage, DeviceKvType, DeviceLayer,
    DeviceModel, Int8Decode, PhaseScope, Resident, Scratch, WeightCache, account_weight,
    allocate_kv, branch_scale, check_weight_shape, host_embedding_row, layer_head_count,
    layer_kv_heads, matvec_selected, require_device_weight, run_ffn, shape, unsupported,
    upload_values, upload_weight,
};
use crate::moe::{NativeExpertWeights, RoutedActivation, RoutedScratch, routed_ffn};
use crate::{
    AttentionBiasInputs, Blas, Cuda, DeviceBuffer, add_vectors_n, attention_decode_mixed_biased,
    block_residual_multi, causal_short_conv_dynamic, causal_short_conv_static, l2_clip_headwise,
    log_scale_positions, logit_softcap, mul_sigmoid, rms0_headwise, rmsnorm, scale_f32_in_place,
    store_kv_pairs_f16, store_kv_pairs_q8_row_broadcast, tanh_gated_blend,
};

/// Unweighted RMS epsilon for block-attention residuals.
const BLOCK_RESIDUAL_EPS: f32 = 1e-6;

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
    router: DeviceBuffer,
    bias: Option<DeviceBuffer>,
    bias_len: usize,
    gate_up: NativeExpertWeights,
    down: NativeExpertWeights,
    top_k: usize,
    route_scale: f32,
    router_score: mantle_engine::RouterScore,
    activation: RoutedActivation,
    scratch: RoutedScratch,
}

impl NativeRoutedFfn {
    pub(super) fn from_moe(
        cuda: &Cuda,
        moe: &MoELayer,
        hidden: usize,
    ) -> Result<Self, DeviceError> {
        let MoEExperts::Interleaved(stacked) = &moe.experts else {
            return Err(unsupported(
                "on-device MoE requires interleaved native experts",
            ));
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

        // Decode router rows to f32 for `routed_ffn`'s cuBLAS GEMV.
        let mut router_f32 = vec![0.0f32; experts * hidden];
        let mut row = Vec::with_capacity(hidden);
        for expert in 0..experts {
            host_embedding_row(&moe.router, expert as u32, &mut row)?;
            router_f32[expert * hidden..(expert + 1) * hidden].copy_from_slice(&row);
        }
        let router = cuda.alloc_from(&router_f32)?;

        let (bias, bias_len) = if moe.expert_bias.is_empty() {
            (None, 0)
        } else {
            let len = moe.expert_bias.len();
            (Some(upload_values(cuda, &moe.expert_bias)?), len)
        };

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
        let activation = match moe.activation {
            MoEActivation::Silu => RoutedActivation::Silu,
            MoEActivation::SoftcappedSwiglu { gate_cap, up_cap } => {
                RoutedActivation::SoftcappedSwiglu { gate_cap, up_cap }
            }
        };
        let scratch = RoutedScratch::new(cuda, experts, moe.top_k, intermediate, hidden)?;
        Ok(Self {
            router,
            bias,
            bias_len,
            gate_up,
            down,
            top_k: moe.top_k,
            route_scale: moe.route_scale,
            router_score: moe.router_score,
            activation,
            scratch,
        })
    }

    pub(super) fn byte_len(&self) -> usize {
        self.router.byte_len()
            + self.bias.as_ref().map_or(0, DeviceBuffer::byte_len)
            + self.gate_up.byte_len()
            + self.down.byte_len()
            + self.scratch.byte_len()
    }

    pub(super) fn run(
        &mut self,
        cuda: &Cuda,
        blas: &Blas,
        input: &DeviceBuffer,
        out: &mut DeviceBuffer,
    ) -> Result<(), DeviceError> {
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
            self.router_score,
            self.activation,
            &mut self.scratch,
            out,
        )?;
        Ok(())
    }
}

/// Whether `moe` can execute natively on the GPU without `host_routed_experts`.
pub(super) fn supports_native_device_moe(moe: &MoELayer) -> bool {
    moe.shared.is_none()
        && matches!(
            &moe.experts,
            MoEExperts::Interleaved(stacked)
                if matches!(
                    (&stacked.gate_up, &stacked.down),
                    (StackedMat::Native(_), StackedMat::Native(_))
                )
        )
}

/// Planned device bytes for one [`NativeRoutedFfn`].
pub(super) fn planned_native_moe_bytes(
    moe: &MoELayer,
    hidden: usize,
) -> Result<(usize, usize), DeviceError> {
    let MoEExperts::Interleaved(stacked) = &moe.experts else {
        return Err(unsupported(
            "on-device MoE requires interleaved native experts",
        ));
    };
    let (StackedMat::Native(gu), StackedMat::Native(dn)) = (&stacked.gate_up, &stacked.down) else {
        return Err(unsupported(
            "on-device MoE requires native NVFP4/MXFP8 experts",
        ));
    };
    let experts = stacked.experts;
    let intermediate = stacked.intermediate;
    let top_k = moe.top_k;
    let router_bytes = experts * hidden * 4;
    let bias_bytes = if moe.expert_bias.is_empty() {
        0
    } else {
        moe.expert_bias.len() * 4
    };
    let weights_bytes =
        (gu.layout.codes_len + gu.layout.scales_len + dn.layout.codes_len + dn.layout.scales_len)
            as usize;
    let scratch_bytes = (experts + top_k + top_k + 2 * intermediate + intermediate + hidden) * 4;
    let tensors = 2 + usize::from(!moe.expert_bias.is_empty());
    Ok((
        router_bytes + bias_bytes + weights_bytes + scratch_bytes,
        tensors,
    ))
}

/// Whether `instance` uses the block-attention-residual / looped decoder path.
pub(super) fn is_block_residual_model(instance: &Instance) -> bool {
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
    /// `[key_conv, value_conv, post_attn_conv, post_ffn_conv]`, oldest first.
    conv: [Option<DeviceBuffer>; 4],
}

impl DeviceVisitState {
    pub(super) fn kv_byte_len(&self) -> usize {
        self.kv.byte_len()
    }

    pub(super) fn conv_byte_len(&self) -> usize {
        self.conv.iter().flatten().map(DeviceBuffer::byte_len).sum()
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
    q_clipped: DeviceBuffer,
    rel: DeviceBuffer,
    rel_clipped: DeviceBuffer,
    sinks: DeviceBuffer,
    conv_out: DeviceBuffer,
    dynamic_row: DeviceBuffer,
    block_rows: DeviceBuffer,
    block_outs: DeviceBuffer,
    pre_hidden: DeviceBuffer,
    previous_rows: DeviceBuffer,
    previous_hidden: DeviceBuffer,
    message_out: DeviceBuffer,
    gate_concat: DeviceBuffer,
    gate_rank: DeviceBuffer,
    gate_forget: DeviceBuffer,
    gate_gain: DeviceBuffer,
    gate_out: DeviceBuffer,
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
        let max_q_dim = instance
            .layers
            .iter()
            .map(|l| layer_head_count(instance, l) * l.head_dim)
            .max()
            .unwrap_or(1)
            .max(1);
        let max_kv_stride = instance
            .layers
            .iter()
            .enumerate()
            .map(|(i, l)| layer_kv_heads(instance, i) * l.head_dim)
            .max()
            .unwrap_or(1)
            .max(1);
        let d_rel = instance.config.d_rel.max(1);
        let max_rel = max_heads * d_rel;
        let max_conv_width = hidden.max(max_kv_stride);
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
            max_q_dim,
            max_rel,
            max_conv_width,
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
            + s.max_q_dim // q_clipped
            + s.max_rel // rel
            + s.max_rel // rel_clipped
            + s.max_heads // sinks
            + s.max_conv_width // conv_out
            + s.max_dynamic // dynamic_row
            + s.max_rows * s.hidden // block_rows
            + 4 * s.hidden // block_outs
            + s.hidden // pre_hidden
            + s.max_rows * s.hidden // previous_rows
            + s.hidden // previous_hidden
            + 4 * s.hidden // message_out
            + 2 * s.hidden // gate_concat
            + s.max_rank // gate_rank
            + s.hidden // gate_forget
            + s.hidden // gate_gain
            + s.hidden // gate_out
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
            q_clipped: cuda.alloc_f32(s.max_q_dim)?,
            rel: cuda.alloc_f32(s.max_rel)?,
            rel_clipped: cuda.alloc_f32(s.max_rel)?,
            sinks: cuda.alloc_f32(s.max_heads)?,
            conv_out: cuda.alloc_f32(s.max_conv_width)?,
            dynamic_row: cuda.alloc_f32(s.max_dynamic)?,
            block_rows: cuda.alloc_f32(s.max_rows * s.hidden)?,
            block_outs: cuda.alloc_f32(4 * s.hidden)?,
            pre_hidden: cuda.alloc_f32(s.hidden)?,
            previous_rows: cuda.alloc_f32(s.max_rows * s.hidden)?,
            previous_hidden: cuda.alloc_f32(s.hidden)?,
            message_out: cuda.alloc_f32(4 * s.hidden)?,
            gate_concat: cuda.alloc_f32(2 * s.hidden)?,
            gate_rank: cuda.alloc_f32(s.max_rank)?,
            gate_forget: cuda.alloc_f32(s.hidden)?,
            gate_gain: cuda.alloc_f32(s.hidden)?,
            gate_out: cuda.alloc_f32(s.hidden)?,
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
            + self.q_clipped.byte_len()
            + self.rel.byte_len()
            + self.rel_clipped.byte_len()
            + self.sinks.byte_len()
            + self.conv_out.byte_len()
            + self.dynamic_row.byte_len()
            + self.block_rows.byte_len()
            + self.block_outs.byte_len()
            + self.pre_hidden.byte_len()
            + self.previous_rows.byte_len()
            + self.previous_hidden.byte_len()
            + self.message_out.byte_len()
            + self.gate_concat.byte_len()
            + self.gate_rank.byte_len()
            + self.gate_forget.byte_len()
            + self.gate_gain.byte_len()
            + self.gate_out.byte_len()
            + self.mlp_input.byte_len()
            + self.mlp_normed.byte_len()
    }
}

struct LoopedScratchSizes {
    hidden: usize,
    max_heads: usize,
    max_q_dim: usize,
    max_rel: usize,
    max_conv_width: usize,
    max_dynamic: usize,
    max_rank: usize,
    max_rows: usize,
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
}

impl DeviceLooped {
    pub(super) fn build(
        cuda: &Cuda,
        instance: &Instance,
        max_context: usize,
        kv_type: DeviceKvType,
        passes: usize,
    ) -> Result<Self, DeviceError> {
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

        let mut visits = Vec::with_capacity(layers);
        for (index, layer) in instance.layers.iter().enumerate() {
            let count = layer_visit_count(instance, index, passes);
            let mut layer_visits = Vec::with_capacity(count);
            for _ in 0..count {
                let kv = allocate_kv(cuda, layer, max_context, kv_type, true)?
                    .ok_or_else(|| unsupported(format!("layer {index}: missing KV cache")))?;
                let alloc_conv =
                    |conv: &Option<DepthwiseConv>| -> Result<Option<DeviceBuffer>, DeviceError> {
                        let Some(conv) = conv else {
                            return Ok(None);
                        };
                        let state_len = conv.state_len();
                        if state_len == 0 {
                            return Ok(None);
                        }
                        let buf = cuda.alloc_from(&vec![0.0f32; state_len])?;
                        Ok(Some(buf))
                    };
                let conv = [
                    alloc_conv(&layer.key_conv)?,
                    alloc_conv(&layer.value_conv)?,
                    alloc_conv(&layer.post_attn_conv)?,
                    alloc_conv(&layer.post_ffn_conv)?,
                ];
                layer_visits.push(DeviceVisitState { kv, conv });
            }
            visits.push(layer_visits);
        }

        let scratch = LoopedScratch::new(cuda, instance)?;
        Ok(Self {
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
            visits,
            scratch,
        })
    }

    pub(super) fn aux_byte_len(&self) -> usize {
        let mut total = self
            .embedding_norm
            .as_ref()
            .map_or(0, DeviceBuffer::byte_len)
            + self.output_residual_query.byte_len();
        for mq in &self.message_queries {
            total += mq.byte_len();
        }
        for layer_visits in &self.visits {
            for visit in layer_visits {
                total += visit.conv_byte_len();
            }
        }
        total
    }

    pub(super) fn kv_byte_len(&self) -> usize {
        self.visits
            .iter()
            .flat_map(|v| v.iter())
            .map(DeviceVisitState::kv_byte_len)
            .sum()
    }

    pub(super) fn scratch_byte_len(&self) -> usize {
        self.scratch.byte_len()
    }

    pub(super) fn reset(&mut self, cuda: &Cuda) -> Result<(), DeviceError> {
        for layer_visits in &mut self.visits {
            for visit in layer_visits {
                for state in visit.conv.iter_mut().flatten() {
                    scale_f32_in_place(cuda, state, 0.0)?;
                }
            }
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
    seen: &mut HashMap<(usize, usize, u8), usize>,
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
        Some(rb) => Some(DeviceRelativeBias {
            w: upload_weight(cuda, &rb.w, cache)?,
            clip_scale: upload_values(cuda, &rb.clip_scale)?,
            proj: upload_values(cuda, &rb.proj)?,
            extent: rb.extent,
        }),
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

fn copy_d2d(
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

#[allow(clippy::too_many_arguments)]
fn run_depthwise_conv(
    cuda: &Cuda,
    blas: &Blas,
    mode: Int8Decode,
    conv: &DeviceDepthwiseConv,
    dynamic_input: &DeviceBuffer,
    src: &DeviceBuffer,
    dst: &mut DeviceBuffer,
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
                causal_short_conv_static(cuda, dst, src, weight, st, 1, *channels, *kernel)?;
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
            project(
                cuda,
                blas,
                mode,
                weight_proj,
                dynamic_row,
                dynamic_input,
                bf16,
                x_quant,
                x_scale,
            )?;
            let st = state
                .as_mut()
                .ok_or_else(|| unsupported("missing dynamic short-conv state"))?;
            causal_short_conv_dynamic(
                cuda,
                dst,
                src,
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
    ls_gate_out: &mut DeviceBuffer,
    ls_mlp_normed: &mut DeviceBuffer,
    bf16: &mut DeviceBuffer,
    x_quant: &mut DeviceBuffer,
    x_scale: &mut DeviceBuffer,
) -> Result<(), DeviceError> {
    // 1. rms0(input) -> gate_concat[0..hidden]
    rms0_headwise(cuda, ls_gate_out, input, eps, hidden, 1)?;
    copy_d2d(cuda, ls_gate_concat, 0, ls_gate_out, 0, hidden)?;

    // 2. rms0(message[slot]) -> gate_concat[hidden..2*hidden]
    copy_d2d(
        cuda,
        ls_mlp_normed,
        0,
        message_all,
        message_slot * hidden,
        hidden,
    )?;
    rms0_headwise(cuda, ls_gate_out, ls_mlp_normed, eps, hidden, 1)?;
    copy_d2d(cuda, ls_gate_concat, hidden, ls_gate_out, 0, hidden)?;

    // 3. rank = down * concat; forget = w_forget * rank; gain = w_gain * rank
    let _ = gate.rank;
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
    project(
        cuda,
        blas,
        mode,
        &gate.forget,
        ls_gate_forget,
        ls_gate_rank,
        bf16,
        x_quant,
        x_scale,
    )?;
    project(
        cuda,
        blas,
        mode,
        &gate.gain,
        ls_gate_gain,
        ls_gate_rank,
        bf16,
        x_quant,
        x_scale,
    )?;

    // 4. out = (1 - tanh(forget)) * input + tanh(gain) * message[slot]
    tanh_gated_blend(
        cuda,
        ls_gate_out,
        input,
        ls_mlp_normed,
        ls_gate_forget,
        ls_gate_gain,
        hidden,
    )?;
    copy_d2d(cuda, input, 0, ls_gate_out, 0, hidden)?;
    Ok(())
}

impl DeviceModel {
    /// Executes one token through the block-residual / looped decoder path.
    pub(super) fn run_looped_core(
        &mut self,
        mut taps: Option<&mut Vec<Vec<f32>>>,
    ) -> Result<(), DeviceError> {
        let DeviceModel {
            blas,
            cuda,
            layers,
            scratch,
            output,
            output_norm,
            looped,
            dims,
            rms_epsilon,
            lm_head_multiplier,
            final_logit_softcap,
            attn_logit_softcap,
            int8_decode,
            pos: model_pos,
            ..
        } = self;

        let looped = looped
            .as_mut()
            .ok_or_else(|| unsupported("missing looped decoder state"))?;
        let hidden = dims.hidden;
        let eps = *rms_epsilon;
        let position = *model_pos;
        let mode = *int8_decode;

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

        // Pre-loop layers (visit 0, no messages).
        for index in 0..loop_start {
            run_looped_layer(
                cuda,
                blas,
                &mut layers[index],
                &mut looped.visits[index][0],
                &mut looped.scratch,
                scratch,
                index,
                position,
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
                &mut block_count,
            )?;
            if let Some(taps) = taps.as_deref_mut() {
                let mut row = vec![0.0; hidden];
                scratch.x.download(cuda, &mut row)?;
                taps.push(row);
            }
        }

        if loop_start < loop_end {
            copy_d2d(cuda, &looped.scratch.pre_hidden, 0, &scratch.x, 0, hidden)?;
            let pre_count = block_count;
            let mut previous_count = 0usize;

            // First loop pass (visit 0, no messages).
            for index in loop_start..loop_end {
                run_looped_layer(
                    cuda,
                    blas,
                    &mut layers[index],
                    &mut looped.visits[index][0],
                    &mut looped.scratch,
                    scratch,
                    index,
                    position,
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
                    &mut block_count,
                )?;
                if let Some(taps) = taps.as_deref_mut() {
                    let mut row = vec![0.0; hidden];
                    scratch.x.download(cuda, &mut row)?;
                    taps.push(row);
                }
            }
            save_previous_pass(
                cuda,
                &mut looped.scratch,
                &scratch.x,
                pre_count,
                block_count,
                hidden,
                &mut previous_count,
            )?;

            // Later passes restart from the pre-loop state and take messages
            // from the previous pass.
            for pass in 1..passes {
                copy_d2d(cuda, &scratch.x, 0, &looped.scratch.pre_hidden, 0, hidden)?;
                block_count = pre_count;
                for index in loop_start..loop_end {
                    let loop_idx = index - loop_start;
                    let mq = looped.message_queries.get(loop_idx).ok_or_else(|| {
                        unsupported(format!("loop layer {loop_idx} has no message queries"))
                    })?;
                    let rows = previous_count + 1;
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
                    run_looped_layer(
                        cuda,
                        blas,
                        &mut layers[index],
                        &mut looped.visits[index][pass],
                        &mut looped.scratch,
                        scratch,
                        index,
                        position,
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
                        &mut block_count,
                    )?;
                    if let Some(taps) = taps.as_deref_mut() {
                        let mut row = vec![0.0; hidden];
                        scratch.x.download(cuda, &mut row)?;
                        taps.push(row);
                    }
                }
                save_previous_pass(
                    cuda,
                    &mut looped.scratch,
                    &scratch.x,
                    pre_count,
                    block_count,
                    hidden,
                    &mut previous_count,
                )?;
            }
        }

        // Post-loop layers (visit 0, no messages).
        for index in loop_end..layer_count {
            run_looped_layer(
                cuda,
                blas,
                &mut layers[index],
                &mut looped.visits[index][0],
                &mut looped.scratch,
                scratch,
                index,
                position,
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
                &mut block_count,
            )?;
            if let Some(taps) = taps.as_deref_mut() {
                let mut row = vec![0.0; hidden];
                scratch.x.download(cuda, &mut row)?;
                taps.push(row);
            }
        }

        // Final block-attention residual, output norm, lm_head, softcap.
        let _p = PhaseScope::new(cuda, Phase::OutputNorm);
        let final_rows = block_count + 1;
        block_residual_multi(
            cuda,
            if block_count > 0 {
                Some(&looped.scratch.block_rows)
            } else {
                None
            },
            &scratch.x,
            &looped.output_residual_query,
            &mut looped.scratch.block_outs,
            BLOCK_RESIDUAL_EPS,
            final_rows,
            1,
            1,
            hidden,
            hidden,
            hidden,
        )?;
        copy_d2d(
            cuda,
            &looped.scratch.mlp_input,
            0,
            &looped.scratch.block_outs,
            0,
            hidden,
        )?;
        rmsnorm(
            cuda,
            &mut scratch.norm,
            &looped.scratch.mlp_input,
            output_norm,
            eps,
        )?;
        drop(_p);

        let _p = PhaseScope::new(cuda, Phase::LmHead);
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
        let lm_scale = branch_scale(*lm_head_multiplier);
        if lm_scale != 1.0 {
            scale_f32_in_place(cuda, &mut scratch.logits, lm_scale)?;
        }
        if *final_logit_softcap > 0.0 {
            logit_softcap(cuda, &mut scratch.logits, *final_logit_softcap)?;
        }
        drop(_p);

        *model_pos += 1;
        Ok(())
    }
}

fn save_previous_pass(
    cuda: &Cuda,
    ls: &mut LoopedScratch,
    x: &DeviceBuffer,
    pre_count: usize,
    block_count: usize,
    hidden: usize,
    previous_count: &mut usize,
) -> Result<(), DeviceError> {
    let start = pre_count + 1;
    let count = block_count.saturating_sub(start);
    if count > ls.max_rows {
        return Err(shape(
            "block_rows",
            format!("previous-pass block rows {count} exceed {}", ls.max_rows),
        ));
    }
    for row in 0..count {
        copy_d2d(
            cuda,
            &ls.previous_rows,
            row * hidden,
            &ls.block_rows,
            (start + row) * hidden,
            hidden,
        )?;
    }
    *previous_count = count;
    copy_d2d(cuda, &ls.previous_hidden, 0, x, 0, hidden)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_looped_layer(
    cuda: &Cuda,
    blas: &Blas,
    layer: &mut DeviceLayer,
    visit: &mut DeviceVisitState,
    ls: &mut LoopedScratch,
    scratch: &mut Scratch,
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

    // 1. Attention input block residual.
    let queries = blk
        .block_residual
        .as_ref()
        .ok_or_else(|| unsupported(format!("layer {index}: missing block residual queries")))?;
    match &queries.attn {
        None => {
            copy_d2d(cuda, &ls.q_input, 0, &ls.layer_input, 0, hidden)?;
            copy_d2d(cuda, &ls.k_input, 0, &ls.layer_input, 0, hidden)?;
            copy_d2d(cuda, &ls.v_input, 0, &ls.layer_input, 0, hidden)?;
        }
        Some(attn_q) => {
            let rows = *block_count + 1;
            block_residual_multi(
                cuda,
                if *block_count > 0 {
                    Some(&ls.block_rows)
                } else {
                    None
                },
                &ls.layer_input,
                attn_q,
                &mut ls.block_outs,
                BLOCK_RESIDUAL_EPS,
                rows,
                queries.attn_rows,
                1,
                hidden,
                hidden,
                hidden,
            )?;
            if queries.attn_rows == 1 {
                copy_d2d(cuda, &ls.q_input, 0, &ls.block_outs, 0, hidden)?;
                copy_d2d(cuda, &ls.k_input, 0, &ls.block_outs, 0, hidden)?;
                copy_d2d(cuda, &ls.v_input, 0, &ls.block_outs, 0, hidden)?;
            } else {
                copy_d2d(cuda, &ls.q_input, 0, &ls.block_outs, 0, hidden)?;
                copy_d2d(cuda, &ls.k_input, 0, &ls.block_outs, hidden, hidden)?;
                copy_d2d(cuda, &ls.v_input, 0, &ls.block_outs, 2 * hidden, hidden)?;
            }
        }
    }

    // 1b. Cross-pass message gates on Q, K, V inputs.
    if has_messages {
        let ctrl = blk
            .controllers
            .as_ref()
            .ok_or_else(|| unsupported(format!("layer {index}: missing message controllers")))?;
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
                &mut ls.gate_out,
                &mut ls.mlp_normed,
                &mut scratch.bf16_act,
                &mut scratch.x_quant,
                &mut scratch.x_scale,
            )?;
        }
    }

    // 2. Input norms.
    let _p = PhaseScope::new(cuda, Phase::AttnNorm);
    rmsnorm(cuda, &mut ls.q_normed, &ls.q_input, &layer.attn_norm, eps)?;
    if blk.full || has_messages {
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
            (&layer.attn_norm, &layer.attn_norm)
        };
        rmsnorm(cuda, &mut ls.k_normed, &ls.k_input, k_norm_w, eps)?;
        rmsnorm(cuda, &mut ls.v_normed, &ls.v_input, v_norm_w, eps)?;
    } else {
        copy_d2d(cuda, &ls.k_normed, 0, &ls.q_normed, 0, hidden)?;
        copy_d2d(cuda, &ls.v_normed, 0, &ls.q_normed, 0, hidden)?;
    }
    drop(_p);

    // 3. Q, K, V projections.
    let _p = PhaseScope::new(cuda, Phase::QkvProj);
    let wk = attn
        .wk
        .as_ref()
        .ok_or_else(|| unsupported(format!("layer {index}: missing wk")))?;
    let wv = attn
        .wv
        .as_ref()
        .ok_or_else(|| unsupported(format!("layer {index}: missing wv")))?;
    project(
        cuda,
        blas,
        mode,
        &attn.wq,
        &mut scratch.q,
        &ls.q_normed,
        &mut scratch.bf16_act,
        &mut scratch.x_quant,
        &mut scratch.x_scale,
    )?;
    project(
        cuda,
        blas,
        mode,
        wk,
        &mut scratch.k,
        &ls.k_normed,
        &mut scratch.bf16_act,
        &mut scratch.x_quant,
        &mut scratch.x_scale,
    )?;
    project(
        cuda,
        blas,
        mode,
        wv,
        &mut scratch.v,
        &ls.v_normed,
        &mut scratch.bf16_act,
        &mut scratch.x_quant,
        &mut scratch.x_scale,
    )?;

    // 4. Key & value causal depthwise convs, K L2 clip, V unweighted RMSNorm.
    if let Some(conv) = &blk.key_conv {
        run_depthwise_conv(
            cuda,
            blas,
            mode,
            conv,
            &ls.k_normed,
            &scratch.k,
            &mut ls.conv_out,
            &mut visit.conv[0],
            &mut ls.dynamic_row,
            &mut scratch.bf16_act,
            &mut scratch.x_quant,
            &mut scratch.x_scale,
        )?;
        copy_d2d(cuda, &scratch.k, 0, &ls.conv_out, 0, kv_dim)?;
    }
    if qk_l2_clip_threshold > 0.0 {
        l2_clip_headwise(
            cuda,
            &mut ls.conv_out,
            &scratch.k,
            None,
            head_dim,
            kv_heads,
            kv_heads,
            qk_l2_clip_threshold,
        )?;
        copy_d2d(cuda, &scratch.k, 0, &ls.conv_out, 0, kv_dim)?;
    }
    if let Some(conv) = &blk.value_conv {
        run_depthwise_conv(
            cuda,
            blas,
            mode,
            conv,
            &ls.v_normed,
            &scratch.v,
            &mut ls.conv_out,
            &mut visit.conv[1],
            &mut ls.dynamic_row,
            &mut scratch.bf16_act,
            &mut scratch.x_quant,
            &mut scratch.x_scale,
        )?;
        copy_d2d(cuda, &scratch.v, 0, &ls.conv_out, 0, kv_dim)?;
    }
    rms0_headwise(cuda, &mut ls.conv_out, &scratch.v, eps, head_dim, kv_heads)?;
    copy_d2d(cuda, &scratch.v, 0, &ls.conv_out, 0, kv_dim)?;

    // 5. Query scaled L2 clip and full-layer position log scale.
    if let Some(q_clip) = &blk.q_l2_clip
        && qk_l2_clip_threshold > 0.0
    {
        l2_clip_headwise(
            cuda,
            &mut ls.q_clipped,
            &scratch.q,
            Some(q_clip),
            head_dim,
            heads,
            heads,
            qk_l2_clip_threshold,
        )?;
        if blk.full && log_scaling_alpha != 0.0 && log_scaling_n_floor > 0 {
            log_scale_positions(
                cuda,
                &mut scratch.q,
                &ls.q_clipped,
                q_dim,
                1,
                position,
                log_scaling_alpha,
                log_scaling_n_floor,
            )?;
        } else {
            copy_d2d(cuda, &scratch.q, 0, &ls.q_clipped, 0, q_dim)?;
        }
    }

    // 6. Relative-position bias states.
    if let Some(rb) = &blk.relative_bias {
        let rel_width = heads * d_rel;
        project(
            cuda,
            blas,
            mode,
            &rb.w,
            &mut ls.rel,
            &ls.q_normed,
            &mut scratch.bf16_act,
            &mut scratch.x_quant,
            &mut scratch.x_scale,
        )?;
        l2_clip_headwise(
            cuda,
            &mut ls.rel_clipped,
            &ls.rel,
            Some(&rb.clip_scale),
            d_rel,
            heads,
            heads,
            rel_l2_clip_threshold,
        )?;
        if blk.full && log_scaling_alpha != 0.0 && log_scaling_n_floor > 0 {
            log_scale_positions(
                cuda,
                &mut ls.rel,
                &ls.rel_clipped,
                rel_width,
                1,
                position,
                log_scaling_alpha,
                log_scaling_n_floor,
            )?;
        } else {
            copy_d2d(cuda, &ls.rel, 0, &ls.rel_clipped, 0, rel_width)?;
        }
    }

    // 7. Attention sink logits, KV store, and biased cached attention.
    if let Some(sink_w) = &blk.attn_sink {
        project(
            cuda,
            blas,
            mode,
            sink_w,
            &mut ls.sinks,
            &ls.q_normed,
            &mut scratch.bf16_act,
            &mut scratch.x_quant,
            &mut scratch.x_scale,
        )?;
    }
    drop(_p);

    let _p = PhaseScope::new(cuda, Phase::AttnHeads);
    let cache = &mut visit.kv;
    let cache_pos = position % cache.cache_len;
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
    match &mut cache.storage {
        DeviceKvStorage::F16 { k, v } => {
            store_kv_pairs_f16(cuda, k, v, &scratch.k, &scratch.v, cache_pos, kv_dim)?;
            attention_decode_mixed_biased(
                cuda,
                &scratch.q,
                &mut scratch.attn_out,
                &mut scratch.attn_splits,
                Some(k),
                Some(v),
                None,
                None,
                None,
                None,
                false,
                false,
                position,
                start,
                kv_dim,
                head_dim,
                heads,
                kv_heads,
                cache.cache_len,
                0,
                cache.ring,
                attn.scale,
                attn_logit_softcap,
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
            store_kv_pairs_q8_row_broadcast(
                cuda,
                k,
                k_scales,
                v,
                v_scales,
                &scratch.k,
                &scratch.v,
                cache_pos,
                kv_dim,
                *blocks_per_row,
            )?;
            attention_decode_mixed_biased(
                cuda,
                &scratch.q,
                &mut scratch.attn_out,
                &mut scratch.attn_splits,
                None,
                None,
                Some(k),
                Some(v),
                Some(k_scales),
                Some(v_scales),
                true,
                true,
                position,
                start,
                kv_dim,
                head_dim,
                heads,
                kv_heads,
                cache.cache_len,
                *blocks_per_row,
                cache.ring,
                attn.scale,
                attn_logit_softcap,
                extras,
            )?;
        }
    }
    drop(_p);

    // 8. Output sigmoid gate and O projection.
    let _p = PhaseScope::new(cuda, Phase::OProj);
    if let Some(gate_w) = &attn.gate {
        project(
            cuda,
            blas,
            mode,
            gate_w,
            &mut scratch.gate,
            &ls.q_normed,
            &mut scratch.bf16_act,
            &mut scratch.x_quant,
            &mut scratch.x_scale,
        )?;
        mul_sigmoid(cuda, &mut scratch.attn_out, &scratch.gate, q_dim)?;
    }
    project(
        cuda,
        blas,
        mode,
        &attn.wo,
        &mut scratch.proj,
        &scratch.attn_out,
        &mut scratch.bf16_act,
        &mut scratch.x_quant,
        &mut scratch.x_scale,
    )?;
    drop(_p);

    // 9. Post-attention conv and block-boundary residual update.
    if let Some(conv) = &blk.post_attn_conv {
        run_depthwise_conv(
            cuda,
            blas,
            mode,
            conv,
            &scratch.proj,
            &scratch.proj,
            &mut ls.conv_out,
            &mut visit.conv[2],
            &mut ls.dynamic_row,
            &mut scratch.bf16_act,
            &mut scratch.x_quant,
            &mut scratch.x_scale,
        )?;
        copy_d2d(cuda, &scratch.proj, 0, &ls.conv_out, 0, hidden)?;
    }
    let boundary = index.is_multiple_of(block_residual_layers.max(1));
    if boundary {
        if *block_count >= ls.max_rows {
            return Err(shape(
                "block_rows",
                format!("layer {index}: block-state stack overflow"),
            ));
        }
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

    // 10. MLP input block residual, optional message gate, FFN norm, FFN, post-FFN conv.
    let mlp_rows = *block_count + 1;
    block_residual_multi(
        cuda,
        if *block_count > 0 {
            Some(&ls.block_rows)
        } else {
            None
        },
        &ls.residual,
        &queries.ffn,
        &mut ls.block_outs,
        BLOCK_RESIDUAL_EPS,
        mlp_rows,
        1,
        1,
        hidden,
        hidden,
        hidden,
    )?;
    copy_d2d(cuda, &ls.mlp_input, 0, &ls.block_outs, 0, hidden)?;
    if has_messages {
        let ctrl = blk
            .controllers
            .as_ref()
            .ok_or_else(|| unsupported(format!("layer {index}: missing message controllers")))?;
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
            &mut ls.gate_out,
            &mut ls.mlp_normed,
            &mut scratch.bf16_act,
            &mut scratch.x_quant,
            &mut scratch.x_scale,
        )?;
    }

    let _p = PhaseScope::new(cuda, Phase::FfnNorm);
    rmsnorm(
        cuda,
        &mut ls.mlp_normed,
        &ls.mlp_input,
        &layer.ffn_norm,
        eps,
    )?;
    drop(_p);

    let _p = PhaseScope::new(cuda, Phase::Ffn);
    let mut ran_routed = false;
    match &mut layer.ffn {
        DeviceFfn::HostRouted(host) => {
            host.run(cuda, &ls.mlp_normed, &mut scratch.proj)?;
            ran_routed = true;
        }
        DeviceFfn::NativeRouted(native) => {
            native.run(cuda, blas, &ls.mlp_normed, &mut scratch.proj)?;
            ran_routed = true;
        }
        DeviceFfn::Dense(_) => {}
    }
    if !ran_routed {
        copy_d2d(cuda, &scratch.norm, 0, &ls.mlp_normed, 0, hidden)?;
        run_ffn(cuda, blas, scratch, layer, hidden, mode, None)?;
    }
    drop(_p);

    if let Some(conv) = &blk.post_ffn_conv {
        run_depthwise_conv(
            cuda,
            blas,
            mode,
            conv,
            &scratch.proj,
            &scratch.proj,
            &mut ls.conv_out,
            &mut visit.conv[3],
            &mut ls.dynamic_row,
            &mut scratch.bf16_act,
            &mut scratch.x_quant,
            &mut scratch.x_scale,
        )?;
        copy_d2d(cuda, &scratch.proj, 0, &ls.conv_out, 0, hidden)?;
    }

    copy_d2d(cuda, &scratch.x, 0, &ls.residual, 0, hidden)?;
    add_vectors_n(cuda, &mut scratch.x, &scratch.proj, hidden)?;
    Ok(())
}
