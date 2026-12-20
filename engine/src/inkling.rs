//! Single-pass Inkling-2-Mini forward.
//!
//! The decoder is a stack of layers whose attention and MLP inputs are block
//! attention residuals over the inputs of the block-boundary layers. The stack
//! is one token wide: each position's rows are computed from that position's
//! layer inputs, so only the attention caches and the four convolution states
//! per layer carry across tokens. Those, and every per-token buffer, belong to
//! the execution plan, keyed by `(layer, visit)`; the single-pass model uses
//! one visit.

use mantle_ops::{
    AttentionMask, CachedAttentionBatch, CachedAttentionGeometry, CachedAttentionInputs,
    DynamicConvStepGeometry,
    activations::softcap_vec,
    block_attention_residual_multi, cached_attention_heads_masked, cached_attention_masked,
    cached_attention_multi,
    elementwise::{add_into, mul_exact_sigmoid, tanh_gated_blend},
    l2_clip_headwise, log_scale_positions, rms_norm, rms0, scaled_l2_clip_headwise,
    short_conv_dynamic_step, short_conv_static_step,
};

use crate::forward::{
    MoeScratch, attention_min_window, embed_row, matvec, moe_block, moe_block_seq,
    moe_quant_scratch, moe_scratch_widths, quant_blocks_of,
};
use crate::generate::{
    self, Model as GenerateModel, SpeculateNext, SpeculateOracle, SpeculativeDraft, Speculator,
    accept_block,
};
use crate::kv::{AttnCache, KvDtype};
use crate::prefill::project_batch;
use crate::profile::{self, Phase};
use crate::runtime::{DepthwiseConv, Instance, Layer, LoadedVec, TapDrafterWeights, Weight};
use crate::tap_drafter::{TapDrafter, TapDrafterCheckpoint, VisitTaps, resolve_mtp_draft_tokens};
use mantle_kernels::parallel;
use rayon::prelude::*;

/// The block-attention residual's unweighted RMS epsilon, the class default
/// rather than the config's `rms_norm_eps`.
const BLOCK_RESIDUAL_EPS: f32 = 1e-6;

/// The attention and FFN input norms; every Inkling layer is single-stream.
fn single_norms(layer: &Layer) -> Result<(&LoadedVec, &LoadedVec), String> {
    layer
        .single_norms()
        .ok_or_else(|| format!("layer {}: {}", layer.index, crate::forward::STREAMS_REFUSED))
}

/// The final norm before the head.
fn output_norm(instance: &Instance) -> Result<&LoadedVec, String> {
    instance
        .head_input
        .norm()
        .ok_or_else(|| format!("output head: {}", crate::forward::STREAMS_REFUSED))
}

/// One layer's attention cache and four convolution states for one visit.
struct VisitState {
    cache: AttnCache,
    /// Key, value, post-attention and post-FFN convolution states, each
    /// `(kernel - 1) * channels`, oldest first.
    conv: [Vec<f32>; 4],
    /// Channel count for each of the four convolution slots (0 when absent).
    conv_channels: [usize; 4],
    /// Temporary `[pre_state | verify_batch_inputs]` history captured during
    /// `verify_tokens` so `rollback_verify(accepted)` restores any prefix
    /// bit-exactly.
    conv_trace: [Vec<f32>; 4],
    /// Populated key positions when adaptive loop skipping leaves this visit
    /// unpopulated for some tokens. Empty in normal (dense) execution.
    valid_pos: Vec<bool>,
}

/// Every per-token buffer, sized once from the model.
struct PlanScratch {
    /// The current layer input/output and the next one, swapped per layer.
    x: Vec<f32>,
    next: Vec<f32>,
    /// The layer input and the post-attention residual, kept across the layer.
    input: Vec<f32>,
    layer_input: Vec<f32>,
    residual: Vec<f32>,
    q_input: Vec<f32>,
    k_input: Vec<f32>,
    v_input: Vec<f32>,
    q_normed: Vec<f32>,
    k_normed: Vec<f32>,
    v_normed: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    q_clipped: Vec<f32>,
    k_clipped: Vec<f32>,
    rel: Vec<f32>,
    rel_clipped: Vec<f32>,
    sinks: Vec<f32>,
    attn_out: Vec<f32>,
    attn_hidden: Vec<f32>,
    gate: Vec<f32>,
    scores: Vec<f32>,
    conv_out: Vec<f32>,
    dynamic_row: Vec<f32>,
    /// The block-state stack rows for the current token, and where they are
    /// filled.
    block_rows: Vec<Vec<f32>>,
    block_count: usize,
    block_flat: Vec<f32>,
    block_normed: Vec<f32>,
    block_outs: [Vec<f32>; 4],
    /// The loop schedule: the hidden and block count at the loop start, the
    /// previous pass's appended rows and last hidden, and the four message
    /// queries' output.
    pre_hidden: Vec<f32>,
    pre_count: usize,
    previous_rows: Vec<Vec<f32>>,
    previous_count: usize,
    previous_hidden: Vec<f32>,
    message_out: Vec<f32>,
    gate_out: [Vec<f32>; 4],
    gate_hidden_norm: Vec<f32>,
    gate_message_norm: Vec<f32>,
    gate_concat: Vec<f32>,
    gate_rank: Vec<f32>,
    gate_forget: Vec<f32>,
    gate_gain: Vec<f32>,
    mlp_input: Vec<f32>,
    mlp_normed: Vec<f32>,
    logits: Vec<f32>,
    moe_logits: Vec<f32>,
    moe_indices: Vec<usize>,
    moe_weights: Vec<f32>,
    moe_out: Vec<f32>,
    moe_gate_up: Vec<f32>,
    moe_act: Vec<f32>,
    moe_expert_out: Vec<f32>,
    moe_up: Vec<f32>,
    moe_gate: Vec<f32>,
    quant_q16: Vec<i16>,
    quant_scales: Vec<f32>,
}

/// Per-generation state: one cache and conv set per layer and visit, plus the
/// per-token scratch. No weights are held here.
struct ExecutionPlan {
    states: Vec<Vec<VisitState>>,
    scratch: PlanScratch,
}

impl ExecutionPlan {
    fn new(instance: &Instance, passes: usize) -> Result<Self, String> {
        let hidden = instance.config.embedding_length;
        if hidden == 0 {
            return Err("model has no embedding width".into());
        }
        let loop_start = instance.config.loop_layer_start;
        let loop_end = instance.config.loop_layer_end;
        let states = instance
            .layers
            .iter()
            .enumerate()
            .map(|(index, layer)| {
                let visits = if index >= loop_start && index < loop_end {
                    passes.max(1)
                } else {
                    1
                };
                (0..visits)
                    .map(|_| VisitState {
                        cache: AttnCache::new(
                            KvDtype::F32,
                            layer.kv_stride(),
                            instance.max_context,
                        ),
                        conv: [
                            vec![0.0; layer.key_conv.as_ref().map_or(0, DepthwiseConv::state_len)],
                            vec![
                                0.0;
                                layer
                                    .value_conv
                                    .as_ref()
                                    .map_or(0, DepthwiseConv::state_len)
                            ],
                            vec![
                                0.0;
                                layer
                                    .post_attn_conv
                                    .as_ref()
                                    .map_or(0, DepthwiseConv::state_len)
                            ],
                            vec![
                                0.0;
                                layer
                                    .post_ffn_conv
                                    .as_ref()
                                    .map_or(0, DepthwiseConv::state_len)
                            ],
                        ],
                        conv_channels: [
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
                        ],
                        conv_trace: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
                        valid_pos: Vec::new(),
                    })
                    .collect()
            })
            .collect();

        let mut max_q = hidden;
        let mut max_kv = hidden;
        let mut max_heads = 1;
        let mut max_conv = hidden;
        let mut block = 1usize;
        let mut moe_experts = 1usize;
        let mut moe_top_k = 1usize;
        let mut moe_intermediate = 1usize;
        let mut moe_gate_up = 1usize;
        let mut quant_blocks = 0usize;
        let mut moe_quant_blocks = 0usize;
        let mut consider = |weight: Option<&Weight>| -> Result<(), String> {
            if let Some(weight) = weight {
                quant_blocks =
                    quant_blocks.max(quant_blocks_of(weight).map_err(|err| err.to_string())?);
            }
            Ok(())
        };
        for layer in &instance.layers {
            max_q = max_q.max(layer.head_count * layer.head_dim);
            max_kv = max_kv.max(layer.head_kv * layer.head_dim);
            max_heads = max_heads.max(layer.head_count);
            max_conv = max_conv.max(layer.head_kv * layer.head_dim);
            block = block.max(instance.config.block_residual_layers.max(1));
            for weight in [
                layer.wq.as_ref(),
                layer.wk.as_ref(),
                layer.wv.as_ref(),
                layer.wo.as_ref(),
                layer.attn_gate.as_ref(),
                layer.attn_sink.as_ref(),
                layer.relative_bias.as_ref().map(|bias| &bias.w),
                layer.ffn_up.as_ref(),
                layer.ffn_gate.as_ref(),
                layer.ffn_down.as_ref(),
            ]
            .into_iter()
            .flatten()
            {
                consider(Some(weight))?;
            }
            if let Some(moe) = &layer.moe {
                moe_experts = moe_experts.max(moe.experts.len());
                moe_top_k = moe_top_k.max(moe.top_k);
                let (intermediate, gate_up_len) = moe_scratch_widths(moe);
                moe_intermediate = moe_intermediate.max(intermediate);
                moe_gate_up = moe_gate_up.max(gate_up_len.max(1));
                moe_quant_blocks =
                    moe_quant_blocks.max(moe_quant_scratch(moe).map_err(|err| err.to_string())?.1);
            }
        }
        consider(Some(&instance.embeddings))?;
        consider(Some(&instance.output))?;
        quant_blocks = quant_blocks.max(moe_quant_blocks);
        // The block-attention residual supports at most eight rows.
        let block_layers = instance.config.block_residual_layers.max(1);
        let boundary_rows = instance
            .layers
            .iter()
            .enumerate()
            .filter(|(layer, _)| layer.is_multiple_of(block_layers))
            .count();
        if boundary_rows + 1 > 8 {
            return Err(format!(
                "block attention residual needs {} rows, at most 8 are supported",
                boundary_rows + 1
            ));
        }
        let max_heads_rel = max_heads * instance.config.d_rel.max(1);
        let scratch = PlanScratch {
            x: vec![0.0; hidden],
            next: vec![0.0; hidden],
            input: vec![0.0; hidden],
            layer_input: vec![0.0; hidden],
            residual: vec![0.0; hidden],
            q_input: vec![0.0; hidden],
            k_input: vec![0.0; hidden],
            v_input: vec![0.0; hidden],
            q_normed: vec![0.0; hidden],
            k_normed: vec![0.0; hidden],
            v_normed: vec![0.0; hidden],
            q: vec![0.0; max_q],
            k: vec![0.0; max_kv],
            v: vec![0.0; max_kv],
            q_clipped: vec![0.0; max_q],
            k_clipped: vec![0.0; max_kv],
            rel: vec![0.0; max_heads_rel],
            rel_clipped: vec![0.0; max_heads_rel],
            sinks: vec![0.0; max_heads],
            attn_out: vec![0.0; max_q],
            attn_hidden: vec![0.0; hidden],
            gate: vec![0.0; max_q],
            // One score row per head, so the attention split can hand every
            // worker its own; a buffer sized for one row would make the split
            // impossible above a short window.
            scores: vec![0.0; max_heads * instance.max_context.max(1)],
            conv_out: vec![0.0; max_conv.max(hidden)],
            dynamic_row: vec![0.0; max_conv],
            block_rows: vec![vec![0.0; hidden]; boundary_rows],
            block_count: 0,
            block_flat: vec![0.0; (boundary_rows + 1) * hidden],
            block_normed: vec![0.0; (boundary_rows + 1) * hidden],
            block_outs: [
                vec![0.0; hidden],
                vec![0.0; hidden],
                vec![0.0; hidden],
                vec![0.0; hidden],
            ],
            pre_hidden: vec![0.0; hidden],
            pre_count: 0,
            previous_rows: vec![vec![0.0; hidden]; boundary_rows.max(1)],
            previous_count: 0,
            previous_hidden: vec![0.0; hidden],
            message_out: vec![0.0; 4 * hidden],
            gate_out: [
                vec![0.0; hidden],
                vec![0.0; hidden],
                vec![0.0; hidden],
                vec![0.0; hidden],
            ],
            gate_hidden_norm: vec![0.0; hidden],
            gate_message_norm: vec![0.0; hidden],
            gate_concat: vec![0.0; 2 * hidden],
            gate_rank: vec![
                0.0;
                instance
                    .layers
                    .iter()
                    .find_map(|layer| {
                        layer
                            .controllers
                            .as_ref()
                            .map(|controllers| controllers.attn.down.rows())
                    })
                    .unwrap_or(1)
            ],
            gate_forget: vec![0.0; hidden],
            gate_gain: vec![0.0; hidden],
            mlp_input: vec![0.0; hidden],
            mlp_normed: vec![0.0; hidden],
            logits: vec![0.0; instance.config.vocab_size],
            moe_logits: vec![0.0; moe_experts],
            moe_indices: vec![0; moe_top_k],
            moe_weights: vec![0.0; moe_top_k],
            moe_out: vec![0.0; hidden],
            moe_gate_up: vec![0.0; moe_gate_up],
            moe_act: vec![0.0; moe_intermediate],
            moe_expert_out: vec![0.0; hidden],
            moe_up: vec![0.0; moe_intermediate],
            moe_gate: vec![0.0; moe_intermediate],
            quant_q16: vec![0; quant_blocks * 32],
            quant_scales: vec![0.0; quant_blocks],
        };
        Ok(Self { states, scratch })
    }

    fn reset(&mut self, instance: &Instance) {
        for (layer, visits) in instance.layers.iter().zip(&mut self.states) {
            for state in visits {
                state.cache = AttnCache::new(KvDtype::F32, layer.kv_stride(), instance.max_context);
                for (slot, len) in [
                    (
                        0,
                        layer.key_conv.as_ref().map_or(0, DepthwiseConv::state_len),
                    ),
                    (
                        1,
                        layer
                            .value_conv
                            .as_ref()
                            .map_or(0, DepthwiseConv::state_len),
                    ),
                    (
                        2,
                        layer
                            .post_attn_conv
                            .as_ref()
                            .map_or(0, DepthwiseConv::state_len),
                    ),
                    (
                        3,
                        layer
                            .post_ffn_conv
                            .as_ref()
                            .map_or(0, DepthwiseConv::state_len),
                    ),
                ] {
                    state.conv[slot].clear();
                    state.conv[slot].resize(len, 0.0);
                    state.conv_trace[slot].clear();
                }
                state.valid_pos.clear();
            }
        }
        self.scratch.block_count = 0;
    }
}

const MAX_INKLING_CHECKPOINTS: usize = 2;

struct InklingCheckpoint {
    position: usize,
    conv: Vec<Vec<[Vec<f32>; 4]>>,
    ring_kv: Vec<(usize, usize, AttnCache)>,
    valid_pos: Vec<Vec<Vec<bool>>>,
}

/// A block-attention decoder with one visit per layer.
pub struct InklingModel {
    instance: Instance,
    plan: ExecutionPlan,
    position: usize,
    passes: usize,
    taps: VisitTaps,
    verify_start: Option<usize>,
    verify_len: usize,
    checkpoints: Vec<InklingCheckpoint>,
}

/// One layer's input and output for the current token, in execution order.
// Read by the layer-diff test; the production path only fills the entries.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct LayerCapture {
    pub(crate) layer: usize,
    pub(crate) input: Vec<f32>,
    pub(crate) output: Vec<f32>,
}

impl InklingModel {
    pub fn new(instance: Instance, passes: usize) -> Result<Self, String> {
        if instance.config.arch != "inkling2_loop" {
            return Err(format!(
                "InklingModel needs the inkling2_loop architecture, got {}",
                instance.config.arch
            ));
        }
        if passes == 0 || passes > instance.config.loop_passes_max {
            return Err(format!(
                "loop passes {passes} outside 1..={}",
                instance.config.loop_passes_max
            ));
        }
        let plan = ExecutionPlan::new(&instance, passes)?;
        Ok(Self {
            instance,
            plan,
            position: 0,
            passes,
            taps: VisitTaps::default(),
            verify_start: None,
            verify_len: 0,
            checkpoints: Vec::new(),
        })
    }

    pub fn instance(&self) -> &Instance {
        &self.instance
    }

    pub fn position(&self) -> usize {
        self.position
    }

    pub fn max_context(&self) -> usize {
        self.instance.max_context
    }

    pub fn passes(&self) -> usize {
        self.passes
    }

    /// Total executed layer visits across pre-loop, looped passes, and post-loop.
    pub fn total_visits(&self) -> usize {
        let layers = self.instance.layers.len();
        let loop_start = self.instance.config.loop_layer_start.min(layers);
        let loop_end = self.instance.config.loop_layer_end.min(layers);
        let loop_layers = loop_end.saturating_sub(loop_start);
        layers + loop_layers * self.passes.saturating_sub(1)
    }

    /// Enables hidden-state tap capture for the given executed visit ids
    /// (`0..total_visits` = layer inputs, `total_visits` = post-`output_norm`).
    pub fn enable_taps(&mut self, visit_ids: &[usize], capacity: usize) -> Result<(), String> {
        let total = self.total_visits();
        let hidden = self.instance.config.embedding_length;
        self.taps.configure(visit_ids, total, hidden, capacity)
    }

    pub fn taps(&self) -> &VisitTaps {
        &self.taps
    }

    /// Gives the instance back, for changing weights and building a new model
    /// over it: scratch and other derived state are sized from the weights.
    pub fn into_instance(self) -> Instance {
        self.instance
    }

    /// Bytes of KV cache the execution plan holds once `context` positions are
    /// stored: one cache per layer per visit, so a looped layer counts once
    /// per pass.
    pub fn kv_cache_bytes(&self, context: usize) -> Option<usize> {
        self.plan
            .states
            .iter()
            .flatten()
            .try_fold(0usize, |total, state| {
                total.checked_add(state.cache.bytes_at(context)?)
            })
    }

    /// Lowers the context limit; never raises it. See
    /// [`crate::forward::Model::limit_context`].
    pub(crate) fn limit_context(&mut self, context: usize) {
        self.instance.max_context = self.instance.max_context.min(context.max(1));
    }

    pub fn checkpoint(&mut self) {
        let conv = self
            .plan
            .states
            .iter()
            .map(|visits| visits.iter().map(|v| v.conv.clone()).collect())
            .collect();
        let valid_pos = self
            .plan
            .states
            .iter()
            .map(|visits| visits.iter().map(|v| v.valid_pos.clone()).collect())
            .collect();
        let mut ring_kv = Vec::new();
        for (l, visits) in self.plan.states.iter().enumerate() {
            for (v, state) in visits.iter().enumerate() {
                if state.cache.cache_len() < self.instance.max_context {
                    ring_kv.push((l, v, state.cache.clone()));
                }
            }
        }
        let pos = self.position;
        self.checkpoints.retain(|c| c.position < pos);
        self.checkpoints.push(InklingCheckpoint {
            position: pos,
            conv,
            ring_kv,
            valid_pos,
        });
        while self.checkpoints.len() > MAX_INKLING_CHECKPOINTS {
            self.checkpoints.remove(0);
        }
    }

    fn restore_checkpoint(&mut self, idx: usize) -> usize {
        let ckpt = &self.checkpoints[idx];
        let pos = ckpt.position;
        for ((visits, saved), saved_valid) in self
            .plan
            .states
            .iter_mut()
            .zip(&ckpt.conv)
            .zip(&ckpt.valid_pos)
        {
            for ((state, conv), valid) in visits.iter_mut().zip(saved).zip(saved_valid) {
                for (dst, src) in state.conv.iter_mut().zip(conv) {
                    dst.copy_from_slice(src);
                }
                for trace in &mut state.conv_trace {
                    trace.clear();
                }
                state.valid_pos.clone_from(valid);
            }
        }
        for (l, v, cache) in &ckpt.ring_kv {
            self.plan.states[*l][*v].cache = cache.clone();
        }
        self.position = pos;
        self.verify_start = None;
        self.verify_len = 0;
        self.taps.reset_rows();
        self.plan.scratch.block_count = 0;
        self.checkpoints.truncate(idx + 1);
        pos
    }

    pub fn rewind_to(&mut self, pos: usize) -> Option<usize> {
        if pos > self.position {
            return None;
        }
        let idx = self.checkpoints.iter().rposition(|c| c.position <= pos)?;
        Some(self.restore_checkpoint(idx))
    }

    pub fn rewind(&mut self, pos: usize) -> bool {
        if pos > self.position {
            return false;
        }
        if let Some(idx) = self.checkpoints.iter().rposition(|c| c.position == pos) {
            self.restore_checkpoint(idx);
            return true;
        }
        false
    }

    /// Embeds `token` (with optional `embedding_norm`) into `scratch.x` and
    /// resets per-token state before running layers.
    fn begin_token(&mut self, token: usize) -> Result<usize, String> {
        if self.position >= self.instance.max_context {
            return Err(context_exceeded(self.position, self.instance.max_context));
        }
        let hidden = self.instance.config.embedding_length;
        {
            let scratch = &mut self.plan.scratch;
            embed_row(&self.instance.embeddings, token, &mut scratch.x[..hidden])
                .map_err(|err| err.to_string())?;
            if let Some(norm) = &self.instance.embedding_norm {
                rms_norm(
                    &mut scratch.next[..hidden],
                    &scratch.x[..hidden],
                    &norm.values,
                    self.instance.rms_epsilon,
                );
                std::mem::swap(&mut scratch.x, &mut scratch.next);
            }
            scratch.block_count = 0;
        }
        self.verify_start = None;
        self.verify_len = 0;
        self.taps.reset_rows();
        Ok(self.position)
    }

    /// Runs one token through the whole stack, optionally recording each
    /// layer's input and output for a layer-by-layer comparison.
    pub(crate) fn forward_captured(
        &mut self,
        token: usize,
        mut capture: Option<&mut Vec<LayerCapture>>,
    ) -> Result<Vec<f32>, String> {
        let _token = profile::scope(Phase::Token);
        let hidden = self.instance.config.embedding_length;
        let position = self.begin_token(token)?;
        let layers = self.instance.layers.len();
        let loop_start = self.instance.config.loop_layer_start.min(layers);
        let loop_end = self.instance.config.loop_layer_end.min(layers);
        let mut exec_visit = 0usize;

        // Pre-loop layers run once.
        for index in 0..loop_start {
            self.taps
                .record_row(exec_visit, 0, &self.plan.scratch.x[..hidden]);
            self.run_captured(index, 0, position, None, &mut capture)?;
            exec_visit += 1;
        }
        {
            let scratch = &mut self.plan.scratch;
            scratch.pre_hidden[..hidden].copy_from_slice(&scratch.x[..hidden]);
            scratch.pre_count = scratch.block_count;
            scratch.previous_count = 0;
        }
        // The first loop pass has no messages.
        for index in loop_start..loop_end {
            self.taps
                .record_row(exec_visit, 0, &self.plan.scratch.x[..hidden]);
            self.run_captured(index, 0, position, None, &mut capture)?;
            exec_visit += 1;
        }
        self.save_previous()?;
        // Each later pass restarts from the pre-loop state and takes the
        // previous pass's rows and last hidden as messages.
        for pass in 1..self.passes {
            {
                let scratch = &mut self.plan.scratch;
                scratch.x[..hidden].copy_from_slice(&scratch.pre_hidden[..hidden]);
                scratch.block_count = scratch.pre_count;
            }
            for index in loop_start..loop_end {
                self.taps
                    .record_row(exec_visit, 0, &self.plan.scratch.x[..hidden]);
                let messages = self.compute_messages(index - loop_start, hidden)?;
                self.run_captured(index, pass, position, Some(&messages), &mut capture)?;
                self.plan.scratch.message_out = messages;
                exec_visit += 1;
            }
            self.save_previous()?;
        }
        // Post-loop layers run once with the last pass's stack.
        for index in loop_end..layers {
            self.taps
                .record_row(exec_visit, 0, &self.plan.scratch.x[..hidden]);
            self.run_captured(index, 0, position, None, &mut capture)?;
            exec_visit += 1;
        }

        let logits = self.compute_head_logits(Some(exec_visit))?;
        self.position += 1;
        Ok(logits)
    }

    /// Runs the final block-attention residual, output norm, unembedding head,
    /// softcap, and vocab trim on the current `(block_rows, block_count, x)`.
    /// Does not modify `x`, `block_rows`, `block_count`, or `position`.
    fn compute_head_logits(&mut self, tap_visit: Option<usize>) -> Result<Vec<f32>, String> {
        let hidden = self.instance.config.embedding_length;
        let query = self
            .instance
            .attention_residual_output_query
            .as_ref()
            .ok_or("model has no final block-attention query")?;
        let instance = &self.instance;
        let scratch = &mut self.plan.scratch;
        let count = scratch.block_count;
        fill_flat(
            &mut scratch.block_flat,
            &scratch.block_rows,
            &scratch.x,
            count,
            hidden,
        );
        let rows = count + 1;
        block_residual_rows(
            &scratch.block_flat[..rows * hidden],
            &mut scratch.block_normed[..rows * hidden],
            &mut scratch.block_outs,
            rows,
            &[&query.values],
            hidden,
        )?;
        rms_norm(
            &mut scratch.mlp_normed[..hidden],
            &scratch.block_outs[0][..hidden],
            &output_norm(instance)?.values,
            instance.rms_epsilon,
        );
        if let Some(visit) = tap_visit {
            self.taps
                .record_row(visit, 0, &scratch.mlp_normed[..hidden]);
        }
        let vocab = instance.config.vocab_size;
        matvec(
            &mut scratch.logits[..vocab],
            &instance.output,
            &scratch.mlp_normed[..hidden],
            &mut scratch.quant_q16,
            &mut scratch.quant_scales,
        )
        .map_err(|err| err.to_string())?;
        let cap = instance.config.final_logit_softcap;
        if cap != 0.0 {
            softcap_vec(&mut scratch.logits[..vocab], cap);
        }
        let trim = instance.config.unpadded_vocab_size;
        let keep = if trim > 0 && trim < vocab {
            trim
        } else {
            vocab
        };
        Ok(scratch.logits[..keep].to_vec())
    }

    fn run_captured(
        &mut self,
        index: usize,
        visit: usize,
        position: usize,
        messages: Option<&[f32]>,
        capture: &mut Option<&mut Vec<LayerCapture>>,
    ) -> Result<(), String> {
        let hidden = self.instance.config.embedding_length;
        let input = {
            let scratch = &mut self.plan.scratch;
            scratch.input[..hidden].copy_from_slice(&scratch.x[..hidden]);
            scratch.input.clone()
        };
        self.run_layer(index, visit, position, messages)?;
        if let Some(capture) = capture.as_deref_mut() {
            let output = self.plan.scratch.x[..hidden].to_vec();
            capture.push(LayerCapture {
                layer: index,
                input,
                output,
            });
        }
        Ok(())
    }

    /// Saves the rows appended by the pass just run and its last hidden for
    /// the next pass's messages. The model skips the first appended row.
    fn save_previous(&mut self) -> Result<(), String> {
        let hidden = self.instance.config.embedding_length;
        let scratch = &mut self.plan.scratch;
        let start = scratch.pre_count + 1;
        let count = scratch.block_count.saturating_sub(start);
        if count > scratch.previous_rows.len() {
            return Err(format!(
                "previous-pass block rows {count} exceed {}",
                scratch.previous_rows.len()
            ));
        }
        for row in 0..count {
            scratch.previous_rows[row][..hidden]
                .copy_from_slice(&scratch.block_rows[start + row][..hidden]);
        }
        scratch.previous_count = count;
        scratch.previous_hidden[..hidden].copy_from_slice(&scratch.x[..hidden]);
        Ok(())
    }

    /// Runs the four cross-pass queries for one loop layer over the previous
    /// pass's rows and last hidden.
    fn compute_messages(&mut self, loop_idx: usize, hidden: usize) -> Result<Vec<f32>, String> {
        let queries = self
            .instance
            .message_queries
            .as_ref()
            .ok_or("model has no cross-pass message queries")?;
        if loop_idx * 4 * hidden + 4 * hidden > queries.values.len() {
            return Err(format!("loop layer {loop_idx} has no message queries"));
        }
        let scratch = &mut self.plan.scratch;
        let count = scratch.previous_count;
        let rows = count + 1;
        if rows > 8 {
            return Err(format!("message residual needs {rows} rows, at most 8"));
        }
        fill_flat(
            &mut scratch.block_flat,
            &scratch.previous_rows,
            &scratch.previous_hidden,
            count,
            hidden,
        );
        let base = loop_idx * 4 * hidden;
        let mut views: Vec<&[f32]> = Vec::with_capacity(4);
        for query in 0..4 {
            views.push(&queries.values[base + query * hidden..base + (query + 1) * hidden]);
        }
        block_residual_rows(
            &scratch.block_flat[..rows * hidden],
            &mut scratch.block_normed[..rows * hidden],
            &mut scratch.block_outs,
            rows,
            &views,
            hidden,
        )?;
        let mut out = std::mem::take(&mut scratch.message_out);
        for query in 0..4 {
            out[query * hidden..(query + 1) * hidden]
                .copy_from_slice(&scratch.block_outs[query][..hidden]);
        }
        Ok(out)
    }

    fn run_layer(
        &mut self,
        index: usize,
        visit: usize,
        position: usize,
        messages: Option<&[f32]>,
    ) -> Result<(), String> {
        let instance = &self.instance;
        let layer = &instance.layers[index];
        let hidden = instance.config.embedding_length;
        let head_dim = layer.head_dim;
        let heads = layer.head_count;
        let kv_heads = layer.head_kv;
        let q_dim = heads * head_dim;
        let kv_dim = kv_heads * head_dim;
        let full = layer.attn_type == "full_attention";
        let eps = instance.rms_epsilon;
        let config = &instance.config;

        if heads == 0 || kv_heads == 0 || head_dim == 0 {
            return Err(format!("layer {index}: zero attention geometry"));
        }
        if !heads.is_multiple_of(kv_heads) {
            return Err(format!(
                "layer {index}: query heads are not a multiple of kv heads"
            ));
        }

        let (states, scratch) = (&mut self.plan.states, &mut self.plan.scratch);
        let state = &mut states[index][visit];
        let ss = &mut *scratch;
        ss.layer_input[..hidden].copy_from_slice(&ss.input[..hidden]);

        // 1. Attention inputs.
        match layer.block_residual.as_ref() {
            Some(queries) => match &queries.attn {
                None => {
                    ss.q_input[..hidden].copy_from_slice(&ss.layer_input[..hidden]);
                    ss.k_input[..hidden].copy_from_slice(&ss.layer_input[..hidden]);
                    ss.v_input[..hidden].copy_from_slice(&ss.layer_input[..hidden]);
                }
                Some(attn) => {
                    let count = ss.block_count;
                    fill_flat(&mut ss.block_flat, &ss.block_rows, &ss.input, count, hidden);
                    let rows = count + 1;
                    let mut views: Vec<&[f32]> = Vec::with_capacity(queries.attn_rows);
                    for row in 0..queries.attn_rows {
                        views.push(&attn.values[row * hidden..(row + 1) * hidden]);
                    }
                    block_residual_rows(
                        &ss.block_flat[..rows * hidden],
                        &mut ss.block_normed[..rows * hidden],
                        &mut ss.block_outs,
                        rows,
                        &views,
                        hidden,
                    )?;
                    if queries.attn_rows == 1 {
                        ss.q_input[..hidden].copy_from_slice(&ss.block_outs[0][..hidden]);
                        ss.k_input[..hidden].copy_from_slice(&ss.block_outs[0][..hidden]);
                        ss.v_input[..hidden].copy_from_slice(&ss.block_outs[0][..hidden]);
                    } else {
                        ss.q_input[..hidden].copy_from_slice(&ss.block_outs[0][..hidden]);
                        ss.k_input[..hidden].copy_from_slice(&ss.block_outs[1][..hidden]);
                        ss.v_input[..hidden].copy_from_slice(&ss.block_outs[2][..hidden]);
                    }
                }
            },
            None => return Err(format!("layer {index}: missing block residual queries")),
        }

        // 1b. Message gates on the three attention inputs.
        if let Some(messages) = messages {
            let controllers = layer
                .controllers
                .as_ref()
                .ok_or_else(|| format!("layer {index}: missing message gates"))?;
            let h = hidden;
            for (slot, gate, input, message) in [
                (0usize, &controllers.attn, &ss.q_input, &messages[..h]),
                (1, &controllers.key, &ss.k_input, &messages[h..2 * h]),
                (2, &controllers.value, &ss.v_input, &messages[2 * h..3 * h]),
            ] {
                message_gate_into(
                    &mut ss.gate_out[slot][..h],
                    gate,
                    &input[..h],
                    message,
                    eps,
                    MessageGateScratch {
                        hidden_norm: &mut ss.gate_hidden_norm[..h],
                        message_norm: &mut ss.gate_message_norm[..h],
                        concat: &mut ss.gate_concat[..2 * h],
                        rank: &mut ss.gate_rank,
                        forget: &mut ss.gate_forget[..h],
                        gain: &mut ss.gate_gain[..h],
                        quant_q16: &mut ss.quant_q16,
                        quant_scales: &mut ss.quant_scales,
                    },
                )?;
            }
            ss.q_input[..h].copy_from_slice(&ss.gate_out[0][..h]);
            ss.k_input[..h].copy_from_slice(&ss.gate_out[1][..h]);
            ss.v_input[..h].copy_from_slice(&ss.gate_out[2][..h]);
        }

        // 2. Input norms.
        rms_norm(
            &mut ss.q_normed[..hidden],
            &ss.q_input[..hidden],
            &single_norms(layer)?.0.values,
            eps,
        );
        if full || messages.is_some() {
            let (k_weight, v_weight) = if full {
                (
                    &layer
                        .key_input_norm
                        .as_ref()
                        .ok_or_else(|| format!("layer {index}: missing key input norm"))?
                        .values,
                    &layer
                        .value_input_norm
                        .as_ref()
                        .ok_or_else(|| format!("layer {index}: missing value input norm"))?
                        .values,
                )
            } else {
                (
                    &single_norms(layer)?.0.values,
                    &single_norms(layer)?.0.values,
                )
            };
            rms_norm(
                &mut ss.k_normed[..hidden],
                &ss.k_input[..hidden],
                k_weight,
                eps,
            );
            rms_norm(
                &mut ss.v_normed[..hidden],
                &ss.v_input[..hidden],
                v_weight,
                eps,
            );
        } else {
            ss.k_normed[..hidden].copy_from_slice(&ss.q_normed[..hidden]);
            ss.v_normed[..hidden].copy_from_slice(&ss.q_normed[..hidden]);
        }

        // 3. Projections.
        let wq = layer
            .wq
            .as_ref()
            .ok_or_else(|| format!("layer {index}: missing wq"))?;
        let wk = layer
            .wk
            .as_ref()
            .ok_or_else(|| format!("layer {index}: missing wk"))?;
        let wv = layer
            .wv
            .as_ref()
            .ok_or_else(|| format!("layer {index}: missing wv"))?;
        let wo = layer
            .wo
            .as_ref()
            .ok_or_else(|| format!("layer {index}: missing wo"))?;
        matvec(
            &mut ss.q[..q_dim],
            wq,
            &ss.q_normed[..hidden],
            &mut ss.quant_q16,
            &mut ss.quant_scales,
        )
        .map_err(|err| err.to_string())?;
        matvec(
            &mut ss.k[..kv_dim],
            wk,
            &ss.k_normed[..hidden],
            &mut ss.quant_q16,
            &mut ss.quant_scales,
        )
        .map_err(|err| err.to_string())?;
        matvec(
            &mut ss.v[..kv_dim],
            wv,
            &ss.v_normed[..hidden],
            &mut ss.quant_q16,
            &mut ss.quant_scales,
        )
        .map_err(|err| err.to_string())?;

        // 4. Key and value convolutions, then their norms.
        depthwise_step_into(
            &mut ss.conv_out[..kv_dim],
            &ss.k[..kv_dim],
            DepthwiseStepInputs {
                dynamic_input: &ss.k_normed[..hidden],
                conv: &layer.key_conv,
                state: &mut state.conv[0],
                dynamic_row: &mut ss.dynamic_row,
                quant_q16: &mut ss.quant_q16,
                quant_scales: &mut ss.quant_scales,
            },
        )?;
        ss.k[..kv_dim].copy_from_slice(&ss.conv_out[..kv_dim]);
        l2_clip_headwise(
            &mut ss.k_clipped[..kv_dim],
            &ss.k[..kv_dim],
            head_dim,
            config.qk_l2_clip_threshold,
        )
        .map_err(|err| err.to_string())?;
        ss.k[..kv_dim].copy_from_slice(&ss.k_clipped[..kv_dim]);
        depthwise_step_into(
            &mut ss.conv_out[..kv_dim],
            &ss.v[..kv_dim],
            DepthwiseStepInputs {
                dynamic_input: &ss.v_normed[..hidden],
                conv: &layer.value_conv,
                state: &mut state.conv[1],
                dynamic_row: &mut ss.dynamic_row,
                quant_q16: &mut ss.quant_q16,
                quant_scales: &mut ss.quant_scales,
            },
        )?;
        ss.v[..kv_dim].copy_from_slice(&ss.conv_out[..kv_dim]);
        for head in 0..kv_heads {
            let range = head * head_dim..(head + 1) * head_dim;
            rms0(&mut ss.v_normed[range.clone()], &ss.v[range.clone()], eps);
            ss.v[range.clone()].copy_from_slice(&ss.v_normed[range]);
        }

        // 5. Query clip and the full-layer log scale.
        let q_scale = layer
            .q_l2_clip
            .as_ref()
            .ok_or_else(|| format!("layer {index}: missing query clip scale"))?;
        scaled_l2_clip_headwise(
            &mut ss.q_clipped[..q_dim],
            &ss.q[..q_dim],
            &q_scale.values,
            head_dim,
            config.qk_l2_clip_threshold,
        )
        .map_err(|err| err.to_string())?;
        if full {
            log_scale_positions(
                &mut ss.q[..q_dim],
                &ss.q_clipped[..q_dim],
                q_dim,
                &[position],
                config.log_scaling_alpha,
                config.log_scaling_n_floor,
            )
            .map_err(|err| err.to_string())?;
        } else {
            ss.q[..q_dim].copy_from_slice(&ss.q_clipped[..q_dim]);
        }

        // 6. Relative states.
        let bias = layer
            .relative_bias
            .as_ref()
            .ok_or_else(|| format!("layer {index}: missing relative bias"))?;
        let d_rel = config.d_rel;
        if d_rel == 0 {
            return Err(format!("layer {index}: zero relative width"));
        }
        matvec(
            &mut ss.rel[..heads * d_rel],
            &bias.w,
            &ss.q_normed[..hidden],
            &mut ss.quant_q16,
            &mut ss.quant_scales,
        )
        .map_err(|err| err.to_string())?;
        scaled_l2_clip_headwise(
            &mut ss.rel_clipped[..heads * d_rel],
            &ss.rel[..heads * d_rel],
            &bias.clip_scale.values,
            d_rel,
            config.rel_l2_clip_threshold,
        )
        .map_err(|err| err.to_string())?;
        if full {
            log_scale_positions(
                &mut ss.rel[..heads * d_rel],
                &ss.rel_clipped[..heads * d_rel],
                heads * d_rel,
                &[position],
                config.log_scaling_alpha,
                config.log_scaling_n_floor,
            )
            .map_err(|err| err.to_string())?;
        } else {
            ss.rel[..heads * d_rel].copy_from_slice(&ss.rel_clipped[..heads * d_rel]);
        }

        // 7. Sink and attention.
        let sink_weight = layer
            .attn_sink
            .as_ref()
            .ok_or_else(|| format!("layer {index}: missing attention sink"))?;
        matvec(
            &mut ss.sinks[..heads],
            sink_weight,
            &ss.q_normed[..hidden],
            &mut ss.quant_q16,
            &mut ss.quant_scales,
        )
        .map_err(|err| err.to_string())?;
        state.cache.ensure_pos(position);
        state
            .cache
            .store(position, &ss.k[..kv_dim], &ss.v[..kv_dim]);
        if !state.valid_pos.is_empty() {
            if state.valid_pos.len() <= position {
                state.valid_pos.resize(position + 1, false);
            }
            state.valid_pos[position] = true;
        }
        let key_valid = if state.valid_pos.is_empty() {
            None
        } else {
            Some(state.valid_pos.as_slice())
        };
        let k_all = state
            .cache
            .k_f32()
            .ok_or_else(|| format!("layer {index}: attention cache is not f32"))?;
        let v_all = state
            .cache
            .v_f32()
            .ok_or_else(|| format!("layer {index}: attention cache is not f32"))?;
        let stride = state.cache.kv_stride();
        let key_count = position + 1;
        let attn_timer = profile::scope(Phase::AttnHeads);
        cached_attention_pooled(
            &mut ss.attn_out[..q_dim],
            CachedAttentionInputs {
                query: &ss.q[..q_dim],
                keys: &k_all[..key_count * stride],
                values: &v_all[..key_count * stride],
                sinks: Some(&ss.sinks[..heads]),
                bias: Some((&ss.rel[..heads * d_rel], bias.proj.values.as_slice(), d_rel)),
            },
            &mut ss.scores,
            CachedAttentionGeometry {
                heads,
                kv_heads,
                head_dim,
                position,
                count: 1,
                mask: if full {
                    AttentionMask::Causal
                } else if layer.attn_window > 0 {
                    AttentionMask::CausalWindow(layer.attn_window)
                } else {
                    return Err(format!("layer {index}: sliding layer has no window"));
                },
                scaling: layer.attn_scale,
            },
            key_count,
            key_valid,
        )
        .map_err(|err| err.to_string())?;
        drop(attn_timer);

        // 8. Output gate and projection.
        let gate_weight = layer
            .attn_gate
            .as_ref()
            .ok_or_else(|| format!("layer {index}: missing attention gate"))?;
        matvec(
            &mut ss.gate[..q_dim],
            gate_weight,
            &ss.q_normed[..hidden],
            &mut ss.quant_q16,
            &mut ss.quant_scales,
        )
        .map_err(|err| err.to_string())?;
        mul_exact_sigmoid(&mut ss.attn_out[..q_dim], &ss.gate[..q_dim]);
        matvec(
            &mut ss.attn_hidden[..hidden],
            wo,
            &ss.attn_out[..q_dim],
            &mut ss.quant_q16,
            &mut ss.quant_scales,
        )
        .map_err(|err| err.to_string())?;

        // 9. Post-attention convolution and the residual rule.
        depthwise_step_into(
            &mut ss.conv_out[..hidden],
            &ss.attn_hidden[..hidden],
            DepthwiseStepInputs {
                dynamic_input: &ss.attn_hidden[..hidden],
                conv: &layer.post_attn_conv,
                state: &mut state.conv[2],
                dynamic_row: &mut ss.dynamic_row,
                quant_q16: &mut ss.quant_q16,
                quant_scales: &mut ss.quant_scales,
            },
        )?;
        ss.attn_hidden[..hidden].copy_from_slice(&ss.conv_out[..hidden]);
        let block_layers = config.block_residual_layers.max(1);
        let boundary = index.is_multiple_of(block_layers);
        if boundary {
            if ss.block_count >= ss.block_rows.len() {
                return Err(format!("layer {index}: block-state stack overflow"));
            }
            ss.block_rows[ss.block_count][..hidden].copy_from_slice(&ss.layer_input[..hidden]);
            ss.block_count += 1;
            ss.residual[..hidden].copy_from_slice(&ss.attn_hidden[..hidden]);
        } else {
            add_into(
                &mut ss.residual[..hidden],
                &ss.layer_input[..hidden],
                &ss.attn_hidden[..hidden],
            );
        }

        // 10. The MLP input residual, the routed block and its convolution.
        let queries = layer
            .block_residual
            .as_ref()
            .ok_or_else(|| format!("layer {index}: missing block residual queries"))?;
        let count = ss.block_count;
        fill_flat(
            &mut ss.block_flat,
            &ss.block_rows,
            &ss.residual,
            count,
            hidden,
        );
        let rows = count + 1;
        block_residual_rows(
            &ss.block_flat[..rows * hidden],
            &mut ss.block_normed[..rows * hidden],
            &mut ss.block_outs,
            rows,
            &[&queries.ffn.values],
            hidden,
        )?;
        ss.mlp_input[..hidden].copy_from_slice(&ss.block_outs[0][..hidden]);
        if let Some(messages) = messages {
            let controllers = layer
                .controllers
                .as_ref()
                .ok_or_else(|| format!("layer {index}: missing message gates"))?;
            message_gate_into(
                &mut ss.gate_out[3][..hidden],
                &controllers.mlp,
                &ss.mlp_input[..hidden],
                &messages[3 * hidden..4 * hidden],
                eps,
                MessageGateScratch {
                    hidden_norm: &mut ss.gate_hidden_norm[..hidden],
                    message_norm: &mut ss.gate_message_norm[..hidden],
                    concat: &mut ss.gate_concat[..2 * hidden],
                    rank: &mut ss.gate_rank,
                    forget: &mut ss.gate_forget[..hidden],
                    gain: &mut ss.gate_gain[..hidden],
                    quant_q16: &mut ss.quant_q16,
                    quant_scales: &mut ss.quant_scales,
                },
            )?;
            ss.mlp_input[..hidden].copy_from_slice(&ss.gate_out[3][..hidden]);
        }
        rms_norm(
            &mut ss.mlp_normed[..hidden],
            &ss.mlp_input[..hidden],
            &single_norms(layer)?.1.values,
            eps,
        );
        let block = layer
            .moe
            .as_ref()
            .ok_or_else(|| format!("layer {index}: no routed block"))?;
        let (intermediate, gate_up_len) = moe_scratch_widths(block);
        let experts = block.experts.len();
        let top_k = block.top_k;
        if ss.moe_logits.len() < experts
            || ss.moe_indices.len() < top_k
            || ss.moe_weights.len() < top_k
            || ss.moe_act.len() < intermediate
            || ss.moe_up.len() < intermediate
            || ss.moe_gate.len() < intermediate
            || ss.moe_gate_up.len() < gate_up_len
            || ss.moe_out.len() < hidden
            || ss.moe_expert_out.len() < hidden
        {
            return Err(format!("layer {index}: MoE scratch is undersized"));
        }
        let routed_timer = profile::scope(Phase::Ffn);
        let mut moe_scratch = MoeScratch {
            logits: &mut ss.moe_logits[..experts],
            indices: &mut ss.moe_indices[..top_k],
            weights: &mut ss.moe_weights[..top_k],
            out: &mut ss.moe_out[..hidden],
            gate_up: &mut ss.moe_gate_up[..gate_up_len.max(1)],
            act: &mut ss.moe_act[..intermediate],
            expert_out: &mut ss.moe_expert_out[..hidden],
            up: &mut ss.moe_up[..intermediate],
            gate: &mut ss.moe_gate[..intermediate],
        };
        moe_block(
            block,
            hidden,
            &ss.mlp_normed[..hidden],
            &mut ss.quant_q16,
            &mut ss.quant_scales,
            &mut moe_scratch,
        )
        .map_err(|err| err.to_string())?;
        drop(routed_timer);
        depthwise_step_into(
            &mut ss.conv_out[..hidden],
            &ss.moe_out[..hidden],
            DepthwiseStepInputs {
                dynamic_input: &ss.moe_out[..hidden],
                conv: &layer.post_ffn_conv,
                state: &mut state.conv[3],
                dynamic_row: &mut ss.dynamic_row,
                quant_q16: &mut ss.quant_q16,
                quant_scales: &mut ss.quant_scales,
            },
        )?;
        add_into(
            &mut ss.next[..hidden],
            &ss.residual[..hidden],
            &ss.conv_out[..hidden],
        );
        std::mem::swap(&mut ss.x, &mut ss.next);
        Ok(())
    }
}

struct MessageGateScratch<'a> {
    hidden_norm: &'a mut [f32],
    message_norm: &'a mut [f32],
    concat: &'a mut [f32],
    rank: &'a mut [f32],
    forget: &'a mut [f32],
    gain: &'a mut [f32],
    quant_q16: &'a mut [i16],
    quant_scales: &'a mut [f32],
}

/// `(1 - tanh(forget)) * hidden + tanh(gain) * message`, with both inputs
/// unweighted-RMS normalised before the rank projection.
fn message_gate_into(
    out: &mut [f32],
    gate: &crate::runtime::MessageGate,
    hidden: &[f32],
    message: &[f32],
    eps: f32,
    scratch: MessageGateScratch<'_>,
) -> Result<(), String> {
    let width = hidden.len();
    let rank = gate.down.rows();
    if out.len() < width
        || message.len() < width
        || scratch.hidden_norm.len() < width
        || scratch.message_norm.len() < width
        || scratch.concat.len() < 2 * width
        || scratch.rank.len() < rank
        || scratch.forget.len() < width
        || scratch.gain.len() < width
    {
        return Err("message gate scratch is undersized".into());
    }
    rms0(&mut scratch.hidden_norm[..width], hidden, eps);
    rms0(&mut scratch.message_norm[..width], message, eps);
    scratch.concat[..width].copy_from_slice(&scratch.hidden_norm[..width]);
    scratch.concat[width..2 * width].copy_from_slice(&scratch.message_norm[..width]);
    matvec(
        &mut scratch.rank[..rank],
        &gate.down,
        &scratch.concat[..2 * width],
        scratch.quant_q16,
        scratch.quant_scales,
    )
    .map_err(|err| err.to_string())?;
    matvec(
        &mut scratch.forget[..width],
        &gate.forget,
        &scratch.rank[..rank],
        scratch.quant_q16,
        scratch.quant_scales,
    )
    .map_err(|err| err.to_string())?;
    matvec(
        &mut scratch.gain[..width],
        &gate.gain,
        &scratch.rank[..rank],
        scratch.quant_q16,
        scratch.quant_scales,
    )
    .map_err(|err| err.to_string())?;
    tanh_gated_blend(
        &mut out[..width],
        hidden,
        message,
        &scratch.forget[..width],
        &scratch.gain[..width],
    );
    Ok(())
}

/// One decode attention step, split across the pool when the score row is long
/// enough to pay for the dispatch.
///
/// Every worker gets a whole number of key/value groups and its own score row,
/// the split [`crate::forward::run_attention`] uses for the dense decoders.
/// `scores` holds one `key_count`-long row per head; a sliding layer only fills
/// the window's worth of it, so the rows are an upper bound rather than the
/// work.
fn cached_attention_pooled(
    out: &mut [f32],
    inputs: CachedAttentionInputs<'_>,
    scores: &mut [f32],
    geometry: CachedAttentionGeometry,
    key_count: usize,
    key_valid: Option<&[bool]>,
) -> Result<(), String> {
    let heads = geometry.heads;
    let per_group = heads.checked_div(geometry.kv_heads).unwrap_or(0);
    let width = heads * geometry.head_dim;
    if per_group > 0 && key_count >= attention_min_window() && out.len() >= width {
        let workers = rayon::current_num_threads().max(1);
        let chunk = per_group * geometry.kv_heads.div_ceil(workers);
        if chunk < heads && scores.len() >= heads * key_count {
            parallel::init();
            return out[..width]
                .par_chunks_mut(chunk * geometry.head_dim)
                .zip(scores[..heads * key_count].par_chunks_mut(chunk * key_count))
                .enumerate()
                .try_for_each(|(index, (out, scores))| {
                    let first = index * chunk;
                    let count = out.len() / geometry.head_dim;
                    cached_attention_heads_masked(
                        out,
                        inputs,
                        scores,
                        geometry,
                        first..first + count,
                        key_valid,
                    )
                });
        }
    }
    cached_attention_masked(out, inputs, scores, geometry, key_valid)
}

/// Fills the block-state rows plus `partial` into the flat stack.
fn fill_flat(
    flat: &mut [f32],
    block_rows: &[Vec<f32>],
    partial: &[f32],
    count: usize,
    hidden: usize,
) {
    for row in 0..count {
        flat[row * hidden..(row + 1) * hidden].copy_from_slice(&block_rows[row][..hidden]);
    }
    flat[count * hidden..(count + 1) * hidden].copy_from_slice(&partial[..hidden]);
}

fn block_residual_rows(
    flat: &[f32],
    normed: &mut [f32],
    outs: &mut [Vec<f32>; 4],
    rows: usize,
    queries: &[&[f32]],
    hidden: usize,
) -> Result<(), String> {
    let mut views: Vec<&mut [f32]> = outs[..queries.len()]
        .iter_mut()
        .map(|out| &mut out[..hidden])
        .collect();
    block_attention_residual_multi(flat, rows, queries, BLOCK_RESIDUAL_EPS, normed, &mut views)
        .map_err(|err| err.to_string())
}

/// One depthwise convolution step over `channels`, with the state carried in
/// the plan.
struct DepthwiseStepInputs<'a> {
    dynamic_input: &'a [f32],
    conv: &'a Option<DepthwiseConv>,
    state: &'a mut [f32],
    dynamic_row: &'a mut [f32],
    quant_q16: &'a mut [i16],
    quant_scales: &'a mut [f32],
}

fn depthwise_step_into(
    dst: &mut [f32],
    x: &[f32],
    inputs: DepthwiseStepInputs<'_>,
) -> Result<(), String> {
    let DepthwiseStepInputs {
        dynamic_input,
        conv,
        state,
        dynamic_row,
        quant_q16,
        quant_scales,
    } = inputs;
    let Some(conv) = conv else {
        dst.copy_from_slice(&x[..dst.len()]);
        return Ok(());
    };
    let channels = conv.channels();
    if channels != x.len() || dst.len() != channels {
        return Err(format!(
            "depthwise convolution has {channels} channels for {} values",
            x.len()
        ));
    }
    match conv {
        DepthwiseConv::Static(kernel) => {
            short_conv_static_step(dst, x, &kernel.data, state, channels, kernel.cols)
        }
        DepthwiseConv::Dynamic(dynamic) => {
            let width = dynamic.heads * dynamic.kernel;
            if dynamic_row.len() < width {
                return Err("dynamic convolution scratch is undersized".into());
            }
            matvec(
                &mut dynamic_row[..width],
                &dynamic.weight_proj,
                dynamic_input,
                quant_q16,
                quant_scales,
            )
            .map_err(|err| err.to_string())?;
            short_conv_dynamic_step(
                dst,
                x,
                &dynamic.static_w,
                &dynamic_row[..width],
                state,
                DynamicConvStepGeometry {
                    heads: dynamic.heads,
                    head_dim: dynamic.head_dim,
                    kernel: dynamic.kernel,
                },
            )
        }
    }
    .map_err(|err| err.to_string())
}

pub const PREFILL_CHUNK: usize = 64;

/// The previous pass's block rows and last hidden for a prefill chunk.
struct PreviousPass<'a> {
    rows: &'a [Vec<f32>],
    hidden: &'a [f32],
    count: usize,
}

impl InklingModel {
    /// Runs a prompt chunk layer-major, returning the last position's logits
    /// (and populating hidden taps for every position when enabled).
    pub fn prefill_chunk_step(&mut self, ids: &[i32]) -> Result<Vec<f32>, String> {
        self.prefill_chunk(ids, None)
    }

    /// Runs a speculative verification batch layer-major, snapshotting every
    /// visit's convolution state so [`Self::rollback_verify`] can rewind to
    /// any accepted prefix `0..=ids.len()`, and returns logits for every row.
    pub fn verify_tokens(&mut self, ids: &[i32]) -> Result<Vec<Vec<f32>>, String> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let start = self.position;
        if start + ids.len() > self.instance.max_context {
            return Err(format!(
                "inkling verify: position {} exceeds max_context {}",
                start + ids.len(),
                self.instance.max_context
            ));
        }
        for visits in &mut self.plan.states {
            for state in visits {
                for slot in 0..4 {
                    state.conv_trace[slot].clear();
                    if !state.conv[slot].is_empty() {
                        state.conv_trace[slot].reserve(
                            state.conv[slot].len() + ids.len() * state.conv_channels[slot],
                        );
                        state.conv_trace[slot].extend_from_slice(&state.conv[slot]);
                    }
                }
            }
        }
        let rows = self.prefill_chunk_inner(ids, true, true, None)?;
        self.verify_start = Some(start);
        self.verify_len = ids.len();
        Ok(rows)
    }

    /// Rewinds position and all 48x4 convolution states to `start + accepted`
    /// after [`Self::verify_tokens`]. Keeps the trace active for further
    /// truncation (e.g. when a stop token ends an accepted speculative block
    /// early) until the next forward, prefill, checkpoint restore, or reset.
    pub fn rollback_verify(&mut self, accepted: usize) -> Result<(), String> {
        let Some(start) = self.verify_start else {
            return Err("inkling rollback_verify called without an active verify batch".into());
        };
        let total = self.verify_len;
        if accepted > total {
            return Err(format!(
                "inkling rollback_verify: accepted {accepted} exceeds batch length {total}"
            ));
        }
        self.position = start + accepted;
        self.verify_len = accepted;
        if accepted == total {
            return Ok(());
        }
        for visits in &mut self.plan.states {
            for state in visits {
                if state.valid_pos.len() > self.position {
                    state.valid_pos.truncate(self.position);
                }
                for slot in 0..4 {
                    let len = state.conv[slot].len();
                    if len == 0 {
                        continue;
                    }
                    let ch = state.conv_channels[slot];
                    let off = accepted * ch;
                    if off + len > state.conv_trace[slot].len() {
                        return Err(format!(
                            "inkling rollback_verify: conv trace slot {slot} undersized ({} < {})",
                            state.conv_trace[slot].len(),
                            off + len
                        ));
                    }
                    state.conv[slot].copy_from_slice(&state.conv_trace[slot][off..off + len]);
                }
            }
        }
        Ok(())
    }

    /// Truncates the most recent verify batch to absolute position `pos`.
    pub fn truncate_verify(&mut self, pos: usize) -> Result<(), String> {
        let Some(start) = self.verify_start else {
            return Err("inkling truncate_verify called without an active verify batch".into());
        };
        if pos < start || pos > start + self.verify_len {
            return Err(format!(
                "inkling truncate_verify: pos {pos} outside active verify range {start}..={}",
                start + self.verify_len
            ));
        }
        self.rollback_verify(pos - start)
    }

    /// Runs a prompt chunk layer-major, returning the last position's logits.
    ///
    /// Every position goes through the same layer function as the token path,
    /// in layer order, with the caches and convolution states carried across
    /// positions and chunks. The block-state stack is one row per boundary
    /// layer, each covering the chunk's positions.
    fn prefill_chunk(
        &mut self,
        ids: &[i32],
        capture: Option<&mut Vec<Vec<f32>>>,
    ) -> Result<Vec<f32>, String> {
        self.verify_start = None;
        self.verify_len = 0;
        let mut rows = self.prefill_chunk_inner(ids, false, false, capture)?;
        Ok(rows.pop().unwrap_or_default())
    }

    fn prefill_chunk_inner(
        &mut self,
        ids: &[i32],
        all_logits: bool,
        record_conv_trace: bool,
        mut capture: Option<&mut Vec<Vec<f32>>>,
    ) -> Result<Vec<Vec<f32>>, String> {
        let hidden = self.instance.config.embedding_length;
        let n = ids.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let start = self.position;
        let max = self.instance.max_context;
        if n > max.saturating_sub(start) {
            return Err(format!(
                "context length exceeded: prompt of {n} at position {start} reaches {} > {max}",
                start.saturating_add(n)
            ));
        }
        self.taps.ensure_capacity(n);
        self.taps.reset_rows();
        let layers = self.instance.layers.len();
        let loop_start = self.instance.config.loop_layer_start.min(layers);
        let loop_end = self.instance.config.loop_layer_end.min(layers);
        let eps = self.instance.rms_epsilon;
        let vocab = self.instance.config.vocab_size;

        let mut x_seq = vec![0.0f32; n * hidden];
        for (position, &id) in ids.iter().enumerate() {
            if id < 0 || id as usize >= vocab {
                return Err(format!("token {id} is outside the vocabulary"));
            }
            let mut row = vec![0.0f32; hidden];
            embed_row(&self.instance.embeddings, id as usize, &mut row)
                .map_err(|err| err.to_string())?;
            if let Some(norm) = &self.instance.embedding_norm {
                let mut normed = vec![0.0f32; hidden];
                rms_norm(&mut normed, &row, &norm.values, eps);
                row = normed;
            }
            x_seq[position * hidden..(position + 1) * hidden].copy_from_slice(&row);
        }

        let stack_rows = self.plan.scratch.block_rows.len();
        let mut stack: Vec<Vec<f32>> = vec![vec![0.0f32; n * hidden]; stack_rows];
        let mut stack_count = 0usize;
        let mut exec_visit = 0usize;

        for index in 0..loop_start {
            self.taps.record_batch(exec_visit, n, &x_seq);
            self.prefill_layer(
                index,
                0,
                start,
                &mut stack,
                &mut stack_count,
                &mut x_seq,
                None,
                record_conv_trace,
            )?;
            if let Some(capture) = capture.as_deref_mut() {
                capture.push(x_seq.to_vec());
            }
            exec_visit += 1;
        }
        let pre_hidden = x_seq.clone();
        let pre_count = stack_count;
        for index in loop_start..loop_end {
            self.taps.record_batch(exec_visit, n, &x_seq);
            self.prefill_layer(
                index,
                0,
                start,
                &mut stack,
                &mut stack_count,
                &mut x_seq,
                None,
                record_conv_trace,
            )?;
            if let Some(capture) = capture.as_deref_mut() {
                capture.push(x_seq.to_vec());
            }
            exec_visit += 1;
        }
        let mut previous_rows = extract_rows(&stack, pre_count + 1, stack_count, n, hidden);
        let mut previous_hidden = x_seq.clone();
        for pass in 1..self.passes {
            x_seq.copy_from_slice(&pre_hidden);
            stack_count = pre_count;
            for index in loop_start..loop_end {
                self.taps.record_batch(exec_visit, n, &x_seq);
                let count = previous_rows.len();
                self.prefill_layer(
                    index,
                    pass,
                    start,
                    &mut stack,
                    &mut stack_count,
                    &mut x_seq,
                    Some(PreviousPass {
                        rows: &previous_rows,
                        hidden: &previous_hidden,
                        count,
                    }),
                    record_conv_trace,
                )?;
                if let Some(capture) = capture.as_deref_mut() {
                    capture.push(x_seq.to_vec());
                }
                exec_visit += 1;
            }
            previous_rows = extract_rows(&stack, pre_count + 1, stack_count, n, hidden);
            previous_hidden.copy_from_slice(&x_seq);
        }
        for index in loop_end..layers {
            self.taps.record_batch(exec_visit, n, &x_seq);
            self.prefill_layer(
                index,
                0,
                start,
                &mut stack,
                &mut stack_count,
                &mut x_seq,
                None,
                record_conv_trace,
            )?;
            if let Some(capture) = capture.as_deref_mut() {
                capture.push(x_seq.to_vec());
            }
            exec_visit += 1;
        }

        let query = self
            .instance
            .attention_residual_output_query
            .as_ref()
            .ok_or("model has no final block-attention query")?;
        let want_final_tap = self.taps.wants(exec_visit);
        let first_norm_pos = if all_logits || want_final_tap {
            0
        } else {
            n - 1
        };
        let trim = self.instance.config.unpadded_vocab_size;
        let keep = if trim > 0 && trim < vocab {
            trim
        } else {
            vocab
        };
        let mut out_rows = Vec::with_capacity(if all_logits { n } else { 1 });
        for position in first_norm_pos..n {
            let scratch = &mut self.plan.scratch;
            for row in 0..stack_count {
                scratch.block_flat[row * hidden..(row + 1) * hidden]
                    .copy_from_slice(&stack[row][position * hidden..(position + 1) * hidden]);
            }
            scratch.block_flat[stack_count * hidden..(stack_count + 1) * hidden]
                .copy_from_slice(&x_seq[position * hidden..(position + 1) * hidden]);
            let rows = stack_count + 1;
            block_residual_rows(
                &scratch.block_flat[..rows * hidden],
                &mut scratch.block_normed[..rows * hidden],
                &mut scratch.block_outs,
                rows,
                &[&query.values],
                hidden,
            )?;
            rms_norm(
                &mut scratch.mlp_normed[..hidden],
                &scratch.block_outs[0][..hidden],
                &output_norm(&self.instance)?.values,
                eps,
            );
            if want_final_tap {
                self.taps
                    .record_row(exec_visit, position, &scratch.mlp_normed[..hidden]);
            }
            if all_logits || position + 1 == n {
                matvec(
                    &mut scratch.logits[..vocab],
                    &self.instance.output,
                    &scratch.mlp_normed[..hidden],
                    &mut scratch.quant_q16,
                    &mut scratch.quant_scales,
                )
                .map_err(|err| err.to_string())?;
                let cap = self.instance.config.final_logit_softcap;
                if cap != 0.0 {
                    softcap_vec(&mut scratch.logits[..vocab], cap);
                }
                out_rows.push(scratch.logits[..keep].to_vec());
            }
        }
        self.position = start + n;
        Ok(out_rows)
    }

    /// Runs one layer over every position of the chunk. The dense projections,
    /// the attention and the routed expert block run once for the whole chunk;
    /// the stateful convolutions stay per position, stepped in order, which is
    /// why the position loop is split around the routed block.
    #[allow(clippy::too_many_arguments)]
    fn prefill_layer(
        &mut self,
        index: usize,
        visit: usize,
        position0: usize,
        stack: &mut [Vec<f32>],
        stack_count: &mut usize,
        x_seq: &mut [f32],
        previous: Option<PreviousPass<'_>>,
        record_conv_trace: bool,
    ) -> Result<(), String> {
        let instance = &self.instance;
        let layer = &instance.layers[index];
        let hidden = instance.config.embedding_length;
        let head_dim = layer.head_dim;
        let heads = layer.head_count;
        let kv_heads = layer.head_kv;
        let q_dim = heads * head_dim;
        let kv_dim = kv_heads * head_dim;
        let full = layer.attn_type == "full_attention";
        let eps = instance.rms_epsilon;
        let config = &instance.config;
        let n = x_seq.len() / hidden;
        if n == 0 {
            return Ok(());
        }
        if heads == 0 || kv_heads == 0 || head_dim == 0 {
            return Err(format!("layer {index}: zero attention geometry"));
        }
        if !heads.is_multiple_of(kv_heads) {
            return Err(format!(
                "layer {index}: query heads are not a multiple of kv heads"
            ));
        }
        let boundary = index.is_multiple_of(config.block_residual_layers.max(1));
        let loop_start = config.loop_layer_start;
        let d_rel = config.d_rel;
        if d_rel == 0 {
            return Err(format!("layer {index}: zero relative width"));
        }
        let (states, scratch) = (&mut self.plan.states, &mut self.plan.scratch);
        let state = &mut states[index][visit];
        let ss = &mut *scratch;

        let mut q_in = vec![0.0f32; n * hidden];
        let mut k_in = vec![0.0f32; n * hidden];
        let mut v_in = vec![0.0f32; n * hidden];
        let mut q_normed = vec![0.0f32; n * hidden];
        let mut k_normed = vec![0.0f32; n * hidden];
        let mut v_normed = vec![0.0f32; n * hidden];
        let mut messages_seq = vec![0.0f32; n * 4 * hidden];

        // 1. Block-residual attention inputs, optional messages and gates, and
        // the input norms, one position at a time.
        for position in 0..n {
            let range = position * hidden..(position + 1) * hidden;
            match layer.block_residual.as_ref() {
                Some(queries) => match &queries.attn {
                    None => {
                        q_in[range.clone()].copy_from_slice(&x_seq[range.clone()]);
                        k_in[range.clone()].copy_from_slice(&x_seq[range.clone()]);
                        v_in[range.clone()].copy_from_slice(&x_seq[range.clone()]);
                    }
                    Some(attn) => {
                        for row in 0..*stack_count {
                            ss.block_rows[row][..hidden]
                                .copy_from_slice(&stack[row][range.clone()]);
                        }
                        fill_flat(
                            &mut ss.block_flat,
                            &ss.block_rows[..*stack_count],
                            &x_seq[range.clone()],
                            *stack_count,
                            hidden,
                        );
                        let rows = *stack_count + 1;
                        let mut views: Vec<&[f32]> = Vec::with_capacity(queries.attn_rows);
                        for row in 0..queries.attn_rows {
                            views.push(&attn.values[row * hidden..(row + 1) * hidden]);
                        }
                        block_residual_rows(
                            &ss.block_flat[..rows * hidden],
                            &mut ss.block_normed[..rows * hidden],
                            &mut ss.block_outs,
                            rows,
                            &views,
                            hidden,
                        )?;
                        q_in[range.clone()].copy_from_slice(&ss.block_outs[0][..hidden]);
                        let source = if queries.attn_rows == 1 { 0 } else { 1 };
                        k_in[range.clone()].copy_from_slice(&ss.block_outs[source][..hidden]);
                        let source = if queries.attn_rows == 1 { 0 } else { 2 };
                        v_in[range.clone()].copy_from_slice(&ss.block_outs[source][..hidden]);
                    }
                },
                None => return Err(format!("layer {index}: missing block residual queries")),
            }

            if let Some(previous) = previous.as_ref() {
                // The messages are the four cross-pass queries over the
                // previous pass's rows and last hidden at this position.
                for row in 0..previous.count {
                    ss.previous_rows[row][..hidden]
                        .copy_from_slice(&previous.rows[row][range.clone()]);
                }
                ss.previous_count = previous.count;
                ss.previous_hidden[..hidden].copy_from_slice(&previous.hidden[range.clone()]);
                let rows = previous.count + 1;
                fill_flat(
                    &mut ss.block_flat,
                    &ss.previous_rows[..previous.count],
                    &ss.previous_hidden,
                    previous.count,
                    hidden,
                );
                let queries = instance
                    .message_queries
                    .as_ref()
                    .ok_or("model has no cross-pass message queries")?;
                let base = (index - loop_start) * 4 * hidden;
                let mut views: Vec<&[f32]> = Vec::with_capacity(4);
                for query in 0..4 {
                    views.push(&queries.values[base + query * hidden..base + (query + 1) * hidden]);
                }
                block_residual_rows(
                    &ss.block_flat[..rows * hidden],
                    &mut ss.block_normed[..rows * hidden],
                    &mut ss.block_outs,
                    rows,
                    &views,
                    hidden,
                )?;
                for query in 0..4 {
                    messages_seq[position * 4 * hidden + query * hidden
                        ..position * 4 * hidden + (query + 1) * hidden]
                        .copy_from_slice(&ss.block_outs[query][..hidden]);
                }
                let controllers = layer
                    .controllers
                    .as_ref()
                    .ok_or_else(|| format!("layer {index}: missing message gates"))?;
                let base = position * 4 * hidden;
                for (slot, gate, input, message) in [
                    (
                        0usize,
                        &controllers.attn,
                        &mut q_in,
                        &messages_seq[base..base + hidden],
                    ),
                    (
                        1,
                        &controllers.key,
                        &mut k_in,
                        &messages_seq[base + hidden..base + 2 * hidden],
                    ),
                    (
                        2,
                        &controllers.value,
                        &mut v_in,
                        &messages_seq[base + 2 * hidden..base + 3 * hidden],
                    ),
                ] {
                    message_gate_into(
                        &mut ss.gate_out[slot][..hidden],
                        gate,
                        &input[range.clone()],
                        message,
                        eps,
                        MessageGateScratch {
                            hidden_norm: &mut ss.gate_hidden_norm[..hidden],
                            message_norm: &mut ss.gate_message_norm[..hidden],
                            concat: &mut ss.gate_concat[..2 * hidden],
                            rank: &mut ss.gate_rank,
                            forget: &mut ss.gate_forget[..hidden],
                            gain: &mut ss.gate_gain[..hidden],
                            quant_q16: &mut ss.quant_q16,
                            quant_scales: &mut ss.quant_scales,
                        },
                    )?;
                    input[range.clone()].copy_from_slice(&ss.gate_out[slot][..hidden]);
                }
            }

            rms_norm(
                &mut q_normed[range.clone()],
                &q_in[range.clone()],
                &single_norms(layer)?.0.values,
                eps,
            );
            if full || previous.is_some() {
                let (k_weight, v_weight) = if full {
                    (
                        &layer
                            .key_input_norm
                            .as_ref()
                            .ok_or_else(|| format!("layer {index}: missing key input norm"))?
                            .values,
                        &layer
                            .value_input_norm
                            .as_ref()
                            .ok_or_else(|| format!("layer {index}: missing value input norm"))?
                            .values,
                    )
                } else {
                    (
                        &single_norms(layer)?.0.values,
                        &single_norms(layer)?.0.values,
                    )
                };
                rms_norm(
                    &mut k_normed[range.clone()],
                    &k_in[range.clone()],
                    k_weight,
                    eps,
                );
                rms_norm(
                    &mut v_normed[range.clone()],
                    &v_in[range.clone()],
                    v_weight,
                    eps,
                );
            } else {
                k_normed[range.clone()].copy_from_slice(&q_normed[range.clone()]);
                v_normed[range.clone()].copy_from_slice(&q_normed[range.clone()]);
            }
        }

        // 2. Dense projections for the whole chunk.
        let wq = layer
            .wq
            .as_ref()
            .ok_or_else(|| format!("layer {index}: missing wq"))?;
        let wk = layer
            .wk
            .as_ref()
            .ok_or_else(|| format!("layer {index}: missing wk"))?;
        let wv = layer
            .wv
            .as_ref()
            .ok_or_else(|| format!("layer {index}: missing wv"))?;
        let wo = layer
            .wo
            .as_ref()
            .ok_or_else(|| format!("layer {index}: missing wo"))?;
        let mut q_all = vec![0.0f32; n * q_dim];
        let mut k_all = vec![0.0f32; n * kv_dim];
        let mut v_all = vec![0.0f32; n * kv_dim];
        project_batch(
            &mut q_all,
            wq,
            &q_normed,
            n,
            &mut ss.quant_q16,
            &mut ss.quant_scales,
        )
        .map_err(|err| err.to_string())
        .map_err(|err| err.to_string())?;
        project_batch(
            &mut k_all,
            wk,
            &k_normed,
            n,
            &mut ss.quant_q16,
            &mut ss.quant_scales,
        )
        .map_err(|err| err.to_string())
        .map_err(|err| err.to_string())?;
        project_batch(
            &mut v_all,
            wv,
            &v_normed,
            n,
            &mut ss.quant_q16,
            &mut ss.quant_scales,
        )
        .map_err(|err| err.to_string())
        .map_err(|err| err.to_string())?;
        let bias = layer
            .relative_bias
            .as_ref()
            .ok_or_else(|| format!("layer {index}: missing relative bias"))?;
        let mut rel_all = vec![0.0f32; n * heads * d_rel];
        project_batch(
            &mut rel_all,
            &bias.w,
            &q_normed,
            n,
            &mut ss.quant_q16,
            &mut ss.quant_scales,
        )
        .map_err(|err| err.to_string())
        .map_err(|err| err.to_string())?;
        let sink_weight = layer
            .attn_sink
            .as_ref()
            .ok_or_else(|| format!("layer {index}: missing attention sink"))?;
        let mut sink_all = vec![0.0f32; n * heads];
        project_batch(
            &mut sink_all,
            sink_weight,
            &q_normed,
            n,
            &mut ss.quant_q16,
            &mut ss.quant_scales,
        )
        .map_err(|err| err.to_string())
        .map_err(|err| err.to_string())?;
        let gate_weight = layer
            .attn_gate
            .as_ref()
            .ok_or_else(|| format!("layer {index}: missing attention gate"))?;
        let mut gate_all = vec![0.0f32; n * q_dim];
        project_batch(
            &mut gate_all,
            gate_weight,
            &q_normed,
            n,
            &mut ss.quant_q16,
            &mut ss.quant_scales,
        )
        .map_err(|err| err.to_string())
        .map_err(|err| err.to_string())?;

        // 3. Per-position convolutions, clips, log scales and cache stores.
        let q_scale = layer
            .q_l2_clip
            .as_ref()
            .ok_or_else(|| format!("layer {index}: missing query clip scale"))?;
        for position in 0..n {
            let absolute = position0 + position;
            let k_range = position * kv_dim..(position + 1) * kv_dim;
            ss.k[..kv_dim].copy_from_slice(&k_all[k_range.clone()]);
            if record_conv_trace && !state.conv[0].is_empty() {
                state.conv_trace[0].extend_from_slice(&ss.k[..kv_dim]);
            }
            depthwise_step_into(
                &mut ss.conv_out[..kv_dim],
                &ss.k[..kv_dim],
                DepthwiseStepInputs {
                    dynamic_input: &k_normed[position * hidden..(position + 1) * hidden],
                    conv: &layer.key_conv,
                    state: &mut state.conv[0],
                    dynamic_row: &mut ss.dynamic_row,
                    quant_q16: &mut ss.quant_q16,
                    quant_scales: &mut ss.quant_scales,
                },
            )?;
            ss.k[..kv_dim].copy_from_slice(&ss.conv_out[..kv_dim]);
            l2_clip_headwise(
                &mut ss.k_clipped[..kv_dim],
                &ss.k[..kv_dim],
                head_dim,
                config.qk_l2_clip_threshold,
            )
            .map_err(|err| err.to_string())?;
            k_all[k_range].copy_from_slice(&ss.k_clipped[..kv_dim]);

            ss.v[..kv_dim].copy_from_slice(&v_all[position * kv_dim..(position + 1) * kv_dim]);
            if record_conv_trace && !state.conv[1].is_empty() {
                state.conv_trace[1].extend_from_slice(&ss.v[..kv_dim]);
            }
            depthwise_step_into(
                &mut ss.conv_out[..kv_dim],
                &ss.v[..kv_dim],
                DepthwiseStepInputs {
                    dynamic_input: &v_normed[position * hidden..(position + 1) * hidden],
                    conv: &layer.value_conv,
                    state: &mut state.conv[1],
                    dynamic_row: &mut ss.dynamic_row,
                    quant_q16: &mut ss.quant_q16,
                    quant_scales: &mut ss.quant_scales,
                },
            )?;
            ss.v[..kv_dim].copy_from_slice(&ss.conv_out[..kv_dim]);
            for head in 0..kv_heads {
                let head_range = head * head_dim..(head + 1) * head_dim;
                rms0(
                    &mut ss.v_normed[head_range.clone()],
                    &ss.v[head_range.clone()],
                    eps,
                );
                ss.v[head_range.clone()].copy_from_slice(&ss.v_normed[head_range]);
            }
            v_all[position * kv_dim..(position + 1) * kv_dim].copy_from_slice(&ss.v[..kv_dim]);

            ss.q[..q_dim].copy_from_slice(&q_all[position * q_dim..(position + 1) * q_dim]);
            scaled_l2_clip_headwise(
                &mut ss.q_clipped[..q_dim],
                &ss.q[..q_dim],
                &q_scale.values,
                head_dim,
                config.qk_l2_clip_threshold,
            )
            .map_err(|err| err.to_string())?;
            if full {
                log_scale_positions(
                    &mut q_all[position * q_dim..(position + 1) * q_dim],
                    &ss.q_clipped[..q_dim],
                    q_dim,
                    &[absolute],
                    config.log_scaling_alpha,
                    config.log_scaling_n_floor,
                )
                .map_err(|err| err.to_string())?;
            } else {
                q_all[position * q_dim..(position + 1) * q_dim]
                    .copy_from_slice(&ss.q_clipped[..q_dim]);
            }

            ss.rel[..heads * d_rel].copy_from_slice(
                &rel_all[position * heads * d_rel..(position + 1) * heads * d_rel],
            );
            scaled_l2_clip_headwise(
                &mut ss.rel_clipped[..heads * d_rel],
                &ss.rel[..heads * d_rel],
                &bias.clip_scale.values,
                d_rel,
                config.rel_l2_clip_threshold,
            )
            .map_err(|err| err.to_string())?;
            if full {
                log_scale_positions(
                    &mut rel_all[position * heads * d_rel..(position + 1) * heads * d_rel],
                    &ss.rel_clipped[..heads * d_rel],
                    heads * d_rel,
                    &[absolute],
                    config.log_scaling_alpha,
                    config.log_scaling_n_floor,
                )
                .map_err(|err| err.to_string())?;
            } else {
                rel_all[position * heads * d_rel..(position + 1) * heads * d_rel]
                    .copy_from_slice(&ss.rel_clipped[..heads * d_rel]);
            }

            state.cache.ensure_pos(absolute);
            state.cache.store(
                absolute,
                &k_all[position * kv_dim..(position + 1) * kv_dim],
                &v_all[position * kv_dim..(position + 1) * kv_dim],
            );
            if !state.valid_pos.is_empty() {
                if state.valid_pos.len() <= absolute {
                    state.valid_pos.resize(absolute + 1, false);
                }
                state.valid_pos[absolute] = true;
            }
        }

        // 4. One attention call for the whole chunk.
        let key_count = position0 + n;
        let stride = state.cache.kv_stride();
        let k_cache = state
            .cache
            .k_f32()
            .ok_or_else(|| format!("layer {index}: attention cache is not f32"))?;
        let v_cache = state
            .cache
            .v_f32()
            .ok_or_else(|| format!("layer {index}: attention cache is not f32"))?;
        let mask = if full {
            AttentionMask::Causal
        } else if layer.attn_window > 0 {
            AttentionMask::CausalWindow(layer.attn_window)
        } else {
            return Err(format!("layer {index}: sliding layer has no window"));
        };
        let mut attn_out = vec![0.0f32; n * q_dim];
        if state.valid_pos.is_empty() {
            cached_attention_multi(
                &mut attn_out,
                CachedAttentionBatch {
                    queries: &q_all,
                    keys: &k_cache[..key_count * stride],
                    values: &v_cache[..key_count * stride],
                    sinks: Some(&sink_all),
                    bias: Some((&rel_all, bias.proj.values.as_slice(), d_rel)),
                },
                &mut ss.scores[..key_count],
                CachedAttentionGeometry {
                    heads,
                    kv_heads,
                    head_dim,
                    position: position0,
                    count: n,
                    mask,
                    scaling: layer.attn_scale,
                },
            )
            .map_err(|err| err.to_string())?;
        } else {
            let key_valid = Some(state.valid_pos.as_slice());
            for query in 0..n {
                let abs_pos = position0 + query;
                let sink_begin = query * heads;
                let rel_begin = query * heads * d_rel;
                cached_attention_masked(
                    &mut attn_out[query * q_dim..(query + 1) * q_dim],
                    CachedAttentionInputs {
                        query: &q_all[query * q_dim..(query + 1) * q_dim],
                        keys: &k_cache[..(abs_pos + 1) * stride],
                        values: &v_cache[..(abs_pos + 1) * stride],
                        sinks: Some(&sink_all[sink_begin..sink_begin + heads]),
                        bias: Some((
                            &rel_all[rel_begin..rel_begin + heads * d_rel],
                            bias.proj.values.as_slice(),
                            d_rel,
                        )),
                    },
                    &mut ss.scores[..abs_pos + 1],
                    CachedAttentionGeometry {
                        heads,
                        kv_heads,
                        head_dim,
                        position: abs_pos,
                        count: 1,
                        mask,
                        scaling: layer.attn_scale,
                    },
                    key_valid,
                )
                .map_err(|err| err.to_string())?;
            }
        }
        mul_exact_sigmoid(&mut attn_out[..n * q_dim], &gate_all[..n * q_dim]);
        let mut attn_hidden = vec![0.0f32; n * hidden];
        project_batch(
            &mut attn_hidden,
            wo,
            &attn_out,
            n,
            &mut ss.quant_q16,
            &mut ss.quant_scales,
        )
        .map_err(|err| err.to_string())
        .map_err(|err| err.to_string())?;

        // 5. Post-attention convolution, the residual and block stack, the
        // block residual and the FFN input, one position at a time. The post-FFN
        // convolution carries state across positions, so it cannot join this
        // stage; the routed block between them is run once for the whole chunk
        // so each active expert's weights are decoded once per group rather
        // than once per token.
        let block = layer
            .moe
            .as_ref()
            .ok_or_else(|| format!("layer {index}: no routed block"))?;
        let mut mlp_seq = vec![0.0f32; n * hidden];
        let mut residual_seq = vec![0.0f32; n * hidden];
        for position in 0..n {
            let range = position * hidden..(position + 1) * hidden;
            ss.attn_hidden[..hidden].copy_from_slice(&attn_hidden[range.clone()]);
            if record_conv_trace && !state.conv[2].is_empty() {
                state.conv_trace[2].extend_from_slice(&ss.attn_hidden[..hidden]);
            }
            depthwise_step_into(
                &mut ss.conv_out[..hidden],
                &ss.attn_hidden[..hidden],
                DepthwiseStepInputs {
                    dynamic_input: &ss.attn_hidden[..hidden],
                    conv: &layer.post_attn_conv,
                    state: &mut state.conv[2],
                    dynamic_row: &mut ss.dynamic_row,
                    quant_q16: &mut ss.quant_q16,
                    quant_scales: &mut ss.quant_scales,
                },
            )?;
            let residual = if boundary {
                stack[*stack_count][range.clone()].copy_from_slice(&x_seq[range.clone()]);
                ss.conv_out[..hidden].to_vec()
            } else {
                let mut residual = x_seq[range.clone()].to_vec();
                for (value, attn) in residual.iter_mut().zip(&ss.conv_out[..hidden]) {
                    *value += attn;
                }
                residual
            };
            ss.residual[..hidden].copy_from_slice(&residual);
            // A boundary layer has already written its input row; the MLP
            // residual includes it, as the per-token path's block count does.
            let mut base_rows = *stack_count;
            if boundary {
                base_rows += 1;
            }
            for row in 0..base_rows {
                ss.block_flat[row * hidden..(row + 1) * hidden]
                    .copy_from_slice(&stack[row][range.clone()]);
            }
            ss.block_flat[base_rows * hidden..(base_rows + 1) * hidden]
                .copy_from_slice(&ss.residual[..hidden]);
            let rows = base_rows + 1;
            let queries = layer
                .block_residual
                .as_ref()
                .ok_or_else(|| format!("layer {index}: missing block residual queries"))?;
            block_residual_rows(
                &ss.block_flat[..rows * hidden],
                &mut ss.block_normed[..rows * hidden],
                &mut ss.block_outs,
                rows,
                &[&queries.ffn.values],
                hidden,
            )?;
            ss.mlp_input[..hidden].copy_from_slice(&ss.block_outs[0][..hidden]);
            if previous.is_some() {
                let controllers = layer
                    .controllers
                    .as_ref()
                    .ok_or_else(|| format!("layer {index}: missing message gates"))?;
                let base = position * 4 * hidden + 3 * hidden;
                message_gate_into(
                    &mut ss.gate_out[3][..hidden],
                    &controllers.mlp,
                    &ss.mlp_input[..hidden],
                    &messages_seq[base..base + hidden],
                    eps,
                    MessageGateScratch {
                        hidden_norm: &mut ss.gate_hidden_norm[..hidden],
                        message_norm: &mut ss.gate_message_norm[..hidden],
                        concat: &mut ss.gate_concat[..2 * hidden],
                        rank: &mut ss.gate_rank,
                        forget: &mut ss.gate_forget[..hidden],
                        gain: &mut ss.gate_gain[..hidden],
                        quant_q16: &mut ss.quant_q16,
                        quant_scales: &mut ss.quant_scales,
                    },
                )?;
                ss.mlp_input[..hidden].copy_from_slice(&ss.gate_out[3][..hidden]);
            }
            rms_norm(
                &mut ss.mlp_normed[..hidden],
                &ss.mlp_input[..hidden],
                &single_norms(layer)?.1.values,
                eps,
            );
            mlp_seq[range.clone()].copy_from_slice(&ss.mlp_normed[..hidden]);
            residual_seq[range].copy_from_slice(&residual[..hidden]);
        }

        // 6. The routed block for the whole chunk, then each position's
        // post-FFN convolution and residual in order.
        let mut moe_seq = vec![0.0f32; n * hidden];
        moe_block_seq(block, hidden, &mlp_seq, &mut moe_seq).map_err(|err| err.to_string())?;
        for position in 0..n {
            let range = position * hidden..(position + 1) * hidden;
            if record_conv_trace && !state.conv[3].is_empty() {
                state.conv_trace[3].extend_from_slice(&moe_seq[range.clone()]);
            }
            depthwise_step_into(
                &mut ss.conv_out[..hidden],
                &moe_seq[range.clone()],
                DepthwiseStepInputs {
                    dynamic_input: &moe_seq[range.clone()],
                    conv: &layer.post_ffn_conv,
                    state: &mut state.conv[3],
                    dynamic_row: &mut ss.dynamic_row,
                    quant_q16: &mut ss.quant_q16,
                    quant_scales: &mut ss.quant_scales,
                },
            )?;
            add_into(
                &mut x_seq[range.start..range.start + hidden],
                &residual_seq[range],
                &ss.conv_out[..hidden],
            );
        }
        if boundary {
            *stack_count += 1;
        }
        Ok(())
    }

    /// Prefills in explicit chunks, for exercising the cache across chunks.
    #[cfg(test)]
    pub(crate) fn prefill_with_chunk(
        &mut self,
        ids: &[i32],
        chunk: usize,
    ) -> Result<Vec<f32>, String> {
        let mut logits = Vec::new();
        for chunk_ids in ids.chunks(chunk.max(1)) {
            logits = self.prefill_chunk(chunk_ids, None)?;
        }
        Ok(logits)
    }
}

/// Copies rows `from..to` of a chunk-sized stack out of the layer-major
/// buffers.
fn extract_rows(
    stack: &[Vec<f32>],
    from: usize,
    to: usize,
    positions: usize,
    hidden: usize,
) -> Vec<Vec<f32>> {
    if from >= to {
        return Vec::new();
    }
    stack[from..to]
        .iter()
        .map(|row| row[..positions * hidden].to_vec())
        .collect()
}

/// The shared decoder's wording, so a caller maps the refusal the same way
/// (`ApiError::from_engine_error` keys on "context length exceeded").
fn context_exceeded(pos: usize, max: usize) -> String {
    format!("context length exceeded: {pos} >= {max}")
}

/// Per-pass diagnostic measurements captured during a full multi-pass token step.
///
/// The model's KV caches, conv states, and final `exit_logits.last()` are
/// bit-identical to [`generate::Model::forward_token`].
pub struct PassDiagnostics {
    /// True early-exit logits for each pass `0..passes` (running post-loop
    /// layers + output norm + lm_head on that pass's loop output, restoring
    /// post-loop conv states between intermediate probes).
    pub exit_logits: Vec<Vec<f32>>,
    /// Direct logit-lens logits for each pass `0..passes` (applying the final
    /// block-attention query + output norm + lm_head directly to the loop
    /// output without running post-loop layers).
    pub direct_lens_logits: Vec<Vec<f32>>,
    /// Relative L2 delta `||h_p - h_{p-1}|| / ||h_p||` at end of loop
    /// (`p = 0` compares against `pre_hidden`).
    pub rel_l2_prev: Vec<f32>,
    /// Raw L2 delta `||h_p - h_{p-1}||` at end of loop.
    pub l2_prev: Vec<f32>,
    /// Cosine similarity `cos(h_p, h_{p-1})` at end of loop.
    pub cos_prev: Vec<f32>,
    /// Relative L2 delta of the output-query pooled block residual across passes
    /// (`p = 0` compares against pre-loop pooled residual).
    pub pooled_rel_l2_prev: Vec<f32>,
    /// Cosine similarity of the output-query pooled block residual across passes.
    pub pooled_cos_prev: Vec<f32>,
    /// Cross-pass attention message-gate relative delta `||gate(x, msg) - x|| / ||x||`
    /// at the first loop layer before pass `p` (`0.0` for pass 0).
    pub msg_gate_delta: Vec<f32>,
    /// Wall-clock timings in microseconds for pre-loop, each loop pass,
    /// post-loop, and the output head.
    pub pre_us: f64,
    pub pass_us: Vec<f64>,
    pub post_us: f64,
    pub head_us: f64,
}

/// How skipped loop visits' KV cache and convolution states are handled when a
/// token early-exits before `model.passes()`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvSkipPolicy {
    /// Copy the KV row at `position` and shift only the current token's conv
    /// input from the last executed visit into each skipped visit.
    CopyForwardShift,
    /// Copy the KV row at `position` and the full conv state from the last
    /// executed visit into each skipped visit.
    CopyForwardFull,
    /// Leave skipped visits unpopulated, mask skipped positions out (`-inf`) in
    /// attention, and leave skipped visits' conv states frozen.
    MaskedSkip,
    /// Leave skipped visits unpopulated (zero KV, unmasked) and conv frozen.
    UnmaskedSkip,
}

/// Per-token early-exit criterion evaluated after each loop pass.
#[derive(Clone, Copy, Debug)]
pub enum AdaptiveExitRule {
    /// Always run a fixed pass count in `1..=passes`.
    Fixed(usize),
    /// Exit after pass 1 if `rel_l2(h_p1, pre_hidden) <= p1_max`, and after
    /// pass 2 if `rel_l2(h_p2, h_p1) <= p2_max` (non-positive disables exit).
    ResidualRelL2 { p1_max: f32, p2_max: f32 },
    /// Exit after pass 1 if `cos(h_p1, pre_hidden) >= p1_min`, and after
    /// pass 2 if `cos(h_p2, h_p1) >= p2_min` (`> 1.0` disables exit).
    ResidualCosine { p1_min: f32, p2_min: f32 },
    /// Exit after pass 1 if pooled block-residual relative delta `<= p1_max`,
    /// and after pass 2 if `<= p2_max`.
    PooledRelL2 { p1_max: f32, p2_max: f32 },
    /// Probe the first loop layer's cross-pass attention message gate before
    /// starting pass `p + 1`; exit early if `||gate(x, msg) - x|| / ||x|| <= max`.
    MsgGateDelta { p1_max: f32, p2_max: f32 },
    /// Exit early when the direct logit-lens top-1 minus top-2 margin reaches
    /// the threshold (`<= 0.0` disables exit at that pass).
    DirectLogitMargin { p1_min: f32, p2_min: f32 },
    /// Exit after pass 2 when pass 1 and pass 2 direct logit-lens argmaxes agree
    /// and pass 2 margin `>= p2_min` (optional pass-1 margin exit if `p1_min > 0`).
    DirectLogitAgree { p1_min: f32, p2_min: f32 },
    /// Speculative true post-loop exit: after pass 1 (when `p1_min > 0`) and/or
    /// pass 2 (when `p2_min > 0`), snapshot post-loop conv states, run post-loop
    /// layers + lm_head, and exit immediately with those logits if
    /// `top1 - top2 >= min_margin`; otherwise restore post-loop state and run
    /// the remaining loop passes.
    PostLoopMargin { p1_min: f32, p2_min: f32 },
}

/// Result of one [`InklingModel::forward_token_adaptive`] step.
pub struct AdaptiveStepResult {
    pub logits: Vec<f32>,
    pub executed_passes: usize,
    pub signal_p1: f32,
    pub signal_p2: f32,
}

/// Pass-count histogram collected across adaptive loop decode steps.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AdaptiveLoopStats {
    pub steps: usize,
    pub total_passes: usize,
    pub by_pass: [usize; 4],
}

impl AdaptiveLoopStats {
    pub fn record(&mut self, executed_passes: usize) {
        self.steps += 1;
        self.total_passes += executed_passes;
        let idx = executed_passes.clamp(1, 4) - 1;
        self.by_pass[idx] += 1;
    }

    pub fn avg_passes(&self) -> f64 {
        if self.steps == 0 {
            0.0
        } else {
            self.total_passes as f64 / self.steps as f64
        }
    }

    pub fn format_summary(&self) -> String {
        if self.steps == 0 {
            return "no adaptive decode steps".to_string();
        }
        let s = self.steps as f64;
        format!(
            "avg {:.2} passes ({} steps; p1 {:.1}%, p2 {:.1}%, p3 {:.1}%)",
            self.avg_passes(),
            self.steps,
            100.0 * self.by_pass[0] as f64 / s,
            100.0 * self.by_pass[1] as f64 / s,
            100.0 * self.by_pass[2] as f64 / s,
        )
    }
}

impl KvSkipPolicy {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "masked" | "masked-skip" => Ok(Self::MaskedSkip),
            "copy-shift" | "copy-forward-shift" => Ok(Self::CopyForwardShift),
            "copy-full" | "copy-forward-full" => Ok(Self::CopyForwardFull),
            "unmasked" | "unmasked-skip" => Ok(Self::UnmaskedSkip),
            other => Err(format!(
                "unknown loop KV policy '{other}' (expected masked, copy-shift, copy-full, or unmasked)"
            )),
        }
    }
}

impl AdaptiveExitRule {
    /// Parses `<rule>:<p1>[,<p2>]` (or `fixed:<n>`).
    pub fn parse(raw: &str) -> Result<Self, String> {
        let Some((name, vals)) = raw.trim().split_once(':') else {
            return Err(format!(
                "invalid --loop-exit '{raw}' (expected <rule>:<p1>[,<p2>])"
            ));
        };
        let key = name.trim().to_ascii_lowercase();
        if key == "fixed" {
            let n = vals
                .trim()
                .parse::<usize>()
                .map_err(|_| format!("invalid pass count in --loop-exit '{raw}'"))?;
            if n == 0 {
                return Err("loop exit fixed pass count must be >= 1".to_string());
            }
            return Ok(Self::Fixed(n));
        }
        let parse_f32 = |s: &str| {
            s.trim()
                .parse::<f32>()
                .map_err(|_| format!("invalid threshold '{s}' in --loop-exit '{raw}'"))
        };
        let (p1, p2) = match vals.split_once(',') {
            Some((a, b)) => (parse_f32(a)?, parse_f32(b)?),
            None => {
                let v = parse_f32(vals)?;
                (v, v)
            }
        };
        match key.as_str() {
            "rel-l2" | "residual-rel-l2" => Ok(Self::ResidualRelL2 {
                p1_max: p1,
                p2_max: p2,
            }),
            "cos" | "cosine" | "residual-cos" => Ok(Self::ResidualCosine {
                p1_min: p1,
                p2_min: p2,
            }),
            "pooled-l2" | "pooled-rel-l2" => Ok(Self::PooledRelL2 {
                p1_max: p1,
                p2_max: p2,
            }),
            "msg-gate" | "msg-gate-delta" => Ok(Self::MsgGateDelta {
                p1_max: p1,
                p2_max: p2,
            }),
            "logit-margin" | "direct-logit-margin" => Ok(Self::DirectLogitMargin {
                p1_min: p1,
                p2_min: p2,
            }),
            "logit-agree" | "direct-logit-agree" => Ok(Self::DirectLogitAgree {
                p1_min: p1,
                p2_min: p2,
            }),
            "post-margin" | "post-loop-margin" => Ok(Self::PostLoopMargin {
                p1_min: p1,
                p2_min: p2,
            }),
            other => Err(format!(
                "unknown --loop-exit rule '{other}' (expected fixed, rel-l2, cos, pooled-l2, msg-gate, logit-margin, logit-agree, or post-margin)"
            )),
        }
    }
}

pub fn vec_l2_and_cos(a: &[f32], b: &[f32]) -> (f32, f32, f32) {
    let mut diff_sq = 0.0f64;
    let mut a_sq = 0.0f64;
    let mut b_sq = 0.0f64;
    let mut dot = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        let xf = x as f64;
        let yf = y as f64;
        let d = xf - yf;
        diff_sq += d * d;
        a_sq += xf * xf;
        b_sq += yf * yf;
        dot += xf * yf;
    }
    let l2 = diff_sq.sqrt() as f32;
    let a_norm = a_sq.sqrt();
    let b_norm = b_sq.sqrt();
    let rel_l2 = if a_norm > 0.0 {
        (diff_sq.sqrt() / a_norm) as f32
    } else {
        0.0
    };
    let cos = if a_norm > 0.0 && b_norm > 0.0 {
        (dot / (a_norm * b_norm)) as f32
    } else {
        0.0
    };
    (l2, rel_l2, cos)
}

pub fn top1_and_margin(logits: &[f32]) -> (usize, f32) {
    let mut best_idx = 0usize;
    let mut best = f32::NEG_INFINITY;
    let mut second = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best {
            second = best;
            best = v;
            best_idx = i;
        } else if v > second {
            second = v;
        }
    }
    (best_idx, (best - second).max(0.0))
}

impl InklingModel {
    fn compute_output_pooled(&mut self) -> Result<Vec<f32>, String> {
        let hidden = self.instance.config.embedding_length;
        let query = self
            .instance
            .attention_residual_output_query
            .as_ref()
            .ok_or("model has no final block-attention query")?;
        let scratch = &mut self.plan.scratch;
        let count = scratch.block_count;
        fill_flat(
            &mut scratch.block_flat,
            &scratch.block_rows,
            &scratch.x,
            count,
            hidden,
        );
        let rows = count + 1;
        block_residual_rows(
            &scratch.block_flat[..rows * hidden],
            &mut scratch.block_normed[..rows * hidden],
            &mut scratch.block_outs,
            rows,
            &[&query.values],
            hidden,
        )?;
        Ok(scratch.block_outs[0][..hidden].to_vec())
    }

    /// Probes the first loop layer's cross-pass attention message gate on the
    /// just-saved previous pass (`save_previous` must already have been called).
    fn probe_first_loop_gate_delta(&mut self) -> Result<f32, String> {
        let layers = self.instance.layers.len();
        let loop_start = self.instance.config.loop_layer_start.min(layers);
        let loop_end = self.instance.config.loop_layer_end.min(layers);
        if loop_start >= loop_end {
            return Ok(0.0);
        }
        let hidden = self.instance.config.embedding_length;
        let eps = self.instance.rms_epsilon;
        let messages = self.compute_messages(0, hidden)?;
        let layer = &self.instance.layers[loop_start];
        let controllers = layer
            .controllers
            .as_ref()
            .ok_or_else(|| format!("layer {loop_start}: missing message gates"))?;
        let ss = &mut self.plan.scratch;
        match layer.block_residual.as_ref() {
            Some(queries) => match &queries.attn {
                None => ss.q_input[..hidden].copy_from_slice(&ss.pre_hidden[..hidden]),
                Some(attn) => {
                    let count = ss.pre_count;
                    fill_flat(
                        &mut ss.block_flat,
                        &ss.block_rows,
                        &ss.pre_hidden,
                        count,
                        hidden,
                    );
                    let rows = count + 1;
                    block_residual_rows(
                        &ss.block_flat[..rows * hidden],
                        &mut ss.block_normed[..rows * hidden],
                        &mut ss.block_outs,
                        rows,
                        &[&attn.values[..hidden]],
                        hidden,
                    )?;
                    ss.q_input[..hidden].copy_from_slice(&ss.block_outs[0][..hidden]);
                }
            },
            None => {
                return Err(format!(
                    "layer {loop_start}: missing block residual queries"
                ));
            }
        }
        message_gate_into(
            &mut ss.gate_out[0][..hidden],
            &controllers.attn,
            &ss.q_input[..hidden],
            &messages[..hidden],
            eps,
            MessageGateScratch {
                hidden_norm: &mut ss.gate_hidden_norm[..hidden],
                message_norm: &mut ss.gate_message_norm[..hidden],
                concat: &mut ss.gate_concat[..2 * hidden],
                rank: &mut ss.gate_rank,
                forget: &mut ss.gate_forget[..hidden],
                gain: &mut ss.gate_gain[..hidden],
                quant_q16: &mut ss.quant_q16,
                quant_scales: &mut ss.quant_scales,
            },
        )?;
        let (_, rel_delta, _) = vec_l2_and_cos(&ss.gate_out[0][..hidden], &ss.q_input[..hidden]);
        ss.message_out = messages;
        Ok(rel_delta)
    }

    fn apply_kv_skip_policy(
        &mut self,
        position: usize,
        executed_passes: usize,
        policy: KvSkipPolicy,
    ) -> Result<(), String> {
        let layers = self.instance.layers.len();
        let loop_start = self.instance.config.loop_layer_start.min(layers);
        let loop_end = self.instance.config.loop_layer_end.min(layers);
        let src_v = executed_passes.saturating_sub(1);
        for (offset, layer_states) in self.plan.states[loop_start..loop_end]
            .iter_mut()
            .enumerate()
        {
            let index = loop_start + offset;
            let visits = layer_states.len();
            for dst_v in executed_passes..visits {
                match policy {
                    KvSkipPolicy::CopyForwardShift | KvSkipPolicy::CopyForwardFull => {
                        let (left, right) = layer_states.split_at_mut(dst_v);
                        let src = &left[src_v];
                        let dst = &mut right[0];
                        let stride = src.cache.kv_stride();
                        let off = position * stride;
                        let src_k = src
                            .cache
                            .k_f32()
                            .ok_or_else(|| format!("layer {index}: attention cache is not f32"))?;
                        let src_v_buf = src
                            .cache
                            .v_f32()
                            .ok_or_else(|| format!("layer {index}: attention cache is not f32"))?;
                        dst.cache.ensure_pos(position);
                        dst.cache.store(
                            position,
                            &src_k[off..off + stride],
                            &src_v_buf[off..off + stride],
                        );
                        if !dst.valid_pos.is_empty() {
                            if dst.valid_pos.len() <= position {
                                dst.valid_pos.resize(position + 1, false);
                            }
                            dst.valid_pos[position] = true;
                        }
                        for slot in 0..4 {
                            let len = dst.conv[slot].len();
                            if len == 0 {
                                continue;
                            }
                            if policy == KvSkipPolicy::CopyForwardFull {
                                dst.conv[slot].copy_from_slice(&src.conv[slot]);
                            } else {
                                let ch = dst.conv_channels[slot];
                                if ch > 0 && len >= ch {
                                    dst.conv[slot].copy_within(ch..len, 0);
                                    dst.conv[slot][len - ch..len]
                                        .copy_from_slice(&src.conv[slot][len - ch..len]);
                                }
                            }
                        }
                    }
                    KvSkipPolicy::MaskedSkip => {
                        let dst = &mut layer_states[dst_v];
                        if dst.valid_pos.is_empty() {
                            dst.valid_pos.resize(position, true);
                        }
                        if dst.valid_pos.len() <= position {
                            dst.valid_pos.resize(position + 1, false);
                        }
                        dst.valid_pos[position] = false;
                    }
                    KvSkipPolicy::UnmaskedSkip => {}
                }
            }
        }
        Ok(())
    }

    /// Runs a full `self.passes` token step (leaving caches and final logits
    /// bit-identical to `forward_token`) while capturing per-pass hidden deltas,
    /// cross-pass message-gate activity, direct logit-lens probes, and true
    /// pass-k exit logits (through post-loop layers).
    pub fn forward_token_diagnostics(&mut self, id: i32) -> Result<PassDiagnostics, String> {
        if id < 0 || id as usize >= self.instance.config.vocab_size {
            return Err(format!("token {id} is outside the vocabulary"));
        }
        let hidden = self.instance.config.embedding_length;
        let position = self.begin_token(id as usize)?;
        let layers = self.instance.layers.len();
        let loop_start = self.instance.config.loop_layer_start.min(layers);
        let loop_end = self.instance.config.loop_layer_end.min(layers);
        let passes = self.passes;

        let t0 = std::time::Instant::now();
        for index in 0..loop_start {
            self.run_captured(index, 0, position, None, &mut None)?;
        }
        let pre_us = t0.elapsed().as_secs_f64() * 1e6;

        let pre_pooled = self.compute_output_pooled()?;
        let pre_hidden = self.plan.scratch.x[..hidden].to_vec();
        {
            let scratch = &mut self.plan.scratch;
            scratch.pre_hidden[..hidden].copy_from_slice(&scratch.x[..hidden]);
            scratch.pre_count = scratch.block_count;
            scratch.previous_count = 0;
        }

        // Snapshot post-loop conv states so intermediate pass-k probes do not
        // perturb the real final pass's post-loop execution.
        let post_conv_snap: Vec<[Vec<f32>; 4]> = (loop_end..layers)
            .map(|idx| self.plan.states[idx][0].conv.clone())
            .collect();

        let mut exit_logits = Vec::with_capacity(passes);
        let mut direct_lens_logits = Vec::with_capacity(passes);
        let mut rel_l2_prev = Vec::with_capacity(passes);
        let mut l2_prev = Vec::with_capacity(passes);
        let mut cos_prev = Vec::with_capacity(passes);
        let mut pooled_rel_l2_prev = Vec::with_capacity(passes);
        let mut pooled_cos_prev = Vec::with_capacity(passes);
        let mut msg_gate_delta = Vec::with_capacity(passes);
        let mut pass_us = Vec::with_capacity(passes);
        let mut post_us = 0.0;
        let mut head_us = 0.0;

        let mut prev_h = pre_hidden;
        let mut prev_pooled = pre_pooled;

        for pass in 0..passes {
            if pass > 0 {
                let gate_d = self.probe_first_loop_gate_delta()?;
                msg_gate_delta.push(gate_d);
                let scratch = &mut self.plan.scratch;
                scratch.x[..hidden].copy_from_slice(&scratch.pre_hidden[..hidden]);
                scratch.block_count = scratch.pre_count;
            } else {
                msg_gate_delta.push(0.0);
            }

            let tp = std::time::Instant::now();
            for index in loop_start..loop_end {
                if pass == 0 {
                    self.run_captured(index, 0, position, None, &mut None)?;
                } else {
                    let messages = self.compute_messages(index - loop_start, hidden)?;
                    self.run_captured(index, pass, position, Some(&messages), &mut None)?;
                    self.plan.scratch.message_out = messages;
                }
            }
            pass_us.push(tp.elapsed().as_secs_f64() * 1e6);

            let cur_h = self.plan.scratch.x[..hidden].to_vec();
            let cur_pooled = self.compute_output_pooled()?;
            let (l2, rel_l2, cos) = vec_l2_and_cos(&cur_h, &prev_h);
            let (_, p_rel_l2, p_cos) = vec_l2_and_cos(&cur_pooled, &prev_pooled);
            l2_prev.push(l2);
            rel_l2_prev.push(rel_l2);
            cos_prev.push(cos);
            pooled_rel_l2_prev.push(p_rel_l2);
            pooled_cos_prev.push(p_cos);
            prev_h = cur_h.clone();
            prev_pooled = cur_pooled;

            // Direct logit lens (no post-loop layers).
            direct_lens_logits.push(self.compute_head_logits(None)?);

            // Save loop-end block state so post-loop probing can restore it.
            let saved_block_count = self.plan.scratch.block_count;
            let saved_block_rows: Vec<Vec<f32>> = self.plan.scratch.block_rows[..saved_block_count]
                .iter()
                .map(|r| r[..hidden].to_vec())
                .collect();

            // Restore clean post-loop conv states before probing/running post-loop.
            for (offset, idx) in (loop_end..layers).enumerate() {
                for slot in 0..4 {
                    self.plan.states[idx][0].conv[slot]
                        .copy_from_slice(&post_conv_snap[offset][slot]);
                }
            }
            let tpost = std::time::Instant::now();
            for index in loop_end..layers {
                self.run_captured(index, 0, position, None, &mut None)?;
            }
            let elapsed_post = tpost.elapsed().as_secs_f64() * 1e6;
            let thead = std::time::Instant::now();
            let logits = self.compute_head_logits(None)?;
            let elapsed_head = thead.elapsed().as_secs_f64() * 1e6;
            exit_logits.push(logits);

            if pass + 1 < passes {
                // Restore loop-end state before `save_previous` for the next pass.
                let scratch = &mut self.plan.scratch;
                scratch.x[..hidden].copy_from_slice(&cur_h);
                scratch.block_count = saved_block_count;
                for (i, row) in saved_block_rows.iter().enumerate() {
                    scratch.block_rows[i][..hidden].copy_from_slice(row);
                }
                self.save_previous()?;
            } else {
                post_us = elapsed_post;
                head_us = elapsed_head;
            }
        }

        self.position += 1;
        Ok(PassDiagnostics {
            exit_logits,
            direct_lens_logits,
            rel_l2_prev,
            l2_prev,
            cos_prev,
            pooled_rel_l2_prev,
            pooled_cos_prev,
            msg_gate_delta,
            pre_us,
            pass_us,
            post_us,
            head_us,
        })
    }

    /// Speculatively runs post-loop layers + head on the current loop-end state.
    /// If `top1 - top2 >= min_margin`, returns `Some(logits)` and leaves the
    /// post-loop conv states updated; otherwise restores post-loop conv states
    /// and loop-end scratch so the next loop pass executes bit-identically.
    fn try_post_loop_exit(
        &mut self,
        position: usize,
        min_margin: f32,
        post_conv_snap: &[[Vec<f32>; 4]],
    ) -> Result<(Option<Vec<f32>>, f32), String> {
        let hidden = self.instance.config.embedding_length;
        let layers = self.instance.layers.len();
        let loop_end = self.instance.config.loop_layer_end.min(layers);
        let saved_x = self.plan.scratch.x[..hidden].to_vec();
        let saved_bc = self.plan.scratch.block_count;
        let saved_br: Vec<Vec<f32>> = self.plan.scratch.block_rows[..saved_bc]
            .iter()
            .map(|r| r[..hidden].to_vec())
            .collect();
        for index in loop_end..layers {
            self.run_captured(index, 0, position, None, &mut None)?;
        }
        let probe_logits = self.compute_head_logits(None)?;
        let (_, margin) = top1_and_margin(&probe_logits);
        if margin >= min_margin {
            return Ok((Some(probe_logits), margin));
        }
        for (offset, idx) in (loop_end..layers).enumerate() {
            for slot in 0..4 {
                self.plan.states[idx][0].conv[slot].copy_from_slice(&post_conv_snap[offset][slot]);
            }
        }
        let scratch = &mut self.plan.scratch;
        scratch.x[..hidden].copy_from_slice(&saved_x);
        scratch.block_count = saved_bc;
        for (i, row) in saved_br.iter().enumerate() {
            scratch.block_rows[i][..hidden].copy_from_slice(row);
        }
        Ok((None, margin))
    }

    /// Runs one token with adaptive per-token loop early-exit and the chosen
    /// KV/conv handling policy for skipped visits.
    pub fn forward_token_adaptive(
        &mut self,
        id: i32,
        rule: AdaptiveExitRule,
        kv_policy: KvSkipPolicy,
    ) -> Result<AdaptiveStepResult, String> {
        if id < 0 || id as usize >= self.instance.config.vocab_size {
            return Err(format!("token {id} is outside the vocabulary"));
        }
        let hidden = self.instance.config.embedding_length;
        let position = self.begin_token(id as usize)?;
        let layers = self.instance.layers.len();
        let loop_start = self.instance.config.loop_layer_start.min(layers);
        let loop_end = self.instance.config.loop_layer_end.min(layers);
        let max_passes = self.passes;

        for index in 0..loop_start {
            self.run_captured(index, 0, position, None, &mut None)?;
        }
        let pre_pooled = if matches!(rule, AdaptiveExitRule::PooledRelL2 { .. }) {
            Some(self.compute_output_pooled()?)
        } else {
            None
        };
        {
            let scratch = &mut self.plan.scratch;
            scratch.pre_hidden[..hidden].copy_from_slice(&scratch.x[..hidden]);
            scratch.pre_count = scratch.block_count;
            scratch.previous_count = 0;
        }

        // Pass 1 (visit 0).
        for index in loop_start..loop_end {
            self.run_captured(index, 0, position, None, &mut None)?;
        }

        let mut executed_passes = 1usize;
        let mut signal_p1 = 0.0f32;
        let mut signal_p2 = 0.0f32;
        let mut p1_top1 = 0usize;
        let mut saved_prev = false;
        let mut h_p1 = Vec::new();
        let mut pooled_p1 = Vec::new();
        let mut ready_logits: Option<Vec<f32>> = None;

        // Snapshot post-loop conv states so a rejected speculative exit can restore them.
        let post_conv_snap: Option<Vec<[Vec<f32>; 4]>> =
            if matches!(rule, AdaptiveExitRule::PostLoopMargin { .. }) {
                Some(
                    (loop_end..layers)
                        .map(|idx| self.plan.states[idx][0].conv.clone())
                        .collect(),
                )
            } else {
                None
            };

        let exit_after_p1 = if max_passes <= 1 {
            true
        } else {
            match rule {
                AdaptiveExitRule::Fixed(n) => n <= 1,
                AdaptiveExitRule::ResidualRelL2 { p1_max, .. } => {
                    h_p1 = self.plan.scratch.x[..hidden].to_vec();
                    let (_, rel, _) =
                        vec_l2_and_cos(&h_p1, &self.plan.scratch.pre_hidden[..hidden]);
                    signal_p1 = rel;
                    p1_max > 0.0 && rel <= p1_max
                }
                AdaptiveExitRule::ResidualCosine { p1_min, .. } => {
                    h_p1 = self.plan.scratch.x[..hidden].to_vec();
                    let (_, _, cos) =
                        vec_l2_and_cos(&h_p1, &self.plan.scratch.pre_hidden[..hidden]);
                    signal_p1 = cos;
                    p1_min <= 1.0 && cos >= p1_min
                }
                AdaptiveExitRule::PooledRelL2 { p1_max, .. } => {
                    pooled_p1 = self.compute_output_pooled()?;
                    let (_, rel, _) = vec_l2_and_cos(&pooled_p1, pre_pooled.as_ref().unwrap());
                    signal_p1 = rel;
                    p1_max > 0.0 && rel <= p1_max
                }
                AdaptiveExitRule::MsgGateDelta { p1_max, .. } => {
                    self.save_previous()?;
                    saved_prev = true;
                    let gd = self.probe_first_loop_gate_delta()?;
                    signal_p1 = gd;
                    p1_max > 0.0 && gd <= p1_max
                }
                AdaptiveExitRule::DirectLogitMargin { p1_min, .. }
                | AdaptiveExitRule::DirectLogitAgree { p1_min, .. } => {
                    let dl = self.compute_head_logits(None)?;
                    let (top1, margin) = top1_and_margin(&dl);
                    p1_top1 = top1;
                    signal_p1 = margin;
                    p1_min > 0.0 && margin >= p1_min
                }
                AdaptiveExitRule::PostLoopMargin { p1_min, .. } => {
                    if p1_min <= 0.0 {
                        false
                    } else {
                        let (maybe_logits, margin) = self.try_post_loop_exit(
                            position,
                            p1_min,
                            post_conv_snap.as_ref().unwrap(),
                        )?;
                        signal_p1 = margin;
                        ready_logits = maybe_logits;
                        ready_logits.is_some()
                    }
                }
            }
        };

        if !exit_after_p1 && max_passes >= 2 {
            if !saved_prev {
                self.save_previous()?;
            }
            {
                let scratch = &mut self.plan.scratch;
                scratch.x[..hidden].copy_from_slice(&scratch.pre_hidden[..hidden]);
                scratch.block_count = scratch.pre_count;
            }
            for index in loop_start..loop_end {
                let messages = self.compute_messages(index - loop_start, hidden)?;
                self.run_captured(index, 1, position, Some(&messages), &mut None)?;
                self.plan.scratch.message_out = messages;
            }
            executed_passes = 2;
            let mut saved_prev_p2 = false;

            let exit_after_p2 = if max_passes <= 2 {
                true
            } else {
                match rule {
                    AdaptiveExitRule::Fixed(n) => n <= 2,
                    AdaptiveExitRule::ResidualRelL2 { p2_max, .. } => {
                        let (_, rel, _) = vec_l2_and_cos(&self.plan.scratch.x[..hidden], &h_p1);
                        signal_p2 = rel;
                        p2_max > 0.0 && rel <= p2_max
                    }
                    AdaptiveExitRule::ResidualCosine { p2_min, .. } => {
                        let (_, _, cos) = vec_l2_and_cos(&self.plan.scratch.x[..hidden], &h_p1);
                        signal_p2 = cos;
                        p2_min <= 1.0 && cos >= p2_min
                    }
                    AdaptiveExitRule::PooledRelL2 { p2_max, .. } => {
                        let pooled_p2 = self.compute_output_pooled()?;
                        let (_, rel, _) = vec_l2_and_cos(&pooled_p2, &pooled_p1);
                        signal_p2 = rel;
                        p2_max > 0.0 && rel <= p2_max
                    }
                    AdaptiveExitRule::MsgGateDelta { p2_max, .. } => {
                        self.save_previous()?;
                        saved_prev_p2 = true;
                        let gd = self.probe_first_loop_gate_delta()?;
                        signal_p2 = gd;
                        p2_max > 0.0 && gd <= p2_max
                    }
                    AdaptiveExitRule::DirectLogitMargin { p2_min, .. } => {
                        let dl = self.compute_head_logits(None)?;
                        let (_, margin) = top1_and_margin(&dl);
                        signal_p2 = margin;
                        p2_min > 0.0 && margin >= p2_min
                    }
                    AdaptiveExitRule::DirectLogitAgree { p2_min, .. } => {
                        let dl = self.compute_head_logits(None)?;
                        let (top1, margin) = top1_and_margin(&dl);
                        signal_p2 = margin;
                        top1 == p1_top1 && margin >= p2_min
                    }
                    AdaptiveExitRule::PostLoopMargin { p2_min, .. } => {
                        if p2_min <= 0.0 {
                            false
                        } else {
                            let (maybe_logits, margin) = self.try_post_loop_exit(
                                position,
                                p2_min,
                                post_conv_snap.as_ref().unwrap(),
                            )?;
                            signal_p2 = margin;
                            ready_logits = maybe_logits;
                            ready_logits.is_some()
                        }
                    }
                }
            };

            if !exit_after_p2 {
                for pass in 2..max_passes {
                    if pass == 2 && !saved_prev_p2 || pass > 2 {
                        self.save_previous()?;
                    }
                    {
                        let scratch = &mut self.plan.scratch;
                        scratch.x[..hidden].copy_from_slice(&scratch.pre_hidden[..hidden]);
                        scratch.block_count = scratch.pre_count;
                    }
                    for index in loop_start..loop_end {
                        let messages = self.compute_messages(index - loop_start, hidden)?;
                        self.run_captured(index, pass, position, Some(&messages), &mut None)?;
                        self.plan.scratch.message_out = messages;
                    }
                    executed_passes = pass + 1;
                }
            }
        }

        if executed_passes < max_passes {
            self.apply_kv_skip_policy(position, executed_passes, kv_policy)?;
        }

        let logits = match ready_logits {
            Some(logits) => logits,
            None => {
                for index in loop_end..layers {
                    self.run_captured(index, 0, position, None, &mut None)?;
                }
                self.compute_head_logits(None)?
            }
        };
        self.position += 1;
        Ok(AdaptiveStepResult {
            logits,
            executed_passes,
            signal_p1,
            signal_p2,
        })
    }
}

impl generate::Model for InklingModel {
    fn forward_token(&mut self, id: i32) -> Result<Vec<f32>, String> {
        if id < 0 || id as usize >= self.instance.config.vocab_size {
            return Err(format!("token {id} is outside the vocabulary"));
        }
        self.forward_captured(id as usize, None)
    }

    fn reset(&mut self) {
        self.position = 0;
        self.verify_start = None;
        self.verify_len = 0;
        self.taps.reset_rows();
        self.checkpoints.clear();
        self.plan.reset(&self.instance);
    }

    fn rewind(&mut self, pos: usize) -> bool {
        InklingModel::rewind(self, pos)
    }

    fn needs_checkpoint(&self) -> bool {
        true
    }

    fn checkpoint(&mut self) {
        InklingModel::checkpoint(self);
    }

    fn rewind_to(&mut self, pos: usize) -> Option<usize> {
        InklingModel::rewind_to(self, pos)
    }

    fn prefill(&mut self, ids: &[i32]) -> Result<Vec<f32>, String> {
        let mut logits = Vec::new();
        for chunk in ids.chunks(PREFILL_CHUNK) {
            logits = self.prefill_chunk(chunk, None)?;
        }
        Ok(logits)
    }
}

/// CPU Inkling-2-Mini target paired with its integrated MTP drafter.
pub struct InklingMtpModel {
    target: InklingModel,
    draft: TapDrafter,
    speculator: Speculator,
    speculation_enabled: bool,
    draft_checkpoints: Vec<TapDrafterCheckpoint>,
}

impl InklingMtpModel {
    /// Builds a speculative Inkling CPU driver from an [`Instance`] loaded with
    /// [`crate::loader::LoadOptions::load_mtp`] enabled.
    pub fn new(
        mut instance: Instance,
        passes: usize,
        mtp_steps: Option<usize>,
    ) -> Result<Self, String> {
        let weights = instance.tap_drafter.take().ok_or_else(|| {
            "inkling mtp: instance has no loaded MTP weights (enable --mtp / LoadOptions::load_mtp)"
                .to_string()
        })?;
        Self::from_parts(instance, *weights, passes, mtp_steps)
    }

    /// Builds a speculative Inkling CPU driver from an instance and explicit MTP weights.
    pub fn from_parts(
        instance: Instance,
        weights: TapDrafterWeights,
        passes: usize,
        mtp_steps: Option<usize>,
    ) -> Result<Self, String> {
        let draft_tokens = resolve_mtp_draft_tokens(weights.config.block_size, mtp_steps)?;
        let tap_ids = weights.config.target_layer_ids.clone();
        let block_size = weights.config.block_size;

        let mut target = InklingModel::new(instance, passes)?;
        let total = target.total_visits();
        if let Some(&bad) = tap_ids.iter().find(|&&id| id > total) {
            return Err(format!(
                "inkling mtp: target_layer_id {bad} exceeds executed visits {total} for passes={passes}"
            ));
        }
        target.enable_taps(&tap_ids, PREFILL_CHUNK.max(block_size))?;
        let draft = TapDrafter::new(weights, target.max_context())?;

        Ok(Self {
            target,
            draft,
            speculator: Speculator {
                tokens: draft_tokens,
                confidence: 0.0,
            },
            speculation_enabled: true,
            draft_checkpoints: Vec::new(),
        })
    }

    pub fn target(&self) -> &InklingModel {
        &self.target
    }

    pub fn draft(&self) -> &TapDrafter {
        &self.draft
    }

    pub fn instance(&self) -> &Instance {
        self.target.instance()
    }

    pub fn kv_cache_bytes(&self, context: usize) -> Option<usize> {
        let target = self.target.kv_cache_bytes(context)?;
        let draft = self.draft.kv_cache_bytes(context)?;
        target.checked_add(draft)
    }

    pub fn set_speculation_enabled(&mut self, enabled: bool) {
        self.speculation_enabled = enabled;
    }
}

impl GenerateModel for InklingMtpModel {
    fn forward_token(&mut self, id: i32) -> Result<Vec<f32>, String> {
        let pos = self.target.position();
        let logits = self.target.forward_token(id)?;
        if self.speculation_enabled && self.target.taps().rows() > 0 {
            self.draft.inject(self.target.taps(), pos, 1)?;
        }
        Ok(logits)
    }

    fn reset(&mut self) {
        self.target.reset();
        self.draft.reset();
        self.draft_checkpoints.clear();
    }

    fn needs_checkpoint(&self) -> bool {
        true
    }

    fn checkpoint(&mut self) {
        self.target.checkpoint();
        let pos = self.target.position();
        let ckpt = self.draft.checkpoint(pos);
        self.draft_checkpoints.retain(|c| c.target_pos < pos);
        self.draft_checkpoints.push(ckpt);
        while self.draft_checkpoints.len() > 2 {
            self.draft_checkpoints.remove(0);
        }
    }

    fn rewind_to(&mut self, pos: usize) -> Option<usize> {
        let restored = self.target.rewind_to(pos)?;
        let idx = self
            .draft_checkpoints
            .iter()
            .rposition(|c| c.target_pos == restored)?;
        self.draft.restore(&self.draft_checkpoints[idx]);
        self.draft_checkpoints.truncate(idx + 1);
        Some(restored)
    }

    fn rewind(&mut self, pos: usize) -> bool {
        let Some(idx) = self
            .draft_checkpoints
            .iter()
            .rposition(|c| c.target_pos == pos)
        else {
            return false;
        };
        if !self.target.rewind(pos) {
            return false;
        }
        self.draft.restore(&self.draft_checkpoints[idx]);
        self.draft_checkpoints.truncate(idx + 1);
        true
    }

    fn prefill(&mut self, ids: &[i32]) -> Result<Vec<f32>, String> {
        let mut logits = Vec::new();
        for chunk in ids.chunks(PREFILL_CHUNK) {
            let pos = self.target.position();
            logits = self.target.prefill_chunk_step(chunk)?;
            if self.speculation_enabled {
                self.draft.inject(self.target.taps(), pos, chunk.len())?;
            }
        }
        Ok(logits)
    }

    fn speculative_draft(&mut self) -> Option<&mut dyn SpeculativeDraft> {
        if self.speculation_enabled {
            Some(self)
        } else {
            None
        }
    }
}

impl SpeculativeDraft for InklingMtpModel {
    fn speculator(&self) -> Speculator {
        self.speculator
    }

    fn room(&self) -> usize {
        self.target
            .max_context()
            .saturating_sub(self.target.position())
            .saturating_sub(1)
    }

    fn truncate(&mut self, pos: usize) {
        if pos == 0 {
            self.reset();
            return;
        }
        if pos < self.target.position() {
            let _ = self.target.truncate_verify(pos);
        }
        self.draft.truncate(pos);
    }

    fn speculate(
        &mut self,
        anchor: i32,
        mut n: usize,
        oracle: &mut dyn SpeculateOracle,
    ) -> Result<(Vec<i32>, SpeculateNext), String> {
        let max_draft = self.draft.config().block_size.saturating_sub(1);
        n = n.min(max_draft).min(self.room());
        if n == 0 {
            return Err("inkling mtp: no room for a speculative round".into());
        }
        let pos = self.target.position();
        if self.draft.position() != pos {
            return Err(format!(
                "inkling mtp: draft holds {} positions, target holds {pos}",
                self.draft.position()
            ));
        }

        let (drafted, _) = if oracle.needs_draft_logits() {
            let mut sampler = |logits: &mut [f32]| oracle.sample_draft(logits);
            self.draft.draft_block_with_sampler(
                anchor,
                n,
                self.target.instance(),
                false,
                Some(&mut sampler),
            )?
        } else {
            (
                self.draft.draft_block(anchor, n, self.target.instance())?,
                Vec::new(),
            )
        };
        let mut batch = Vec::with_capacity(n + 1);
        batch.push(anchor);
        batch.extend_from_slice(&drafted);

        let rows = self.target.verify_tokens(&batch)?;
        if rows.len() != n + 1 {
            return Err(format!(
                "inkling mtp: verify returned {} rows, want {}",
                rows.len(),
                n + 1
            ));
        }

        let (k, next) = accept_block(&rows, &drafted, &[], oracle);
        let accepted_count = k + 1;
        self.target.rollback_verify(accepted_count)?;
        self.draft.inject(self.target.taps(), pos, accepted_count)?;

        Ok((batch[..accepted_count].to_vec(), next))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generate::{Decoder, Generator};
    use crate::tap_drafter::tests::{load_tiny_instance, synthetic_mtp_weights};
    use mantle_decoding::sampler::{Sampler, SamplerConfig};
    use std::path::PathBuf;

    fn tiny_path(name: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../oracle/inkling")
            .join(name)
    }

    fn flatten(value: &serde_json::Value) -> Vec<f32> {
        fn walk(value: &serde_json::Value, out: &mut Vec<f32>) {
            match value {
                serde_json::Value::Array(items) => {
                    items.iter().for_each(|item| walk(item, out));
                }
                serde_json::Value::Number(number) => {
                    out.push(number.as_f64().unwrap_or_else(|| panic!("{number}")) as f32);
                }
                other => panic!("unexpected JSON leaf {other}"),
            }
        }
        let mut out = Vec::new();
        walk(value, &mut out);
        out
    }

    fn max_abs(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max)
    }

    /// Token time on the tiny model. Run with
    /// `cargo test --release -p mantle-engine --lib bench_inkling_token -- --ignored --nocapture`.
    #[test]
    #[ignore = "timing benchmark"]
    fn bench_inkling_token() {
        let container = tiny_path("tiny-model/tiny.mcf");
        let tokens: Vec<i32> = (1..=24).collect();
        let options = crate::loader::LoadOptions::default();
        let mut best = std::time::Duration::MAX;
        for _ in 0..5 {
            let instance = crate::loader::load_model(&container, 0, &options).expect("load");
            let mut model = InklingModel::new(instance, 1).expect("model");
            let start = std::time::Instant::now();
            for &token in &tokens {
                model.forward_token(token).expect("token");
            }
            best = best.min(start.elapsed());
        }
        println!(
            "inkling token: {:.1} us/token ({}-token prompt, tiny)",
            best.as_secs_f64() * 1e6 / tokens.len() as f64,
            tokens.len()
        );
    }

    #[test]
    fn prefill_matches_the_token_path() {
        let container = tiny_path("tiny-model/tiny.mcf");
        let ids: Vec<i32> = (1..=24).collect();
        let next = 25;
        for passes in [1usize, 2, 3] {
            let load = || {
                InklingModel::new(
                    crate::loader::load_model(
                        &container,
                        0,
                        &crate::loader::LoadOptions::default(),
                    )
                    .expect("load tiny"),
                    passes,
                )
                .expect("model")
            };
            let mut token_model = load();
            let mut want = Vec::new();
            for &id in &ids {
                want = token_model.forward_token(id).expect("token");
            }
            let want_next = token_model.forward_token(next).expect("next token");

            let mut whole = load();
            let got = whole.prefill(&ids).expect("prefill");
            let whole_diff = max_abs(&got, &want);
            let got_next = whole.forward_token(next).expect("next token");
            let next_diff = max_abs(&got_next, &want_next);

            let mut chunked = load();
            let got_chunked = chunked.prefill_with_chunk(&ids, 5).expect("chunked");
            let chunked_diff = max_abs(&got_chunked, &want);
            let got_chunked_next = chunked.forward_token(next).expect("next token");
            let chunked_next_diff = max_abs(&got_chunked_next, &want_next);

            println!(
                "passes {passes}: prefill {whole_diff:.3e}, next token {next_diff:.3e}, \
                 chunked {chunked_diff:.3e}, chunked next {chunked_next_diff:.3e}"
            );
            assert!(
                whole_diff < 1e-6,
                "passes {passes} prefill {whole_diff:.3e}"
            );
            assert!(
                next_diff < 1e-6,
                "passes {passes} next token {next_diff:.3e}"
            );
            assert!(
                chunked_diff < 1e-6,
                "passes {passes} chunked prefill {chunked_diff:.3e}"
            );
            assert!(
                chunked_next_diff < 1e-6,
                "passes {passes} chunked next token {chunked_next_diff:.3e}"
            );
        }
    }

    /// Times the 24-token prompt through both paths. Run with
    /// `cargo test --release -p mantle-engine --lib bench_inkling_prefill -- --ignored --nocapture`.
    #[test]
    #[ignore = "timing benchmark"]
    fn bench_inkling_prefill() {
        let container = tiny_path("tiny-model/tiny.mcf");
        let ids: Vec<i32> = (1..=24).collect();
        for passes in [1usize, 3] {
            let mut token_best = std::time::Duration::MAX;
            let mut prefill_best = std::time::Duration::MAX;
            for _ in 0..5 {
                let mut model = InklingModel::new(
                    crate::loader::load_model(
                        &container,
                        0,
                        &crate::loader::LoadOptions::default(),
                    )
                    .expect("load tiny"),
                    passes,
                )
                .expect("model");
                let start = std::time::Instant::now();
                for &id in &ids {
                    model.forward_token(id).expect("token");
                }
                token_best = token_best.min(start.elapsed());

                let mut model = InklingModel::new(
                    crate::loader::load_model(
                        &container,
                        0,
                        &crate::loader::LoadOptions::default(),
                    )
                    .expect("load tiny"),
                    passes,
                )
                .expect("model");
                let start = std::time::Instant::now();
                model.prefill(&ids).expect("prefill");
                prefill_best = prefill_best.min(start.elapsed());
            }
            println!(
                "passes {passes}: token {:.1} us/token, prefill {:.1} us/token",
                token_best.as_secs_f64() * 1e6 / ids.len() as f64,
                prefill_best.as_secs_f64() * 1e6 / ids.len() as f64
            );
        }
    }

    #[test]
    fn tiny_loop_passes_match_the_layer_oracle() {
        let container = tiny_path("tiny-model/tiny.mcf");
        let reference = tiny_path("tiny.json");
        let raw = std::fs::read(&reference).expect("tiny.json");
        let doc: serde_json::Value = serde_json::from_slice(&raw).expect("json");
        let hidden = 64usize;
        for (pass_index, passes) in [(1usize, 2usize), (2, 3)] {
            let pass = &doc["passes"][pass_index];
            let ids: Vec<i64> = doc["input_ids"][0]
                .as_array()
                .expect("input_ids")
                .iter()
                .map(|value| value.as_i64().expect("token"))
                .collect();
            let seq = ids.len();
            let instance =
                crate::loader::load_model(&container, 0, &crate::loader::LoadOptions::default())
                    .expect("load tiny");
            let mut model = InklingModel::new(instance, passes).expect("model");
            let executed = pass["steps"].as_array().expect("steps").len();
            let mut inputs = vec![vec![0.0f32; seq * hidden]; executed];
            let mut outputs = vec![vec![0.0f32; seq * hidden]; executed];
            let mut logits = Vec::new();
            for (position, &id) in ids.iter().enumerate() {
                let mut capture = Vec::new();
                logits = model
                    .forward_captured(id as usize, Some(&mut capture))
                    .expect("forward");
                assert_eq!(capture.len(), executed, "passes {passes}: execution count");
                for (slot, entry) in capture.iter().enumerate() {
                    let range = position * hidden..(position + 1) * hidden;
                    inputs[slot][range.clone()].copy_from_slice(&entry.input);
                    outputs[slot][range].copy_from_slice(&entry.output);
                }
            }
            let mut first_bad = None;
            for slot in 0..executed {
                let want_input = flatten(&pass["steps"][slot]["input"]);
                let want_output = flatten(&pass["steps"][slot]["output"]);
                let input_diff = max_abs(&inputs[slot], &want_input);
                let output_diff = max_abs(&outputs[slot], &want_output);
                println!(
                    "passes {passes} step {slot}: input {input_diff:.3e}, output {output_diff:.3e}"
                );
                if (input_diff > 1e-5 || output_diff > 1e-5) && first_bad.is_none() {
                    first_bad = Some(slot);
                }
            }
            assert!(
                first_bad.is_none(),
                "passes {passes}: first divergent step {first_bad:?}"
            );
            let want_logits = flatten(&pass["logits"]);
            let vocab = want_logits.len() / seq;
            let last = &want_logits[(seq - 1) * vocab..seq * vocab];
            let diff = max_abs(&logits, last);
            println!("passes {passes} logits: {diff:.3e}");
            assert!(diff < 1e-5, "passes {passes} logits differ by {diff:.3e}");
        }

        // Dropping one message gate must move the two-pass logits.
        let pass = &doc["passes"][1];
        let ids: Vec<i64> = doc["input_ids"][0]
            .as_array()
            .expect("input_ids")
            .iter()
            .map(|value| value.as_i64().expect("token"))
            .collect();
        let seq = ids.len();
        let mut broken =
            crate::loader::load_model(&container, 0, &crate::loader::LoadOptions::default())
                .expect("load tiny");
        let gate = &broken.layers[3]
            .controllers
            .as_ref()
            .expect("controllers")
            .attn
            .forget;
        let (rows, cols) = (gate.rows(), gate.cols());
        broken.layers[3]
            .controllers
            .as_mut()
            .expect("controllers")
            .attn
            .forget = Weight::Dense {
            name: "zeroed forget".to_string(),
            mat: crate::model::Mat::from_owned(
                rows,
                cols,
                mcf::DType::F32,
                vec![0u8; rows * cols * 4],
            )
            .expect("zeroed mat"),
        };
        let mut broken_model = InklingModel::new(broken, 2).expect("model");
        let mut broken_logits = Vec::new();
        for &id in &ids {
            broken_logits = broken_model
                .forward_captured(id as usize, None)
                .expect("forward");
        }
        let want_logits = flatten(&pass["logits"]);
        let vocab = want_logits.len() / seq;
        let last = &want_logits[(seq - 1) * vocab..seq * vocab];
        let broken_diff = max_abs(&broken_logits, last);
        println!("zeroed forget gate: {broken_diff:.3e}");
        assert!(
            broken_diff > 1e-5,
            "zeroing a message gate moved the logits by only {broken_diff:.3e}"
        );
    }

    /// The pooled decode attention must land on the same bits as the serial
    /// op, whichever head split the pool lands on, with and without a window.
    ///
    /// A misaligned chunk would write one head's rows into another's, which the
    /// comparison catches; with a single worker the helper falls back to the
    /// serial op and the equality still holds.
    #[test]
    fn pooled_cached_attention_matches_the_serial_op() {
        const POSITION: usize = 128;
        const WINDOW: usize = 33;
        let heads = 6usize;
        let kv_heads = 3usize;
        let head_dim = 4usize;
        let d_rel = 3usize;
        let stride = kv_heads * head_dim;
        let keys: Vec<f32> = (0..(POSITION + 1) * stride)
            .map(|index| ((index % 17) as f32 * 0.13 - 1.1).sin())
            .collect();
        let values: Vec<f32> = (0..(POSITION + 1) * stride)
            .map(|index| ((index % 23) as f32 * 0.07 - 0.6).cos())
            .collect();
        let query: Vec<f32> = (0..heads * head_dim)
            .map(|index| ((index % 11) as f32 * 0.31 - 1.5).sin())
            .collect();
        let sinks: Vec<f32> = (0..heads).map(|head| head as f32 * 0.2 - 0.5).collect();
        let states: Vec<f32> = (0..heads * d_rel)
            .map(|index| ((index % 7) as f32 * 0.4 - 1.2).cos())
            .collect();
        let table: Vec<f32> = (0..d_rel * WINDOW)
            .map(|index| index as f32 * 0.01 - 0.3)
            .collect();

        for mask in [AttentionMask::Causal, AttentionMask::CausalWindow(WINDOW)] {
            let geometry = CachedAttentionGeometry {
                heads,
                kv_heads,
                head_dim,
                position: POSITION,
                count: 1,
                mask,
                scaling: 0.7,
            };
            let inputs = CachedAttentionInputs {
                query: &query,
                keys: &keys,
                values: &values,
                sinks: Some(&sinks),
                bias: Some((&states, &table, d_rel)),
            };
            let mut want = vec![0.0f32; heads * head_dim];
            let mut want_scores = vec![0.0f32; POSITION + 1];
            mantle_ops::cached_attention(&mut want, inputs, &mut want_scores, geometry)
                .expect("serial");

            let mut got = vec![0.0f32; heads * head_dim];
            let mut got_scores = vec![0.0f32; heads * (POSITION + 1)];
            cached_attention_pooled(
                &mut got,
                inputs,
                &mut got_scores,
                geometry,
                POSITION + 1,
                None,
            )
            .expect("pooled");

            assert_eq!(
                got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{mask:?}"
            );
        }
    }

    #[test]
    fn tiny_pass_one_matches_the_layer_oracle() {
        let container = tiny_path("tiny-model/tiny.mcf");
        assert!(
            container.exists(),
            "fixture missing: {}",
            container.display()
        );
        let reference = tiny_path("tiny.json");
        let raw = std::fs::read(&reference)
            .unwrap_or_else(|error| panic!("{}: {error}", reference.display()));
        let doc: serde_json::Value = serde_json::from_slice(&raw).expect("tiny.json");
        let pass = &doc["passes"][0];
        let ids: Vec<i64> = doc["input_ids"][0]
            .as_array()
            .expect("input_ids")
            .iter()
            .map(|value| value.as_i64().expect("token"))
            .collect();
        let hidden = 64usize;
        let seq = ids.len();

        let mut model = InklingModel::new(
            crate::loader::load_model(&container, 0, &crate::loader::LoadOptions::default())
                .expect("load tiny"),
            1,
        )
        .expect("model");
        let layers = model.instance().layers.len();
        let mut inputs = vec![vec![0.0f32; seq * hidden]; layers];
        let mut outputs = vec![vec![0.0f32; seq * hidden]; layers];
        let mut logits = Vec::new();
        for (position, &id) in ids.iter().enumerate() {
            let mut capture = Vec::new();
            logits = model
                .forward_captured(id as usize, Some(&mut capture))
                .expect("forward");
            assert_eq!(capture.len(), layers);
            for entry in capture {
                let range = position * hidden..(position + 1) * hidden;
                inputs[entry.layer][range.clone()].copy_from_slice(&entry.input);
                outputs[entry.layer][range].copy_from_slice(&entry.output);
            }
        }

        for layer in 0..layers {
            let step = &pass["steps"][layer];
            let want_input = flatten(&step["input"]);
            let want_output = flatten(&step["output"]);
            let input_diff = max_abs(&inputs[layer], &want_input);
            let output_diff = max_abs(&outputs[layer], &want_output);
            println!("layer {layer}: input {input_diff:.3e}, output {output_diff:.3e}");
            assert!(
                input_diff < 1e-5,
                "layer {layer} input differs by {input_diff:.3e}"
            );
            assert!(
                output_diff < 1e-5,
                "layer {layer} output differs by {output_diff:.3e}"
            );
        }

        let want_logits = flatten(&pass["logits"]);
        let vocab = want_logits.len() / seq;
        let last = &want_logits[(seq - 1) * vocab..seq * vocab];
        let diff = max_abs(&logits, last);
        println!("logits: {diff:.3e}");
        assert!(diff < 1e-5, "logits differ by {diff:.3e}");
        let argmax = |values: &[f32]| {
            values
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(index, _)| index)
        };
        assert_eq!(argmax(&logits), argmax(last), "greedy token differs");

        // Dropping the first layer's attention input weight must move the
        // logits far above the gate.
        let mut broken =
            crate::loader::load_model(&container, 0, &crate::loader::LoadOptions::default())
                .expect("load tiny");
        if let crate::runtime::Residual::Single { attn_norm, .. } = &mut broken.layers[0].residual {
            attn_norm.values.fill(0.0);
        }
        let mut broken_model = InklingModel::new(broken, 1).expect("model");
        let mut broken_logits = Vec::new();
        for &id in &ids {
            broken_logits = broken_model
                .forward_captured(id as usize, None)
                .expect("forward");
        }
        let broken_diff = max_abs(&broken_logits, last);
        println!("dropped layer 0 norm weight: {broken_diff:.3e}");
        assert!(
            broken_diff > 1e-5,
            "dropped norm weight moved the logits by only {broken_diff:.3e}"
        );
    }

    #[test]
    fn verify_tokens_and_rollback_restore_exact_state_across_all_prefixes() {
        let container = tiny_path("tiny-model/tiny.mcf");
        let load = || {
            let instance =
                crate::loader::load_model(&container, 64, &crate::loader::LoadOptions::default())
                    .expect("load tiny");
            let passes = instance.config.loop_passes_max.max(1);
            InklingModel::new(instance, passes).expect("model")
        };

        let prefix = [3i32, 7, 11, 5, 2];
        let spec_batch = [9i32, 13, 17, 4, 8, 12, 6, 10];
        let followup = [19i32, 21, 14, 15];

        for accepted in 0..=spec_batch.len() {
            // Reference: prefix + accepted tokens from spec_batch + followup.
            let mut reference = load();
            for &id in &prefix {
                reference.forward_token(id).expect("ref prefix");
            }
            for &id in &spec_batch[..accepted] {
                reference.forward_token(id).expect("ref accepted");
            }
            let mut ref_followup = Vec::new();
            for &id in &followup {
                ref_followup.push(reference.forward_token(id).expect("ref followup"));
            }

            // Candidate: prefill prefix, verify full spec_batch, rollback to `accepted`, run followup.
            let mut candidate = load();
            candidate.prefill(&prefix).expect("cand prefix");
            let verify_rows = candidate.verify_tokens(&spec_batch).expect("verify");
            assert_eq!(verify_rows.len(), spec_batch.len());
            candidate.rollback_verify(accepted).expect("rollback");
            assert_eq!(candidate.position(), prefix.len() + accepted);

            for (step, &id) in followup.iter().enumerate() {
                let got = candidate.forward_token(id).expect("cand followup");
                let diff = max_abs(&got, &ref_followup[step]);
                assert!(
                    diff < 1e-4,
                    "accepted={accepted} followup step {step}: max_abs={diff:.3e}"
                );
            }
        }

        // A second truncation after rollback_verify (e.g. a stop token inside
        // the accepted speculative block) must also restore exact conv state.
        let mut reference = load();
        for &id in prefix.iter().chain(&spec_batch[..2]) {
            reference.forward_token(id).expect("ref truncated");
        }
        let ref_next = reference.forward_token(followup[0]).expect("ref next");

        let mut candidate = load();
        candidate.prefill(&prefix).expect("cand prefix");
        candidate.verify_tokens(&spec_batch).expect("verify");
        candidate.rollback_verify(5).expect("initial rollback");
        candidate
            .truncate_verify(prefix.len() + 2)
            .expect("truncate after rollback");
        assert_eq!(candidate.position(), prefix.len() + 2);
        let got_next = candidate.forward_token(followup[0]).expect("cand next");
        let diff = max_abs(&got_next, &ref_next);
        assert!(diff < 1e-4, "truncate_verify followup max_abs={diff:.3e}");
    }

    #[test]
    fn hidden_taps_match_layer_inputs_and_post_output_norm() {
        let container = tiny_path("tiny-model/tiny.mcf");
        let instance =
            crate::loader::load_model(&container, 64, &crate::loader::LoadOptions::default())
                .expect("load tiny");
        let passes = instance.config.loop_passes_max.max(1);
        let mut serial = InklingModel::new(instance, passes).expect("serial");
        let total = serial.total_visits();
        let tap_ids = vec![0, total / 2, total - 1, total];
        serial
            .enable_taps(&tap_ids, 16)
            .expect("enable serial taps");

        let tokens = [3i32, 7, 11, 5, 2, 9];
        let mut serial_taps = vec![vec![Vec::<f32>::new(); tokens.len()]; tap_ids.len()];
        for (row, &tok) in tokens.iter().enumerate() {
            let mut cap = Vec::new();
            serial
                .forward_captured(tok as usize, Some(&mut cap))
                .expect("serial forward");
            assert_eq!(cap.len(), total);
            assert_eq!(serial.taps().rows(), 1);
            for (slot, &vid) in tap_ids.iter().enumerate() {
                let got = serial.taps().row(slot, 0).expect("tap row").to_vec();
                if vid < total {
                    assert_eq!(
                        got, cap[vid].input,
                        "visit {vid} tap must match layer input"
                    );
                }
                serial_taps[slot][row] = got;
            }
        }

        let instance2 =
            crate::loader::load_model(&container, 64, &crate::loader::LoadOptions::default())
                .expect("load tiny 2");
        let mut batched = InklingModel::new(instance2, passes).expect("batched");
        batched
            .enable_taps(&tap_ids, 16)
            .expect("enable batched taps");
        batched.prefill_chunk_step(&tokens).expect("prefill");
        assert_eq!(batched.taps().rows(), tokens.len());
        for (slot, &visit) in tap_ids.iter().enumerate() {
            for (row, expected) in serial_taps[slot].iter().enumerate().take(tokens.len()) {
                let got = batched.taps().row(slot, row).expect("batched tap");
                let diff = max_abs(got, expected);
                assert!(
                    diff < 1e-4,
                    "tap slot {slot} (visit {visit}) row {row}: diff {diff:.3e}",
                );
            }
        }
    }

    #[test]
    fn speculative_greedy_generation_matches_plain_inkling_bit_for_bit() {
        struct NoopDecoder;
        impl Decoder for NoopDecoder {
            fn decode(&self, _ids: &[i32]) -> Result<String, String> {
                Ok(String::new())
            }
        }

        let prompt = [3i32, 7, 11, 5, 2];
        let steps = 20i64;
        let greedy = || {
            Sampler::new(SamplerConfig {
                temperature: 0.0,
                repeat_penalty: 1.0,
                ..Default::default()
            })
        };

        // Baseline: plain InklingModel.
        let base_inst = load_tiny_instance(64);
        let passes = base_inst.config.loop_passes_max.max(1);
        let plain = InklingModel::new(base_inst, passes).expect("plain");
        let total_visits = plain.total_visits();
        let mut plain_gen = Generator::new(plain, greedy(), NoopDecoder, vec![]);
        let (plain_out, plain_stats) = plain_gen.run(&prompt, steps, None).expect("plain run");
        assert_eq!(plain_stats.tokens_generated, steps as usize);

        // Speculative: InklingMtpModel with synthetic MTP weights.
        let spec_inst = load_tiny_instance(64);
        let hidden = spec_inst.config.embedding_length;
        let vocab = spec_inst.config.vocab_size;
        let weights = synthetic_mtp_weights(hidden, vocab, total_visits, 4);
        let mtp_model =
            InklingMtpModel::from_parts(spec_inst, weights, passes, None).expect("mtp model");
        let mut spec_gen = Generator::new(mtp_model, greedy(), NoopDecoder, vec![]);
        let (spec_out, spec_stats) = spec_gen.run(&prompt, steps, None).expect("spec run");

        assert!(
            spec_stats.spec_rounds > 0,
            "speculative loop must have executed rounds"
        );
        assert_eq!(
            spec_out, plain_out,
            "greedy tokens under MTP must match plain decode identically"
        );
    }

    #[test]
    fn speculative_stochastic_sampling_runs_without_greedy_collapse() {
        struct NoopDecoder;
        impl Decoder for NoopDecoder {
            fn decode(&self, _ids: &[i32]) -> Result<String, String> {
                Ok(String::new())
            }
        }

        let prompt = [3i32, 7, 11, 5, 2];
        let spec_inst = load_tiny_instance(64);
        let passes = spec_inst.config.loop_passes_max.max(1);
        let total_visits = InklingModel::new(load_tiny_instance(64), passes)
            .expect("plain")
            .total_visits();
        let hidden = spec_inst.config.embedding_length;
        let vocab = spec_inst.config.vocab_size;
        let weights = synthetic_mtp_weights(hidden, vocab, total_visits, 4);
        let mtp_model =
            InklingMtpModel::from_parts(spec_inst, weights, passes, None).expect("mtp model");
        let sampler = Sampler::new(SamplerConfig {
            seed: 42,
            temperature: 0.8,
            top_k: 40,
            top_p: 0.95,
            repeat_penalty: 1.0,
            ..Default::default()
        });
        let mut spec_gen = Generator::new(mtp_model, sampler, NoopDecoder, vec![]);
        let (out, stats) = spec_gen.run(&prompt, 16, None).expect("stochastic run");
        assert_eq!(out.len(), prompt.len() + 16);
        assert!(stats.spec_rounds > 0);
        assert!(stats.spec_drafted > 0);
    }

    #[test]
    fn inkling_loop_calibration_captures_all_passes_for_q_k_v() {
        let inst = load_tiny_instance(64);
        let loop_start = inst.config.loop_layer_start;
        let loop_end = inst.config.loop_layer_end;
        let passes = inst.config.loop_passes_max.max(2);
        assert!(loop_end > loop_start, "tiny inkling must have loop layers");

        let mut names = Vec::new();
        for layer in &inst.layers {
            for w in [
                layer.wq.as_ref(),
                layer.wk.as_ref(),
                layer.wv.as_ref(),
                layer.wo.as_ref(),
            ]
            .into_iter()
            .flatten()
            {
                names.push(w.name().to_string());
            }
        }
        let mut model = InklingModel::new(inst, passes).expect("inkling model");
        let prompt = [3i32, 7, 11, 5, 2, 9, 4, 8];
        let session = crate::taps::begin_with_moments(&names, 16);
        model.prefill(&prompt).expect("prefill");
        let captured = session.finish();

        let pre_wq = &model.instance.layers[0].wq.as_ref().unwrap().name();
        let pre_m = captured.moments(pre_wq).expect("pre-loop wq moment");
        assert_eq!(pre_m.rows, prompt.len() as u64, "pre-loop runs once");

        let loop_layer = &model.instance.layers[loop_start];
        let want_loop_rows = (prompt.len() * passes) as u64;
        for w in [
            loop_layer.wq.as_ref().unwrap(),
            loop_layer.wk.as_ref().unwrap(),
            loop_layer.wv.as_ref().unwrap(),
            loop_layer.wo.as_ref().unwrap(),
        ] {
            let m = captured
                .moments(w.name())
                .unwrap_or_else(|| panic!("loop layer {} lost its Hessian", w.name()));
            assert_eq!(
                m.rows,
                want_loop_rows,
                "loop layer {} must accumulate all {passes} passes",
                w.name()
            );
        }
    }

    #[test]
    fn adaptive_diagnostics_and_fixed_modes_match_reference_bit_for_bit() {
        let prompt = [3i32, 7, 11, 5, 2];
        let decode = [9i32, 4, 8, 6];

        let mut ref_model = InklingModel::new(load_tiny_instance(64), 3).expect("ref 3");
        ref_model.prefill(&prompt).expect("prefill ref");
        let mut ref_logits = Vec::new();
        for &tok in &decode {
            ref_logits.push(ref_model.forward_token(tok).expect("ref tok"));
        }

        let mut diag_model = InklingModel::new(load_tiny_instance(64), 3).expect("diag 3");
        diag_model.prefill(&prompt).expect("prefill diag");
        for (i, &tok) in decode.iter().enumerate() {
            let d = diag_model.forward_token_diagnostics(tok).expect("diag tok");
            assert_eq!(d.exit_logits.len(), 3);
            assert_eq!(d.direct_lens_logits.len(), 3);
            assert_eq!(
                d.exit_logits[2]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                ref_logits[i]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                "step {i}: diagnostics final pass must be bit-identical to forward_token"
            );
        }

        let mut adapt3 = InklingModel::new(load_tiny_instance(64), 3).expect("adapt 3");
        adapt3.prefill(&prompt).expect("prefill adapt3");
        for (i, &tok) in decode.iter().enumerate() {
            let r = adapt3
                .forward_token_adaptive(tok, AdaptiveExitRule::Fixed(3), KvSkipPolicy::MaskedSkip)
                .expect("adapt3 tok");
            assert_eq!(r.executed_passes, 3);
            assert_eq!(
                r.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                ref_logits[i]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                "step {i}: Fixed(3) must match forward_token"
            );
        }

        let mut ref1 = InklingModel::new(load_tiny_instance(64), 1).expect("ref 1");
        let mut adapt1 = InklingModel::new(load_tiny_instance(64), 3).expect("adapt 1");
        for (i, &tok) in prompt.iter().chain(&decode).enumerate() {
            let want = ref1.forward_token(tok).expect("ref1 tok");
            let got = adapt1
                .forward_token_adaptive(
                    tok,
                    AdaptiveExitRule::Fixed(1),
                    KvSkipPolicy::CopyForwardShift,
                )
                .expect("adapt1 tok");
            assert_eq!(got.executed_passes, 1);
            assert_eq!(
                got.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "step {i}: Fixed(1) from position 0 must match 1-pass forward_token"
            );
        }

        // Mixed-depth KV policy smoke & discrimination check.
        let schedule = [3usize, 1, 2, 1, 3, 2];
        let mut policy_outputs = Vec::new();
        for policy in [
            KvSkipPolicy::CopyForwardShift,
            KvSkipPolicy::CopyForwardFull,
            KvSkipPolicy::MaskedSkip,
            KvSkipPolicy::UnmaskedSkip,
        ] {
            let mut m = InklingModel::new(load_tiny_instance(64), 3).expect("mixed");
            m.prefill(&prompt).expect("prefill mixed");
            let mut last = Vec::new();
            for (&d, &tok) in schedule.iter().zip([9i32, 4, 8, 6, 3, 7].iter()) {
                let r = m
                    .forward_token_adaptive(tok, AdaptiveExitRule::Fixed(d), policy)
                    .expect("mixed step");
                assert_eq!(r.executed_passes, d);
                assert!(r.logits.iter().all(|v| v.is_finite()));
                last = r.logits;
            }
            policy_outputs.push(last);
        }
        // MaskedSkip and UnmaskedSkip must differ on later full-pass tokens.
        assert_ne!(
            policy_outputs[2], policy_outputs[3],
            "MaskedSkip must diverge from UnmaskedSkip when skipped tokens precede a 3-pass token"
        );
    }

    #[test]
    fn adaptive_rules_non_exiting_match_reference_and_triggering_exit_early() {
        let prompt = [3i32, 7, 11, 5];
        let decode = [9i32, 4, 8];

        let mut ref_model = InklingModel::new(load_tiny_instance(64), 3).expect("ref 3");
        ref_model.prefill(&prompt).expect("prefill ref");
        let ref_logits: Vec<Vec<f32>> = decode
            .iter()
            .map(|&tok| ref_model.forward_token(tok).expect("ref tok"))
            .collect();

        // Thresholds that never trigger early exit must run all 3 passes and
        // match `forward_token` bit-for-bit, including rules that run
        // speculative probes and roll back post-loop conv states.
        let never_exit_rules = [
            AdaptiveExitRule::ResidualRelL2 {
                p1_max: 0.0,
                p2_max: 0.0,
            },
            AdaptiveExitRule::ResidualCosine {
                p1_min: 2.0,
                p2_min: 2.0,
            },
            AdaptiveExitRule::PooledRelL2 {
                p1_max: 0.0,
                p2_max: 0.0,
            },
            AdaptiveExitRule::MsgGateDelta {
                p1_max: 0.0,
                p2_max: 0.0,
            },
            AdaptiveExitRule::DirectLogitMargin {
                p1_min: f32::INFINITY,
                p2_min: f32::INFINITY,
            },
            AdaptiveExitRule::DirectLogitAgree {
                p1_min: f32::INFINITY,
                p2_min: f32::INFINITY,
            },
            AdaptiveExitRule::PostLoopMargin {
                p1_min: f32::INFINITY,
                p2_min: f32::INFINITY,
            },
        ];
        for rule in never_exit_rules {
            let mut m = InklingModel::new(load_tiny_instance(64), 3).expect("model");
            m.prefill(&prompt).expect("prefill");
            for (i, &tok) in decode.iter().enumerate() {
                let r = m
                    .forward_token_adaptive(tok, rule, KvSkipPolicy::MaskedSkip)
                    .expect("step");
                assert_eq!(r.executed_passes, 3, "rule {rule:?} step {i}");
                assert_eq!(
                    r.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    ref_logits[i]
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    "rule {rule:?} step {i}: non-exiting path must match forward_token"
                );
            }
        }

        // Permissive pass-1 thresholds must exit after pass 1 with finite logits.
        let exit_p1_rules = [
            AdaptiveExitRule::ResidualRelL2 {
                p1_max: 1e6,
                p2_max: 0.0,
            },
            AdaptiveExitRule::ResidualCosine {
                p1_min: -2.0,
                p2_min: 2.0,
            },
            AdaptiveExitRule::PooledRelL2 {
                p1_max: 1e6,
                p2_max: 0.0,
            },
            AdaptiveExitRule::MsgGateDelta {
                p1_max: 1e6,
                p2_max: 0.0,
            },
            AdaptiveExitRule::DirectLogitMargin {
                p1_min: 1e-9,
                p2_min: 0.0,
            },
            AdaptiveExitRule::PostLoopMargin {
                p1_min: 1e-9,
                p2_min: 0.0,
            },
        ];
        for rule in exit_p1_rules {
            let mut m = InklingModel::new(load_tiny_instance(64), 3).expect("model");
            m.prefill(&prompt).expect("prefill");
            let r = m
                .forward_token_adaptive(decode[0], rule, KvSkipPolicy::MaskedSkip)
                .expect("step");
            assert_eq!(r.executed_passes, 1, "rule {rule:?} should exit at pass 1");
            assert!(r.logits.iter().all(|v| v.is_finite()));
        }

        // Permissive pass-2 thresholds (pass-1 disabled) must exit after pass 2.
        let exit_p2_rules = [
            AdaptiveExitRule::ResidualRelL2 {
                p1_max: 0.0,
                p2_max: 1e6,
            },
            AdaptiveExitRule::ResidualCosine {
                p1_min: 2.0,
                p2_min: -2.0,
            },
            AdaptiveExitRule::PooledRelL2 {
                p1_max: 0.0,
                p2_max: 1e6,
            },
            AdaptiveExitRule::MsgGateDelta {
                p1_max: 0.0,
                p2_max: 1e6,
            },
            AdaptiveExitRule::DirectLogitMargin {
                p1_min: 0.0,
                p2_min: 1e-9,
            },
            AdaptiveExitRule::PostLoopMargin {
                p1_min: 0.0,
                p2_min: 1e-9,
            },
        ];
        for rule in exit_p2_rules {
            let mut m = InklingModel::new(load_tiny_instance(64), 3).expect("model");
            m.prefill(&prompt).expect("prefill");
            let r = m
                .forward_token_adaptive(decode[0], rule, KvSkipPolicy::MaskedSkip)
                .expect("step");
            assert_eq!(r.executed_passes, 2, "rule {rule:?} should exit at pass 2");
            assert!(r.logits.iter().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn adaptive_masked_skip_preserves_validity_across_checkpoint_and_prefill() {
        let prompt = [3i32, 7, 11];
        let mut m = InklingModel::new(load_tiny_instance(64), 3).expect("model");
        m.prefill(&prompt).expect("prefill");
        m.forward_token_adaptive(9, AdaptiveExitRule::Fixed(1), KvSkipPolicy::MaskedSkip)
            .expect("skip tok");
        let saved_pos = m.position();
        m.checkpoint();

        // Advance with a second turn prefill and full-pass decode, then rewind
        // and verify re-running produces bit-identical logits.
        let turn2_prefill_a = m.prefill(&[4, 8]).expect("turn2 prefill a");
        let turn2_dec_a = m.forward_token(6).expect("turn2 dec a");

        assert!(m.rewind(saved_pos), "rewind to checkpoint");
        let turn2_prefill_b = m.prefill(&[4, 8]).expect("turn2 prefill b");
        let turn2_dec_b = m.forward_token(6).expect("turn2 dec b");

        assert_eq!(
            turn2_prefill_a
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            turn2_prefill_b
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "turn-2 prefill must match bit-for-bit after checkpoint rewind"
        );
        assert_eq!(
            turn2_dec_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            turn2_dec_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "turn-2 decode must match bit-for-bit after checkpoint rewind"
        );
    }
}
