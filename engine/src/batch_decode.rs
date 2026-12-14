//! Continuous batching (`B > 1` concurrent sequences) for dense models.
//!
//! Each active sequence owns a [`SequenceState`] holding its current context
//! position and per-layer [`AttnCache`]. Calling [`ContinuousBatcher::step_batch`]
//! runs all active sequences' next tokens together through the shared weight
//! projections (`Q/K/V`, `O`, `FFN`, `lm_head`), reading each weight matrix once
//! per batch while attending each sequence against its own KV cache at its own
//! position.

use crate::forward::{
    CpuCheckpoint, ForwardError, Model as DenseModel, restore_layers, shape_error,
};
use crate::kv::AttnCache;
use crate::prefill;
use crate::runtime::HeadInput;

/// Per-sequence KV cache, recurrent state, and position for continuous batching.
pub struct SequenceState {
    pub(crate) pos: usize,
    pub(crate) caches: Vec<AttnCache>,
    pub(crate) recurrent: CpuCheckpoint,
}

impl SequenceState {
    /// Allocate an empty sequence state sized for `model`'s layers.
    pub fn new(model: &DenseModel) -> Self {
        let caches = model
            .instance
            .layers
            .iter()
            .map(|layer| {
                AttnCache::new(
                    layer.attn_cache.dtype(),
                    layer.attn_cache.kv_stride(),
                    layer.attn_cache.cache_len(),
                )
            })
            .collect();
        let recurrent = CpuCheckpoint::zeroed_for(&model.instance);
        Self {
            pos: 0,
            caches,
            recurrent,
        }
    }

    pub fn position(&self) -> usize {
        self.pos
    }

    /// Clear position, recurrent state, and all per-layer KV caches.
    pub fn reset(&mut self) {
        self.pos = 0;
        self.recurrent.clear();
        for cache in &mut self.caches {
            *cache = AttnCache::new(cache.dtype(), cache.kv_stride(), cache.cache_len());
        }
    }

    /// Rewind position to `pos` (valid when no recurrent/ring state is present).
    pub fn rewind(&mut self, pos: usize) -> bool {
        if pos > self.pos || !self.recurrent.short_conv.is_empty() {
            return false;
        }
        self.pos = pos;
        true
    }
}

/// Drives `B` concurrent sequences through one shared dense model instance.
pub struct ContinuousBatcher {
    model: DenseModel,
}

impl ContinuousBatcher {
    /// True when `model` supports continuous batching (attention, sliding-window
    /// ring KV, short-conv, dense FFN, and MoE layers).
    pub fn supports(model: &DenseModel) -> bool {
        if model.batch.is_none()
            || model.instance.per_layer_inputs.is_some()
            || !matches!(model.instance.head_input, HeadInput::Norm(_))
        {
            return false;
        }
        !model.instance.layers.iter().any(|l| {
            l.delta_net.is_some()
                || l.mamba.is_some()
                || l.ngram_embed.is_some()
                || l.qsa_indexer.is_some()
                || l.per_layer_input.is_some()
                || l.parallel_moe.is_some()
                || l.round_activations_bf16
                || l.fused_q_gate
                || l.layer_scale != 1.0
                || l.single_norms().is_none()
        })
    }

    /// Build a continuous batcher over `model`.
    pub fn new(model: DenseModel) -> Result<Self, ForwardError> {
        if !Self::supports(&model) {
            return Err(ForwardError::Unsupported {
                tensor: "continuous_batcher".to_string(),
                message: "continuous batching requires attention, ring-KV, or short-conv layers with batch scratch enabled".to_string(),
            });
        }
        Ok(Self { model })
    }

    pub fn model(&self) -> &DenseModel {
        &self.model
    }

    pub fn model_mut(&mut self) -> &mut DenseModel {
        &mut self.model
    }

    pub fn into_model(self) -> DenseModel {
        self.model
    }

    pub fn max_batch(&self) -> usize {
        self.model.max_batch
    }

    pub fn max_context(&self) -> usize {
        self.model.max_context()
    }

    /// Prefill `tokens` into `seq` using `model`, returning the final token's
    /// logits.
    pub fn prefill_on(
        model: &mut DenseModel,
        seq: &mut SequenceState,
        tokens: &[i32],
    ) -> Result<Vec<f32>, ForwardError> {
        if seq.caches.len() != model.instance.layers.len() {
            return Err(shape_error(
                "sequence_state",
                format!(
                    "expected {} layer caches, got {}",
                    model.instance.layers.len(),
                    seq.caches.len()
                ),
            ));
        }

        // Swap `seq.caches` into `model.instance.layers` and restore recurrent
        // state for the prefill, then snapshot and swap back unconditionally.
        for (layer, seq_cache) in model.instance.layers.iter_mut().zip(seq.caches.iter_mut()) {
            std::mem::swap(&mut layer.attn_cache, seq_cache);
        }
        restore_layers(&mut model.instance.layers, &seq.recurrent);
        let saved_pos = model.pos;
        model.pos = seq.pos;

        let res = model.prefill(tokens);

        let mut snap = model.snapshot();
        snap.ring_kv.clear();
        seq.recurrent = snap;
        seq.pos = model.pos;
        model.pos = saved_pos;
        for (layer, seq_cache) in model.instance.layers.iter_mut().zip(seq.caches.iter_mut()) {
            std::mem::swap(&mut layer.attn_cache, seq_cache);
        }

        res
    }

    /// Advance `seqs` by one token each (`tokens[i]` for `seqs[i]`) in a single
    /// batched forward pass on `model`, returning one logits vector per sequence.
    pub fn step_on(
        model: &mut DenseModel,
        seqs: &mut [&mut SequenceState],
        tokens: &[i32],
    ) -> Result<Vec<Vec<f32>>, ForwardError> {
        prefill::decode_batch(model, seqs, tokens)
    }

    /// Prefill `tokens` into `seq`, returning the final token's logits.
    pub fn prefill_sequence(
        &mut self,
        seq: &mut SequenceState,
        tokens: &[i32],
    ) -> Result<Vec<f32>, ForwardError> {
        Self::prefill_on(&mut self.model, seq, tokens)
    }

    /// Advance `seqs` by one token each (`tokens[i]` for `seqs[i]`) in a single
    /// batched forward pass, returning one logits vector per sequence.
    pub fn step_batch(
        &mut self,
        seqs: &mut [&mut SequenceState],
        tokens: &[i32],
    ) -> Result<Vec<Vec<f32>>, ForwardError> {
        Self::step_on(&mut self.model, seqs, tokens)
    }
}
