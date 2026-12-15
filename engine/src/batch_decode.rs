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
    /// Each indexed layer's compressed QSA keys. A checkpoint keeps only the
    /// indexer tail, because rolling back within one sequence never changes a
    /// completed block; another sequence's blocks are all different, so each
    /// sequence owns its own.
    pub(crate) qsa_blocks: Vec<(usize, Vec<f32>)>,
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
        let qsa_blocks = model
            .instance
            .layers
            .iter()
            .enumerate()
            .filter(|(_, layer)| layer.qsa_indexer.is_some())
            .map(|(i, _)| (i, Vec::new()))
            .collect();
        Self {
            pos: 0,
            caches,
            recurrent,
            qsa_blocks,
        }
    }

    // Detach a running sequence when another request joins it. Swap the
    // caches out before taking the recurrent snapshot to avoid copying rings.
    pub fn take_from(model: &mut DenseModel) -> Self {
        let mut seq = Self::new(model);
        seq.swap_with(model);
        seq.pos = model.pos;
        seq.recurrent = model.snapshot();
        seq.recurrent.ring_kv.clear();
        model.reset();
        seq
    }

    /// Exchange this sequence's KV caches and QSA blocks with the model's.
    /// Called once to enter and once to leave, so both directions are the
    /// same pointer swaps.
    fn swap_with(&mut self, model: &mut DenseModel) {
        for (layer, seq_cache) in model.instance.layers.iter_mut().zip(self.caches.iter_mut()) {
            std::mem::swap(&mut layer.attn_cache, seq_cache);
        }
        for (i, blocks) in &mut self.qsa_blocks {
            if let Some(indexer) = &mut model.instance.layers[*i].qsa_indexer {
                std::mem::swap(&mut indexer.blocks, blocks);
            }
        }
    }

    /// Run `f` on `model` as if it held only this sequence: its caches, its
    /// recurrent state and its position, all handed back afterwards.
    pub(crate) fn run_alone<T>(
        &mut self,
        model: &mut DenseModel,
        f: impl FnOnce(&mut DenseModel) -> T,
    ) -> T {
        self.swap_with(model);
        restore_layers(&mut model.instance.layers, &self.recurrent);
        let saved_pos = model.pos;
        model.pos = self.pos;

        let result = f(model);

        let mut snap = model.snapshot();
        snap.ring_kv.clear();
        self.recurrent = snap;
        self.pos = model.pos;
        model.pos = saved_pos;
        self.swap_with(model);
        result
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
        for (_, blocks) in &mut self.qsa_blocks {
            blocks.clear();
        }
    }

    /// Rewind position to `pos` (valid when no recurrent/ring state is present).
    pub fn rewind(&mut self, pos: usize) -> bool {
        if pos > self.pos || self.recurrent.has_recurrent_state() {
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
    /// True when `model` supports continuous batching: attention (including
    /// sliding-window rings and indexed attention), short-conv, Gated DeltaNet,
    /// residual streams with n-gram blocks, and dense or routed FFNs.
    pub fn supports(model: &DenseModel) -> bool {
        if model.batch.is_none() || model.instance.per_layer_inputs.is_some() {
            return false;
        }
        let streams = matches!(model.instance.head_input, HeadInput::Streams(_));
        !model.instance.layers.iter().any(|l| {
            l.mamba.is_some()
                || l.per_layer_input.is_some()
                || l.parallel_moe.is_some()
                || l.round_activations_bf16
                || l.layer_scale != 1.0
                || (l.single_norms().is_none() && !streams)
        })
    }

    /// Build a continuous batcher over `model`.
    pub fn new(model: DenseModel) -> Result<Self, ForwardError> {
        if !Self::supports(&model) {
            return Err(ForwardError::Unsupported {
                tensor: "continuous_batcher".to_string(),
                message: "continuous batching needs batch scratch, and runs no Mamba, per-layer input, Gemma 4 MoE, bf16-rounded or layer-scaled layers".to_string(),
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

        seq.run_alone(model, |model| model.prefill(tokens))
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
