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

/// Shortest shared token prefix worth copying KV rows for.
const PREFIX_CACHE_MIN_TOKENS: usize = 8;

/// One cached KV prefix plus the tokens it covers.
///
/// For attention-only models without sliding windows, `exact_only` is `false`
/// and any shared prefix of `tokens` can be sliced out of `caches`. For
/// recurrent, QSA-indexed, or sliding-window models, `exact_only` is `true`
/// and the entry carries the exact `CpuCheckpoint`, QSA blocks, and ring KV
/// snapshot at `tokens.len()`, reusable by any prompt that starts with
/// `tokens`.
struct PrefixEntry {
    tokens: Vec<i32>,
    caches: Vec<AttnCache>,
    recurrent: Option<CpuCheckpoint>,
    qsa_blocks: Vec<(usize, Vec<f32>)>,
    exact_only: bool,
}

/// Caches KV and recurrent/QSA prefix snapshots across recent prompts under an
/// LRU token budget so concurrent batch sequences sharing a cached system
/// prompt, tool schema, or prior turn copy state instead of prefilling again.
///
/// Attention-only non-windowed models match any common prefix length;
/// recurrent, QSA-indexed, and sliding-window models match exact cached
/// prefix boundaries where their state was snapshotted.
///
/// shortcut: CPU batch path only; CUDA concurrent-admission prefix sharing
/// lives in the CUDA batch driver.
pub struct PrefixCache {
    max_tokens: usize,
    /// Entries ordered from least-recently-used (`entries[0]`) to
    /// most-recently-used (`entries.last()`).
    entries: Vec<PrefixEntry>,
}

impl PrefixCache {
    /// A cache holding at most `max_tokens` prefix positions across all
    /// entries. Zero disables it.
    pub fn new(max_tokens: usize) -> Self {
        Self {
            max_tokens,
            entries: Vec::new(),
        }
    }

    /// True when this model carries recurrent, QSA, or sliding-window state
    /// that can only be restored at an exact snapshot boundary.
    fn needs_exact_snapshot(model: &DenseModel) -> bool {
        model.needs_checkpoint() || model.instance.layers.iter().any(|l| l.attn_window > 0)
    }

    /// Total number of tokens stored across all cached prefixes.
    pub fn cached_tokens(&self) -> usize {
        self.entries.iter().map(|entry| entry.tokens.len()).sum()
    }

    /// Number of distinct prefix entries currently cached.
    pub fn entry_count(&self) -> usize {
        self.entries.len()
    }

    /// A fresh sequence seeded with the longest shared prefix of `ids` across
    /// all cached entries, and the number of tokens that prefix covers.
    /// Promotes the matched entry to most-recently-used. Returns `None` when
    /// no entry shares enough tokens (or, for recurrent/QSA/windowed models,
    /// no entry matches an exact prefix boundary).
    pub fn seed(&mut self, model: &DenseModel, ids: &[i32]) -> Option<(SequenceState, usize)> {
        if self.max_tokens == 0 {
            return None;
        }
        let max_reusable = ids.len().saturating_sub(1);
        if max_reusable < PREFIX_CACHE_MIN_TOKENS {
            return None;
        }
        let exact_only = Self::needs_exact_snapshot(model);
        // Pick the longest reusable match, breaking ties in favour of the more
        // recently used entry (higher index).
        let mut best: Option<(usize, usize)> = None;
        for (idx, entry) in self.entries.iter().enumerate() {
            if entry.exact_only != exact_only {
                continue;
            }
            let len = if entry.exact_only {
                let n = entry.tokens.len();
                if n <= max_reusable && ids.starts_with(&entry.tokens) {
                    n
                } else {
                    0
                }
            } else {
                let common = entry
                    .tokens
                    .iter()
                    .zip(ids)
                    .take_while(|(a, b)| a == b)
                    .count();
                // At least one prompt token must still run, because its logits
                // are the first sample.
                common.min(max_reusable)
            };
            if len >= PREFIX_CACHE_MIN_TOKENS && best.is_none_or(|(_, best_len)| len >= best_len) {
                best = Some((idx, len));
            }
        }
        let (idx, len) = best?;
        // Promote the matched entry to MRU (back of `entries`).
        let last = self.entries.len() - 1;
        if idx != last {
            let entry = self.entries.remove(idx);
            self.entries.push(entry);
        }
        let entry = self.entries.last()?;
        let mut seq = SequenceState::new(model);
        for (dst, src) in seq.caches.iter_mut().zip(entry.caches.iter()) {
            if src.cache_len() == 0 {
                continue;
            }
            let copy_len = if entry.exact_only {
                src.cache_len().min(len)
            } else {
                len
            };
            let positions: Vec<usize> = (0..copy_len).collect();
            src.gather(&positions, dst).ok()?;
        }
        if entry.exact_only {
            if let Some(recurrent) = &entry.recurrent {
                seq.recurrent = recurrent.clone();
            }
            seq.qsa_blocks = entry.qsa_blocks.clone();
        }
        seq.pos = len;
        seq.recurrent.pos = len;
        Some((seq, len))
    }

    fn build_entry(
        &self,
        caches: &[&AttnCache],
        ids: &[i32],
        want: usize,
        recurrent: Option<CpuCheckpoint>,
        qsa_blocks: Vec<(usize, Vec<f32>)>,
        exact_only: bool,
    ) -> Option<PrefixEntry> {
        let mut out = Vec::with_capacity(caches.len());
        for src in caches {
            let copy_len = src.cache_len().min(want);
            let mut dst = AttnCache::new(src.dtype(), src.kv_stride(), copy_len);
            if copy_len > 0 {
                let positions: Vec<usize> = (0..copy_len).collect();
                if src.gather(&positions, &mut dst).is_err() {
                    return None;
                }
            }
            out.push(dst);
        }
        Some(PrefixEntry {
            tokens: ids[..want].to_vec(),
            caches: out,
            recurrent,
            qsa_blocks,
            exact_only,
        })
    }

    /// Insert or upgrade a cached prefix while keeping total cached tokens
    /// within `self.max_tokens` via LRU eviction.
    fn capture_from(
        &mut self,
        caches: &[&AttnCache],
        ids: &[i32],
        reused: usize,
        recurrent: Option<CpuCheckpoint>,
        qsa_blocks: Vec<(usize, Vec<f32>)>,
        exact_only: bool,
    ) {
        if exact_only {
            let want = ids.len();
            if want < PREFIX_CACHE_MIN_TOKENS || want > self.max_tokens {
                return;
            }
            if self
                .entries
                .iter()
                .any(|entry| entry.exact_only && entry.tokens == ids)
            {
                return;
            }
            let Some(entry) = self.build_entry(caches, ids, want, recurrent, qsa_blocks, true)
            else {
                return;
            };
            while !self.entries.is_empty()
                && self.cached_tokens() + entry.tokens.len() > self.max_tokens
            {
                self.entries.remove(0);
            }
            self.entries.push(entry);
            return;
        }
        let want = ids.len().min(self.max_tokens);
        if want < PREFIX_CACHE_MIN_TOKENS {
            return;
        }
        // If this request already hit the cache, only upgrade in place when it
        // strictly extends an existing cached prefix; a warm swarm with
        // identical prefix length does not pay a copy per request.
        let upgrade_idx = self.entries.iter().position(|entry| {
            !entry.exact_only && entry.tokens.len() < want && ids.starts_with(&entry.tokens)
        });
        if reused >= PREFIX_CACHE_MIN_TOKENS && upgrade_idx.is_none() {
            return;
        }
        let Some(entry) = self.build_entry(caches, ids, want, None, Vec::new(), false) else {
            return;
        };
        if let Some(idx) = upgrade_idx {
            self.entries.remove(idx);
        }
        while !self.entries.is_empty()
            && self.cached_tokens() + entry.tokens.len() > self.max_tokens
        {
            self.entries.remove(0);
        }
        self.entries.push(entry);
    }

    /// Capture this prompt's prefix from a batch sequence, after it has been
    /// prefilled into `seq`. Keeps existing entries up to `max_tokens` total
    /// tokens (evicting least-recently-used entries on overflow) and skips
    /// redundant copies on warm hits.
    pub fn observe(&mut self, model: &DenseModel, seq: &SequenceState, ids: &[i32], reused: usize) {
        if self.max_tokens == 0 {
            return;
        }
        let exact_only = Self::needs_exact_snapshot(model);
        let caches: Vec<&AttnCache> = seq.caches.iter().collect();
        let (recurrent, qsa_blocks) = if exact_only {
            (Some(seq.recurrent.clone()), seq.qsa_blocks.clone())
        } else {
            (None, Vec::new())
        };
        self.capture_from(&caches, ids, reused, recurrent, qsa_blocks, exact_only);
    }

    /// Capture this prompt's prefix from the live model after a solo prefill,
    /// so a request that joined mid-generation reuses the same prefix.
    pub fn observe_live(&mut self, model: &DenseModel, ids: &[i32], reused: usize) {
        if self.max_tokens == 0 {
            return;
        }
        let exact_only = Self::needs_exact_snapshot(model);
        let caches: Vec<&AttnCache> = model
            .instance
            .layers
            .iter()
            .map(|layer| &layer.attn_cache)
            .collect();
        let (recurrent, qsa_blocks) = if exact_only {
            let mut snap = model.snapshot();
            snap.ring_kv.clear();
            let qsa = model
                .instance
                .layers
                .iter()
                .enumerate()
                .filter_map(|(i, l)| l.qsa_indexer.as_ref().map(|idx| (i, idx.blocks.clone())))
                .collect();
            (Some(snap), qsa)
        } else {
            (None, Vec::new())
        };
        self.capture_from(&caches, ids, reused, recurrent, qsa_blocks, exact_only);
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
        if model.batch.is_none()
            || model.instance.per_layer_inputs.is_some()
            || model.instance.input_affine.is_some()
            || model.instance.latent_loop.is_some()
            || model.instance.mistral5.is_some()
        {
            return false;
        }
        let streams = matches!(model.instance.head_input, HeadInput::Streams(_));
        !model.instance.layers.iter().any(|l| {
            l.mamba.is_some()
                || l.cca.is_some()
                || l.zaya_moe.is_some()
                || l.gdp.is_some()
                || l.single_sublayer
                || l.post_attn_residual_scale.is_some()
                || l.post_mlp_residual_scale.is_some()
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
