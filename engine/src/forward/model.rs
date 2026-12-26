//! The loaded decoder model and its per-token forward state.

use super::{
    BlockWithStreams, CpuCheckpoint, Dims, ForwardConfig, ForwardError, LatentLoopState,
    MAX_CPU_CHECKPOINTS, ResidualTarget, STREAMS_REFUSED, Scratch, Sublayer, add_residual,
    apply_post_residual, attention, attn_params, delta_net, embed_row, exact_gelu_tanh_f64,
    exact_silu_f64, ffn, finish_logits, gdp_layer, mamba, matvec, matvec_group, moe,
    residual_scale, restore_layers, round_bf16, round_bf16_in_place, scale_embeddings, shape_error,
    short_conv, streams, unsupported, validate, validate_prompt_embeds, zaya_moe_layer,
};
use rayon::prelude::*;

use mantle_ops::cca::{affine_residual_mix, affine_scale_bias};
use mantle_ops::elementwise::add;
use mantle_ops::norm::rms_norm;

use crate::prefill::{BatchScratch, PrefillStats};
use crate::profile::{self, Phase};
use crate::runtime::{HiddenTaps, Instance, LoopKvMode, TraceSink};

/// A loaded dense decoder plus its reusable per-token state.
pub struct Model {
    pub(crate) instance: Instance,
    pub(crate) config: ForwardConfig,
    pub(crate) dims: Dims,
    pub(crate) scratch: Scratch,
    pub(crate) pos: usize,
    /// Signed offset `next_rope_pos - kv_pos` applied to 1D decode RoPE after a
    /// 3D MRoPE prefill.
    pub(crate) rope_delta: isize,
    /// Exclusive KV end position of the most recent multimodal MRoPE prefill.
    pub(crate) multimodal_prefill_end: usize,
    checkpoints: Vec<CpuCheckpoint>,
    /// `[chunk,width]` buffers for the batched prefill path, sized once from
    /// the chunk capacity. `None` when batched prefill is disabled.
    pub(crate) batch: Option<BatchScratch>,
    pub(crate) max_batch: usize,
    pub(crate) prefill_stats: PrefillStats,
    pub(crate) prefill_fallbacks: u64,
    /// Output-head runs, which is how a caller counts vocabulary projections
    /// rather than timing them.
    pub(crate) lm_head_runs: u64,
    /// Opt-in hidden-tap capture for the current forward.
    pub(crate) hidden_taps: HiddenTaps,
    /// The last [`Self::forward_block`], held until [`Self::commit_block`]
    /// says how much of it to keep.
    pending_block: Option<PendingBlock>,
    /// Optional SpeCache 1-bit/2-bit key proxy + sparse exact-KV controller.
    /// `None` on the standard dense path.
    pub(crate) specache: Option<crate::specache::SpecacheState>,
    /// Reusable per-layer side caches for prefix-free and guided continuous
    /// blocks (`block_without_prefix`, `block_guided`), avoiding per-step
    /// allocations.
    pub(crate) isolated_caches: Vec<crate::kv::AttnCache>,
    /// Per-visit runtime state for latent-looped decoders (`None` on flat
    /// single-pass decoders).
    pub(crate) latent_loop: Option<LatentLoopState>,
}

/// What [`Model::commit_block`] needs to keep a prefix of a verify block.
pub(super) struct PendingBlock {
    start: usize,
    tokens: Vec<i32>,
    /// Recurrent and ring-KV state before the block, taken only when moving
    /// the position back would leave that state wrong.
    before: Option<CpuCheckpoint>,
}

impl Model {
    /// Validate every weight the dense path reads and allocate the scratch
    /// buffers. The instance is consumed because the model owns the caches.
    pub fn new(instance: Instance) -> Result<Self, ForwardError> {
        let config = ForwardConfig::from_instance(&instance);
        Self::with_config(instance, config)
    }

    pub fn with_config(
        instance: Instance,
        mut config: ForwardConfig,
    ) -> Result<Self, ForwardError> {
        let dims = validate(&instance)?;
        let mut scratch = Scratch::new(dims);
        let latent_loop = if let Some(lp_cfg) = &instance.config.latent_loop {
            let passes = config.loop_passes.unwrap_or(lp_cfg.default_loops);
            let kv_mode = config.loop_kv_mode.unwrap_or(lp_cfg.kv_mode);
            Some(LatentLoopState::new(
                &instance,
                lp_cfg,
                passes,
                kv_mode,
                &mut scratch,
            )?)
        } else {
            None
        };
        let max_batch = if config.prefill_max_batch > 0 {
            config.prefill_max_batch.clamp(1, 4096)
        } else {
            crate::prefill::env_max_batch()
        };
        let batch = if config.prefill_enabled && crate::prefill::env_enabled() {
            BatchScratch::new(&instance, max_batch)
        } else {
            None
        };
        config.prefill_kv_split = config.prefill_kv_split && crate::prefill::env_prefill_kv_split();
        config.engram_prefetch = config.engram_prefetch && streams::engram_prefetch_enabled();
        if config.engram_prefetch && dims.streams.ngram_embed > 0 {
            streams::advise_engram_tables(&instance, true);
        }
        Ok(Self {
            instance,
            config,
            dims,
            scratch,
            pos: 0,
            rope_delta: 0,
            multimodal_prefill_end: 0,
            checkpoints: Vec::new(),
            batch,
            max_batch,
            prefill_stats: PrefillStats::default(),
            prefill_fallbacks: 0,
            lm_head_runs: 0,
            hidden_taps: HiddenTaps::default(),
            pending_block: None,
            specache: None,
            isolated_caches: Vec::new(),
            latent_loop,
        })
    }

    /// Enable capture of decoder-layer residual outputs. An empty list disables
    /// capture and releases the buffer.
    pub fn set_hidden_tap_layers(
        &mut self,
        layers: &[i32],
        capacity: usize,
    ) -> Result<(), ForwardError> {
        let layer_count = self.instance.layers.len();
        let hidden = self.dims.hidden;
        if self.has_streams() && !layers.is_empty() {
            return Err(shape_error(
                "hidden taps",
                "a stream model has no single hidden row to tap",
            ));
        }
        self.hidden_taps
            .configure(layers, capacity, layer_count, hidden)
            .map_err(|message| shape_error("hidden taps", message))
    }

    /// The most recent capture. `rows` is authoritative.
    pub fn hidden_taps(&self) -> &HiddenTaps {
        &self.hidden_taps
    }

    pub fn clear_hidden_taps(&mut self) {
        self.hidden_taps = HiddenTaps::default();
    }

    /// Enable or reconfigure SpeCache proxy-guided sparse attention on this
    /// model, preserving already-encoded prefix proxies up to the current
    /// position when compatible.
    pub fn enable_specache(&mut self, config: crate::specache::SpecacheConfig) {
        let pos = self.pos;
        if let Some(sc) = &mut self.specache {
            sc.reconfigure(pos, config);
        } else {
            let dims: Vec<(usize, usize)> = self
                .instance
                .layers
                .iter()
                .map(|l| (l.head_kv, l.attn_cache.kv_stride()))
                .collect();
            self.specache = Some(crate::specache::SpecacheState::for_layers(&dims, config));
        }
    }

    /// Disable SpeCache and return to standard dense attention.
    pub fn disable_specache(&mut self) {
        self.specache = None;
    }

    /// Accumulated SpeCache statistics since the last enable/reconfigure/rewind.
    pub fn specache_stats(&self) -> Option<&crate::specache::SpecacheStats> {
        self.specache.as_ref().map(|s| s.stats())
    }

    /// Rewind both the model position and any attached SpeCache proxy/prefetch
    /// state back to `pos`.
    pub fn rewind_with_specache(&mut self, pos: usize) -> bool {
        let ok = self.rewind(pos);
        if ok && let Some(sc) = &mut self.specache {
            sc.rewind(pos);
        }
        ok
    }

    /// Run a causal 1-token speculative probe for `draft_tok` at `self.pos` to
    /// populate each layer's drafted Top-K prefetch selection, then rewind the
    /// probe slot without advancing `self.pos` or polluting SpeCache metrics.
    pub fn specache_probe_draft(&mut self, draft_tok: i32) -> Result<(), ForwardError> {
        let saved_pos = self.pos;
        if let Some(sc) = &mut self.specache {
            sc.set_draft_probe(true);
        }
        let res = self.forward_token_no_logits(draft_tok, None, false);
        if let Some(sc) = &mut self.specache {
            sc.set_draft_probe(false);
            sc.rewind_probe_slot(saved_pos);
        }
        self.pos = saved_pos;
        res
    }

    /// Clear any pending drafted prefetch selection so the upcoming step falls
    /// back to previous-query (`q_{t-1}`) lookahead.
    pub fn specache_clear_draft(&mut self) {
        if let Some(sc) = &mut self.specache {
            sc.clear_drafted_prefetch();
        }
    }

    /// Move the position counter without touching the caches (used when a
    /// verification block is rolled back).
    pub fn set_position(&mut self, pos: usize) {
        self.pos = pos;
    }

    /// True when mid-history KV excision is supported on this model's caches.
    pub fn can_excise_kv(&self) -> bool {
        !self.needs_checkpoint() && self.specache.is_none() && self.rope_delta == 0
    }

    /// Excise KV rows `[cut_start, cut_end)` from every KV-owning attention layer
    /// without re-prefilling the surviving tail `[cut_end, self.pos)`.
    ///
    /// Preserves at least [`crate::kv::MIN_EXCISE_SINK_TOKENS`] leading sink
    /// tokens and rotates surviving tail keys by `R(-(cut_end - cut_start))`
    /// across layers in parallel. Refuses recurrent, QSA, or sliding-window
    /// ring caches so callers fall back to checkpoint rewind and re-prefill.
    pub fn excise_kv(&mut self, cut_start: usize, cut_end: usize) -> Result<usize, ForwardError> {
        if self.rope_delta != 0 {
            return Err(ForwardError::Unsupported {
                tensor: "excise_kv".to_string(),
                message: "KV excision is not supported with non-zero MRoPE rope_delta".to_string(),
            });
        }
        if !self.can_excise_kv() {
            return Err(shape_error(
                "excise_kv",
                "excision requires unwrapped full-attention caches without recurrent state",
            ));
        }
        if cut_start < crate::kv::MIN_EXCISE_SINK_TOKENS {
            return Err(shape_error(
                "excise_kv",
                format!(
                    "cut_start ({cut_start}) must preserve at least {} attention-sink tokens",
                    crate::kv::MIN_EXCISE_SINK_TOKENS
                ),
            ));
        }
        if cut_start >= cut_end || cut_end > self.pos {
            return Err(shape_error(
                "excise_kv",
                format!(
                    "invalid range [{cut_start}, {cut_end}) for pos {}",
                    self.pos
                ),
            ));
        }
        let delta = cut_end - cut_start;
        let cur_len = self.pos;
        let plans: Vec<Option<(usize, usize, Vec<f64>)>> = (0..self.instance.layers.len())
            .map(|index| {
                let params = attn_params(&self.instance, index);
                if params.kv_idx != index {
                    return None;
                }
                let inv_freq = if params.apply_rope {
                    self.instance.layers[index].rope(&self.instance).0.to_vec()
                } else {
                    Vec::new()
                };
                Some((params.kv_heads, params.head_dim, inv_freq))
            })
            .collect();

        let err: Result<(), String> = self
            .instance
            .layers
            .par_iter_mut()
            .zip(plans.par_iter())
            .try_for_each(|(layer, plan)| {
                let Some((kv_heads, head_dim, inv_freq)) = plan else {
                    return Ok(());
                };
                let shift = if inv_freq.is_empty() {
                    None
                } else {
                    Some(crate::kv::RopeShift {
                        kv_heads: *kv_heads,
                        head_dim: *head_dim,
                        inv_freq,
                        delta: -(delta as isize),
                    })
                };
                layer.attn_cache.excise(cut_start, cut_end, cur_len, shift)
            });
        err.map_err(|msg| shape_error("excise_kv", msg))?;

        self.pos -= delta;
        self.checkpoints.clear();
        self.pending_block = None;
        Ok(delta)
    }

    pub fn instance(&self) -> &Instance {
        &self.instance
    }

    /// Gives the instance back, for changing weights and building a new model
    /// over it: scratch and other derived state are sized from the weights.
    pub fn into_instance(self) -> Instance {
        self.instance
    }

    pub fn config(&self) -> &ForwardConfig {
        &self.config
    }

    /// Toggle lookahead `madvise` prefetching for mmap'd n-gram tables and
    /// update the shard `MADV_RANDOM` / `MADV_NORMAL` advice accordingly.
    pub fn set_engram_prefetch(&mut self, enabled: bool) {
        self.config.engram_prefetch = enabled;
        if self.dims.streams.ngram_embed > 0 {
            streams::advise_engram_tables(&self.instance, enabled);
        }
    }
    pub fn position(&self) -> usize {
        self.pos
    }

    pub fn max_context(&self) -> usize {
        self.instance.max_context
    }

    pub(crate) fn pos(&self) -> usize {
        self.pos
    }

    pub(crate) fn forward_config(&self) -> ForwardConfig {
        self.config
    }

    pub(crate) fn stream_state(&self) -> &[f32] {
        let width = self.dims.streams.streams * self.dims.hidden;
        &self.scratch.streams.state[..width]
    }

    pub(crate) fn qsa_tail(&self, layer_idx: usize) -> Option<Vec<f32>> {
        self.instance
            .layers
            .get(layer_idx)?
            .qsa_indexer
            .as_ref()
            .map(|q| q.tail.clone())
    }

    pub(crate) fn truncate_qsa_layer(
        &mut self,
        layer_idx: usize,
        pos: usize,
        saved_tail: Option<&[f32]>,
    ) {
        if let Some(indexer) = self
            .instance
            .layers
            .get_mut(layer_idx)
            .and_then(|l| l.qsa_indexer.as_deref_mut())
        {
            let keep_blocks = pos / indexer.compress_ratio;
            indexer.blocks.truncate(keep_blocks * indexer.head_dim);
            if let Some(tail) = saved_tail {
                indexer.tail.copy_from_slice(tail);
            }
            indexer.selection.clear();
        }
        self.pos = pos;
    }

    pub(crate) fn forward_from_streams(
        &mut self,
        state: &[f32],
        pos: usize,
        want_logits: bool,
    ) -> Result<Vec<f32>, ForwardError> {
        let width = self.dims.streams.streams * self.dims.hidden;
        if state.len() != width {
            return Err(shape_error(
                "mtp streams",
                format!("got {} elements, want {width}", state.len()),
            ));
        }
        if pos >= self.instance.max_context {
            return Err(ForwardError::ContextExceeded {
                pos,
                max: self.instance.max_context,
            });
        }
        self.pos = pos;
        self.scratch.streams.state[..width].copy_from_slice(state);
        let eps = self.instance.rms_epsilon;
        self.decoder_layer::<dyn TraceSink>(0, 0, pos, 0, None, eps, None)?;
        if !want_logits {
            self.pos = pos + 1;
            return Ok(Vec::new());
        }
        self.output_head()?;
        self.pos = pos + 1;
        Ok(self.scratch.logits.clone())
    }

    pub(crate) fn prefill_capturing_streams(
        &mut self,
        tokens: &[i32],
    ) -> Result<(Vec<f32>, Vec<f32>), ForwardError> {
        crate::prefill::prefill_capturing_streams(self, tokens)
    }

    pub(crate) fn forward_block_capturing_streams(
        &mut self,
        tokens: &[i32],
    ) -> Option<Result<BlockWithStreams, ForwardError>> {
        if tokens.is_empty() || tokens.len() > self.max_context().saturating_sub(self.pos) {
            return None;
        }
        self.pending_block = None;
        let before = self.needs_checkpoint().then(|| self.snapshot());
        let start = self.pos;
        let (rows, streams) = match crate::prefill::forward_tokens_capturing_streams(self, tokens) {
            Ok(pair) => pair,
            Err(err) => return Some(Err(err)),
        };
        self.pending_block = Some(PendingBlock {
            start,
            tokens: tokens.to_vec(),
            before,
        });
        Some(Ok((rows, streams)))
    }

    /// Lowers the context limit; never raises it. The caches grow in pages as
    /// positions arrive, so a lower limit bounds them without reallocating.
    pub(crate) fn limit_context(&mut self, context: usize) {
        self.instance.limit_context(context);
        if let Some(lp) = &mut self.latent_loop {
            lp.limit_context(&self.instance);
        }
    }

    /// Bytes of KV cache this model holds at `context` positions.
    pub fn kv_cache_bytes(&self, context: usize) -> Option<usize> {
        if let Some(lp) = &self.latent_loop {
            return lp.kv_cache_bytes(context);
        }
        self.instance.kv_cache_bytes(context)
    }

    /// Whether SpeCache proxy-guided sparse attention is supported on this model.
    pub fn supports_specache(&self) -> bool {
        self.latent_loop.is_none()
    }

    /// Whether prompt-lookup draft-and-verify is supported on this model.
    pub fn supports_lookup(&self) -> bool {
        self.latent_loop.is_none()
    }

    /// Active recurrent-stage pass count (`1` for flat decoders).
    pub fn loop_passes(&self) -> usize {
        self.latent_loop.as_ref().map_or(1, LatentLoopState::passes)
    }

    /// Active recurrent KV-cache mode, or `None` for flat decoders.
    pub fn loop_kv_mode(&self) -> Option<LoopKvMode> {
        self.latent_loop.as_ref().map(LatentLoopState::kv_mode)
    }

    pub fn vocab_size(&self) -> usize {
        self.dims.vocab
    }

    /// Clear the position. The KV caches are not zeroed: attention only reads
    /// `[start, pos]` and every one of those positions is written by the store
    /// before it is read. The short-conv, DeltaNet and Mamba states *are*
    /// zeroed, because a recurrent block reads them before any store on the
    /// first token of a new sequence.
    pub fn reset(&mut self) {
        self.pos = 0;
        self.rope_delta = 0;
        self.multimodal_prefill_end = 0;
        self.checkpoints.clear();
        self.pending_block = None;
        if let Some(sc) = &mut self.specache {
            sc.rewind(0);
        }
        if let Some(lp) = &mut self.latent_loop {
            lp.reset();
        }
        for layer in &mut self.instance.layers {
            if let Some(conv) = &mut layer.short_conv {
                conv.state.fill(0.0);
            }
            if let Some(delta) = &mut layer.delta_net {
                delta.conv_state.fill(0.0);
                delta.recurrent_state.fill(0.0);
            }
            if let Some(gdp) = &mut layer.gdp {
                gdp.conv_state.fill(0.0);
                gdp.recurrent_state.fill(0.0);
            }
            if let Some(mamba) = &mut layer.mamba {
                mamba.conv_state.fill(0.0);
                mamba.ssm_state.fill(0.0);
            }
            if let Some(cca) = &mut layer.cca {
                cca.reset();
            }
            if let Some(ngram) = &mut layer.ngram_embed {
                ngram.reset();
            }
            if let Some(indexer) = &mut layer.qsa_indexer {
                indexer.reset();
            }
        }
    }

    fn has_non_kv_state(&self) -> bool {
        self.latent_loop.is_some()
            || self.instance.layers.iter().any(|l| {
                l.short_conv.is_some()
                    || l.delta_net.is_some()
                    || l.gdp.is_some()
                    || l.mamba.is_some()
                    || l.cca.is_some()
                    || l.ngram_embed.is_some()
                    || l.qsa_indexer.is_some()
            })
    }

    /// True when any layer carries recurrent, QSA, or sliding-window ring state
    /// that cannot rewind cleanly without a saved checkpoint.
    pub fn needs_checkpoint(&self) -> bool {
        self.has_non_kv_state()
            || self
                .instance
                .layers
                .iter()
                .any(|l| l.attn_window > 0 && l.attn_cache.cache_len() > 0)
    }

    fn has_wrapped_cache(&self) -> bool {
        self.instance.layers.iter().any(|l| {
            let len = l.attn_cache.cache_len();
            len > 0 && self.pos > len
        })
    }

    /// Snapshot mutable recurrent and ring-KV state at the current position.
    pub fn checkpoint(&mut self) {
        let ckpt = self.snapshot();
        let pos = ckpt.pos;
        self.checkpoints.retain(|c| c.pos < pos);
        self.checkpoints.push(ckpt);
        while self.checkpoints.len() > MAX_CPU_CHECKPOINTS {
            self.checkpoints.remove(0);
        }
    }

    /// Copy the recurrent and ring-KV state at the current position.
    pub(crate) fn snapshot(&self) -> CpuCheckpoint {
        let mut short_conv = Vec::new();
        let mut delta_net = Vec::new();
        let mut gdp = Vec::new();
        let mut mamba = Vec::new();
        let mut cca = Vec::new();
        let mut ngram_embed = Vec::new();
        let mut qsa_tail = Vec::new();
        let mut ring_kv = Vec::new();

        for (i, layer) in self.instance.layers.iter().enumerate() {
            if let Some(conv) = &layer.short_conv {
                short_conv.push((i, conv.state.clone()));
            }
            if let Some(delta) = &layer.delta_net {
                delta_net.push((i, delta.conv_state.clone(), delta.recurrent_state.clone()));
            }
            if let Some(g) = &layer.gdp {
                gdp.push((i, g.conv_state.clone(), g.recurrent_state.clone()));
            }
            if let Some(m) = &layer.mamba {
                mamba.push((i, m.conv_state.clone(), m.ssm_state.clone()));
            }
            if let Some(c) = &layer.cca {
                cca.push((i, c.qk_history.clone(), c.delayed_v_state.clone()));
            }
            if let Some(ngram) = &layer.ngram_embed {
                ngram_embed.push((
                    i,
                    ngram.history.clone(),
                    ngram.conv_state.clone(),
                    ngram.eos_token,
                ));
            }
            if let Some(indexer) = &layer.qsa_indexer {
                qsa_tail.push((i, indexer.tail.clone()));
            }
            if layer.attn_window > 0 && layer.attn_cache.cache_len() > 0 {
                ring_kv.push((i, layer.attn_cache.clone()));
            }
        }

        let latent_loop_gdp = self
            .latent_loop
            .as_ref()
            .map_or_else(Vec::new, LatentLoopState::snapshot_gdp);

        CpuCheckpoint {
            pos: self.pos,
            rope_delta: self.rope_delta,
            multimodal_prefill_end: self.multimodal_prefill_end,
            short_conv,
            delta_net,
            gdp,
            latent_loop_gdp,
            mamba,
            cca,
            ngram_embed,
            qsa_tail,
            ring_kv,
        }
    }

    fn restore_checkpoint(&mut self, idx: usize) -> usize {
        let rope_delta = self.checkpoints[idx].rope_delta;
        let multimodal_prefill_end = self.checkpoints[idx].multimodal_prefill_end;
        let pos = restore_layers(&mut self.instance.layers, &self.checkpoints[idx]);
        if let Some(lp) = &mut self.latent_loop {
            lp.restore_gdp(&self.checkpoints[idx].latent_loop_gdp);
        }
        self.pos = pos;
        self.rope_delta = rope_delta;
        self.multimodal_prefill_end = multimodal_prefill_end;
        self.pending_block = None;
        self.checkpoints.truncate(idx + 1);
        if let Some(sc) = &mut self.specache {
            sc.rewind(pos);
        }
        pos
    }

    /// Moves back to `pos` when the KV rows before it are still intact.
    ///
    /// Checkpoints past `pos` belong to the abandoned continuation. Keeping
    /// them would let a later rewind, once a ring cache has wrapped, restore
    /// ring KV from that continuation instead of the current one.
    fn rewind_kv_only(&mut self, pos: usize) {
        self.pos = pos;
        if pos == 0 {
            self.rope_delta = 0;
            self.multimodal_prefill_end = 0;
        }
        self.pending_block = None;
        self.checkpoints.retain(|c| c.pos <= pos);
        if let Some(sc) = &mut self.specache {
            sc.rewind(pos);
        }
    }

    /// Rewind to the highest valid state at or before `pos`, restoring a saved
    /// checkpoint when the model holds recurrent, QSA, or wrapped ring-KV state.
    pub fn rewind_to(&mut self, pos: usize) -> Option<usize> {
        if pos > self.pos {
            return None;
        }
        if !self.has_non_kv_state() && !self.has_wrapped_cache() {
            if pos > 0 && self.rope_delta != 0 && pos < self.multimodal_prefill_end {
                return None;
            }
            self.rewind_kv_only(pos);
            return Some(pos);
        }
        let idx = self.checkpoints.iter().rposition(|c| {
            c.pos <= pos
                && (c.pos == 0 || self.rope_delta == 0 || c.pos >= self.multimodal_prefill_end)
        })?;
        Some(self.restore_checkpoint(idx))
    }

    /// Move back to `pos`, keeping the KV rows before it; the rows after are
    /// overwritten as new positions arrive. Returns `true` for non-recurrent
    /// unwrapped caches or when an exact checkpoint exists at `pos`.
    pub fn rewind(&mut self, pos: usize) -> bool {
        if pos > self.pos {
            return false;
        }
        if pos > 0 && self.rope_delta != 0 && pos < self.multimodal_prefill_end {
            return false;
        }
        if !self.has_non_kv_state() && !self.has_wrapped_cache() {
            self.rewind_kv_only(pos);
            return true;
        }
        if let Some(idx) = self.checkpoints.iter().rposition(|c| c.pos == pos) {
            self.restore_checkpoint(idx);
            if pos == 0 {
                self.rope_delta = 0;
                self.multimodal_prefill_end = 0;
            }
            return true;
        }
        false
    }

    /// Run `tokens` from the current position and return every position's
    /// logits, keeping what [`Self::commit_block`] needs to keep any prefix.
    /// `None` when the block does not fit in the context.
    pub fn forward_block(&mut self, tokens: &[i32]) -> Option<Result<Vec<Vec<f32>>, ForwardError>> {
        if self.latent_loop.is_some()
            || tokens.is_empty()
            || tokens.len() > self.max_context().saturating_sub(self.pos)
        {
            return None;
        }
        self.pending_block = None;
        // Moving the position back undoes KV writes, because later stores
        // overwrite them. It cannot undo a recurrent update or a ring row
        // overwritten inside the window, so those are copied first.
        let before = self.needs_checkpoint().then(|| self.snapshot());
        let start = self.pos;
        let rows = match self.forward_tokens(tokens) {
            Ok(rows) => rows,
            Err(err) => return Some(Err(err)),
        };
        self.pending_block = Some(PendingBlock {
            start,
            tokens: tokens.to_vec(),
            before,
        });
        Some(Ok(rows))
    }

    /// Keep the first `keep` tokens of the last [`Self::forward_block`], so
    /// the next token runs at the block start plus `keep`.
    ///
    /// With recurrent or ring state the snapshot is restored and the kept
    /// tokens run again, since the state after a prefix was never stored.
    pub fn commit_block(&mut self, keep: usize) -> Result<(), ForwardError> {
        let block = self
            .pending_block
            .take()
            .ok_or_else(|| ForwardError::Unsupported {
                tensor: "verify block".to_string(),
                message: "commit without a pending block".to_string(),
            })?;
        if keep > block.tokens.len() || self.pos != block.start + block.tokens.len() {
            return Err(ForwardError::Unsupported {
                tensor: "verify block".to_string(),
                message: format!(
                    "keep {keep} of a {}-token block at {}, model now at {}",
                    block.tokens.len(),
                    block.start,
                    self.pos
                ),
            });
        }
        if keep == block.tokens.len() {
            return Ok(());
        }
        match &block.before {
            None => self.pos = block.start + keep,
            Some(before) => {
                self.pos = restore_layers(&mut self.instance.layers, before);
                if let Some(lp) = &mut self.latent_loop {
                    lp.restore_gdp(&before.latent_loop_gdp);
                }
                if keep > 0 {
                    self.prefill(&block.tokens[..keep])?;
                }
            }
        }
        Ok(())
    }

    /// Run one autoregressive step and return the logits.
    ///
    /// The vector is an owned copy of the logits buffer; the `generate::Model`
    /// trait requires ownership, so this is the one allocation the token loop
    /// cannot avoid.
    pub fn forward_token(&mut self, tok: i32) -> Result<Vec<f32>, ForwardError> {
        self.run_token::<dyn TraceSink>(tok, None, None)
    }

    /// `forward_token` with the position's input row supplied instead of read
    /// from the token embedding, which is how a projected media row reaches the
    /// decoder.
    pub fn forward_token_with_embed(
        &mut self,
        tok: i32,
        input: &[f32],
    ) -> Result<Vec<f32>, ForwardError> {
        self.run_token::<dyn TraceSink>(tok, None, Some(input))
    }

    /// One autoregressive step without the output head: the residual stream,
    /// the caches and the position all advance exactly as [`Self::forward_token`]
    /// leaves them, and the vocabulary projection is not run.
    ///
    /// [`Self::prefill`] uses it for every prompt position whose logits are
    /// thrown away. `input` replaces the position's row when it is `Some`, the
    /// same contract as [`Self::forward_token_with_embed`].
    pub(crate) fn forward_token_no_logits(
        &mut self,
        tok: i32,
        input: Option<&[f32]>,
        prefetch_engram: bool,
    ) -> Result<(), ForwardError> {
        self.forward_token_no_logits_with_rope(tok, input, prefetch_engram, self.rope_delta, None)
    }

    /// One autoregressive step with optional pre-prefetched engram lookahead,
    /// used by the sequential `prefill` fallback on its final prompt token so
    /// a 64-token lookahead window does not re-issue a 1-token prefetch.
    pub(crate) fn forward_token_for_prefill(
        &mut self,
        tok: i32,
        input: Option<&[f32]>,
        prefetch_engram: bool,
        rope_delta: isize,
        pos_3d: Option<[usize; 3]>,
    ) -> Result<Vec<f32>, ForwardError> {
        self.run_token_inner::<dyn TraceSink>(
            tok,
            None,
            input,
            true,
            prefetch_engram,
            rope_delta,
            pos_3d,
        )
    }

    pub(crate) fn forward_token_no_logits_with_rope(
        &mut self,
        tok: i32,
        input: Option<&[f32]>,
        prefetch_engram: bool,
        rope_delta: isize,
        pos_3d: Option<[usize; 3]>,
    ) -> Result<(), ForwardError> {
        self.run_token_inner::<dyn TraceSink>(
            tok,
            None,
            input,
            false,
            prefetch_engram,
            rope_delta,
            pos_3d,
        )?;
        Ok(())
    }

    /// Advance the model through a prompt and return the logits of the final
    /// position.
    ///
    /// Eligible dense and LFM2/LFM3-hybrid models run the prompt as chunks of
    /// at most [`Self::max_batch`] positions through the batched GEMM path.
    /// Everything the gate refuses, and any single token, falls through to the
    /// exact per-token path.
    ///
    /// The KV cache, the short-conv state and the position end where a
    /// token-by-token pass would leave them. On BF16 weights longer than the
    /// 16-row small-batch threshold the batched path is not bit-identical to
    /// the token-by-token path because the two projection kernels differ in
    /// summation order.
    pub fn prefill(&mut self, tokens: &[i32]) -> Result<Vec<f32>, ForwardError> {
        crate::prefill::prefill(self, tokens, None)
    }

    /// `prefill` with per-position input rows.
    ///
    /// `embeds` is parallel to `tokens`: `Some(row)` replaces the token
    /// embedding at that position and `None` keeps it, which is how the media
    /// rows a tower projects are spliced into the prompt. A row count or a row
    /// width that disagrees with the prompt is refused before any position
    /// runs, so a splice that lost a position cannot fall back to text.
    pub fn prefill_embeds(
        &mut self,
        tokens: &[i32],
        embeds: &[Option<Vec<f32>>],
    ) -> Result<Vec<f32>, ForwardError> {
        validate_prompt_embeds(self.dims.hidden, tokens, embeds)?;
        crate::prefill::prefill(self, tokens, Some(embeds))
    }

    /// Prefill a pre-expanded multimodal prompt, applying 3D MRoPE positions
    /// when present and recording `rope_delta` for subsequent 1D decode steps.
    pub fn prefill_multimodal(
        &mut self,
        prompt: &crate::multimodal::ExpandedPrompt,
    ) -> Result<Vec<f32>, ForwardError> {
        validate_prompt_embeds(self.dims.hidden, &prompt.tokens, &prompt.embeds)?;
        if prompt.bidirectional_image_attn {
            return Err(unsupported(
                "prefill_multimodal",
                "bidirectional image attention is not supported by this decoder",
            ));
        }
        if let Some(pos3d) = &prompt.positions_3d {
            if pos3d.len() != prompt.tokens.len() {
                return Err(shape_error(
                    "prompt positions_3d",
                    format!(
                        "{} position(s) for {} token(s)",
                        pos3d.len(),
                        prompt.tokens.len()
                    ),
                ));
            }
            if self.instance.mrope.is_none() {
                return Err(unsupported(
                    "prefill_multimodal",
                    "prompt carries 3D MRoPE positions, but the loaded model has no mrope_section",
                ));
            }
            if self.pos != 0 {
                return Err(unsupported(
                    "prefill_multimodal",
                    "3D MRoPE multimodal prefill must start at position 0",
                ));
            }
        }
        let logits = crate::prefill::prefill_multimodal(self, prompt)?;
        if prompt.positions_3d.is_some() || prompt.rope_delta != 0 {
            self.rope_delta = prompt.rope_delta;
            self.multimodal_prefill_end = self.pos;
        }
        Ok(logits)
    }

    /// Whether a causal batch of `n` tokens would run the batched path.
    pub fn can_batch(&self, n: usize) -> bool {
        crate::prefill::can_batch(self, n)
    }

    /// Every position's logits, in order. Batched when eligible, otherwise the
    /// exact per-token loop.
    pub fn forward_tokens(&mut self, tokens: &[i32]) -> Result<Vec<Vec<f32>>, ForwardError> {
        crate::prefill::forward_tokens(self, tokens)
    }

    /// Describe the most recent [`Self::prefill`] call: whether it ran
    /// batched, how many chunks it used, and why it fell back when it did.
    pub fn prefill_stats(&self) -> &PrefillStats {
        &self.prefill_stats
    }

    /// Number of [`Self::prefill`] calls that took the per-token fallback.
    /// This is the non-silent report for unsupported layer kinds and dtypes.
    pub fn prefill_fallback_count(&self) -> u64 {
        self.prefill_fallbacks
    }

    /// Number of vocabulary projections this model has run. A prompt reports
    /// one per prefill, whatever its length, because only the final position's
    /// logits are kept.
    pub fn lm_head_runs(&self) -> u64 {
        self.lm_head_runs
    }

    pub fn max_batch(&self) -> usize {
        self.max_batch
    }

    /// `forward_token` plus a tap after the embedding output (`layer == -1`)
    /// and after every decoder layer.
    ///
    /// The tap reads the residual the layer already produced, so enabling it
    /// cannot change a numeric result.
    pub fn forward_token_with_taps(
        &mut self,
        tok: i32,
        tap: &mut dyn FnMut(i32, &[f32]),
    ) -> Result<Vec<f32>, ForwardError> {
        let mut sink = HiddenTapSink(tap);
        self.run_token(tok, Some(&mut sink), None)
    }

    /// `forward_token` plus per-token trace captures: hidden states, attention
    /// outputs, FFN outputs and post-FFN residuals.
    ///
    /// Same read-only contract as [`Self::forward_token_with_taps`]. A sink
    /// that records nothing leaves the arithmetic and the timing of the token
    /// path alone; see [`TraceSink`].
    pub fn forward_token_with_trace(
        &mut self,
        tok: i32,
        trace: &mut dyn TraceSink,
    ) -> Result<Vec<f32>, ForwardError> {
        self.run_token(tok, Some(trace), None)
    }

    /// The token loop with the output head. `trace` is `None` for the plain
    /// path and `input` replaces the position's input row when it is `Some`.
    fn run_token<T: TraceSink + ?Sized>(
        &mut self,
        tok: i32,
        trace: Option<&mut T>,
        input: Option<&[f32]>,
    ) -> Result<Vec<f32>, ForwardError> {
        self.run_token_inner(tok, trace, input, true, true, self.rope_delta, None)
    }

    /// The token loop. `trace` is the only capture switch: `None` costs one
    /// test per capture site and no other work. `want_logits` false skips the
    /// output norm and the vocabulary projection and returns an empty vector.
    #[allow(clippy::too_many_arguments)]
    fn run_token_inner<T: TraceSink + ?Sized>(
        &mut self,
        tok: i32,
        mut trace: Option<&mut T>,
        input: Option<&[f32]>,
        want_logits: bool,
        prefetch_engram: bool,
        rope_delta: isize,
        pos_3d: Option<[usize; 3]>,
    ) -> Result<Vec<f32>, ForwardError> {
        if tok < 0 || tok as usize >= self.dims.vocab {
            return Err(ForwardError::TokenOutOfRange {
                token: tok,
                vocab: self.dims.vocab,
            });
        }
        let pos = self.pos;
        if pos >= self.instance.max_context {
            return Err(ForwardError::ContextExceeded {
                pos,
                max: self.instance.max_context,
            });
        }

        let _token = profile::scope(Phase::Token);
        if prefetch_engram && self.config.engram_prefetch && self.dims.streams.ngram_embed > 0 {
            streams::prefetch_engram_rows_with_buf(
                &self.instance,
                &[tok],
                &mut self.scratch.streams,
            );
        }
        self.hidden_taps.reset_rows();
        {
            let _embed = profile::scope(Phase::Embed);
            self.embed(tok as usize, input)?;
            if self.has_streams() {
                self.embed_streams();
            }
        }
        self.store_tap(-1);
        if let Some(trace) = trace.as_deref_mut() {
            trace.hidden_state(-1, self.residual_view());
        }

        let eps = self.instance.rms_epsilon;
        if let Some(lp) = &mut self.latent_loop {
            let _layers = profile::scope(Phase::Layers);
            lp.run_stages(&self.instance, &mut self.scratch, pos, trace.as_deref_mut())?;
        } else {
            let _layers = profile::scope(Phase::Layers);
            for index in 0..self.instance.layers.len() {
                self.decoder_layer(
                    index,
                    tok,
                    pos,
                    rope_delta,
                    pos_3d,
                    eps,
                    trace.as_deref_mut(),
                )?;
                self.store_tap(index as i32);
                if let Some(trace) = trace.as_deref_mut() {
                    trace.hidden_state(index as i32, self.residual_view());
                }
            }
        }

        if !want_logits {
            self.pos += 1;
            return Ok(Vec::new());
        }
        self.output_head()?;
        self.pos += 1;
        let logits = {
            let _clone = profile::scope(Phase::LogitsClone);
            self.scratch.logits.clone()
        };
        Ok(logits)
    }

    /// Record the residual stream as row 0 of `layer`'s tap slot. Read-only: it
    /// cannot change a numeric result.
    fn store_tap(&mut self, layer: i32) {
        let Model {
            hidden_taps,
            scratch,
            ..
        } = self;
        let slot = hidden_taps.slot_for(layer);
        if slot >= 0 {
            hidden_taps.store_row(slot, 0, &scratch.x);
        }
    }

    fn embed(&mut self, tok: usize, input: Option<&[f32]>) -> Result<(), ForwardError> {
        let hidden = self.dims.hidden;
        {
            let Model {
                instance, scratch, ..
            } = self;
            match input {
                Some(row) => {
                    if row.len() != hidden {
                        return Err(shape_error(
                            "input embed",
                            format!("row is {} wide, want {hidden}", row.len()),
                        ));
                    }
                    scratch.x[..hidden].copy_from_slice(row);
                }
                None => {
                    embed_row(&instance.embeddings, tok, &mut scratch.x[..hidden])?;
                    if let Some(norm) = &instance.embedding_norm {
                        rms_norm(
                            &mut scratch.norm[..hidden],
                            &scratch.x[..hidden],
                            &norm.values,
                            instance.rms_epsilon,
                        );
                        scratch.x[..hidden].copy_from_slice(&scratch.norm[..hidden]);
                    }
                }
            }
        }
        scale_embeddings(
            &mut self.scratch.x[..hidden],
            &self.config,
            self.instance.mu_p_scale,
        );
        if let Some(affine) = &self.instance.input_affine {
            affine_scale_bias(
                &mut self.scratch.norm[..hidden],
                &self.scratch.x[..hidden],
                &affine.scale.values,
                &affine.bias.values,
            );
            self.scratch.x[..hidden].copy_from_slice(&self.scratch.norm[..hidden]);
        }
        if self.instance.per_layer_inputs.is_some() {
            self.prepare_per_layer_inputs(tok)?;
        }
        Ok(())
    }

    /// Project the scaled embedding into the per-layer input space, add the
    /// per-layer token embedding, and scale.
    fn prepare_per_layer_inputs(&mut self, tok: usize) -> Result<(), ForwardError> {
        let Model {
            instance, scratch, ..
        } = self;
        let Some(per_layer) = &instance.per_layer_inputs else {
            return Ok(());
        };
        let hidden = instance.config.embedding_length;
        let eps = instance.rms_epsilon;
        let total = per_layer.total_size();
        let per_layer_hidden = per_layer.hidden_size;
        let embedding_scale = per_layer.embedding_scale;
        let projection_scale = per_layer.projection_scale;
        let input_scale = per_layer.input_scale;
        let Scratch {
            x,
            quant_q16,
            quant_scales,
            per_layer_proj,
            per_layer_tok,
            per_layer_input,
            ..
        } = scratch;
        matvec(
            &mut per_layer_proj[..total],
            &per_layer.projection,
            &x[..hidden],
            quant_q16,
            quant_scales,
        )?;
        embed_row(&per_layer.embeddings, tok, &mut per_layer_tok[..total])?;
        if embedding_scale != 1.0 {
            for value in &mut per_layer_tok[..total] {
                *value *= embedding_scale;
            }
        }
        if projection_scale != 1.0 {
            for value in &mut per_layer_proj[..total] {
                *value *= projection_scale;
            }
        }
        for layer_index in 0..per_layer.layer_count {
            let start = layer_index * per_layer_hidden;
            let end = start + per_layer_hidden;
            rms_norm(
                &mut per_layer_input[start..end],
                &per_layer_proj[start..end],
                &per_layer.projection_norm.values,
                eps,
            );
            for i in start..end {
                per_layer_input[i] += per_layer_tok[i];
            }
            if input_scale != 1.0 {
                for value in &mut per_layer_input[start..end] {
                    *value *= input_scale;
                }
            }
        }
        Ok(())
    }

    /// Computes only the output head's normalized input and records it for an
    /// active activation capture session, without running the vocabulary matvec.
    pub(crate) fn record_output_head_tap(&mut self) -> Result<(), ForwardError> {
        let eps = self.instance.rms_epsilon;
        let hidden = self.dims.hidden;
        match self.instance.head_input.norm() {
            Some(output_norm) => {
                let Scratch { x, norm, .. } = &mut self.scratch;
                rms_norm(&mut norm[..hidden], &x[..hidden], &output_norm.values, eps);
            }
            None => self.stream_head()?,
        }
        crate::taps::record(self.instance.output.name(), &self.scratch.norm[..hidden]);
        Ok(())
    }

    fn output_head(&mut self) -> Result<(), ForwardError> {
        self.lm_head_runs += 1;
        let eps = self.instance.rms_epsilon;
        let hidden = self.dims.hidden;
        let vocab = self.dims.vocab;
        {
            let _norm = profile::scope(Phase::OutputNorm);
            match self.instance.head_input.norm() {
                Some(output_norm) => {
                    let Scratch { x, norm, .. } = &mut self.scratch;
                    rms_norm(&mut norm[..hidden], &x[..hidden], &output_norm.values, eps);
                }
                None => self.stream_head()?,
            }
        }
        let Model {
            instance,
            scratch,
            config,
            ..
        } = self;
        {
            let _head = profile::scope(Phase::LmHead);
            let Scratch {
                norm,
                logits,
                quant_q16,
                quant_scales,
                ..
            } = scratch;
            matvec(
                &mut logits[..vocab],
                &instance.output,
                &norm[..hidden],
                quant_q16,
                quant_scales,
            )?;
            finish_logits(config, &mut logits[..vocab]);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn decoder_layer<T: TraceSink + ?Sized>(
        &mut self,
        index: usize,
        tok: i32,
        pos: usize,
        rope_delta: isize,
        pos_3d: Option<[usize; 3]>,
        eps: f32,
        mut trace: Option<&mut T>,
    ) -> Result<(), ForwardError> {
        let hidden = self.dims.hidden;
        let scale = residual_scale(&self.config);
        let round_bf16 = self.instance.layers[index].round_activations_bf16;

        let streams = self.has_streams();
        if self.instance.layers[index].ngram_embed.is_some() {
            self.ngram_inject(index, i64::from(tok))?;
        }
        {
            let _norm = profile::scope(Phase::AttnNorm);
            if streams {
                self.stream_read(index, Sublayer::Attn)?;
            } else {
                let layer = &self.instance.layers[index];
                let (attn_norm, _) = layer
                    .single_norms()
                    .ok_or_else(|| shape_error(&format!("layer {index}"), STREAMS_REFUSED))?;
                let Scratch { x, norm, .. } = &mut self.scratch;
                rms_norm(&mut norm[..hidden], &x[..hidden], &attn_norm.values, eps);
            }
        }

        let attn_in_scale = self.instance.config.attention_in_multiplier;
        let attn_out_scale = self.instance.config.attention_out_multiplier;
        let scale_in = attn_in_scale != 0.0 && attn_in_scale != 1.0;
        let scale_out = attn_out_scale != 0.0 && attn_out_scale != 1.0;
        let has_mamba = self.instance.layers[index].mamba.is_some();
        let attn_timer = profile::scope(Phase::Attention);
        if has_mamba {
            // For a Falcon-H1 layer, the Mamba block reads the unscaled normed
            // state, while the attention block reads it through
            // `attention_in_multiplier`. The two outputs are scaled by
            // `attention_out_multiplier`, added, and the sum becomes the
            // residual branch.
            mamba(&mut self.instance, &mut self.scratch, index)?;
        }
        if scale_in {
            for value in &mut self.scratch.norm[..hidden] {
                *value *= attn_in_scale;
            }
        }
        if has_mamba {
            attention(
                &mut self.instance,
                &mut self.scratch,
                &self.config,
                self.specache.as_mut(),
                index,
                pos,
                rope_delta,
                pos_3d,
                trace.as_deref_mut(),
            )?;
        } else if self.instance.layers[index].delta_net.is_some() {
            delta_net(&mut self.instance, &mut self.scratch, index)?;
        } else if self.instance.layers[index].gdp.is_some() {
            gdp_layer(&mut self.instance, &mut self.scratch, index, eps)?;
        } else if self.instance.layers[index].is_recurrent {
            short_conv(&mut self.instance, &mut self.scratch, index)?;
        } else if self.instance.layers[index].single_sublayer
            && self.instance.layers[index].wq.is_none()
        {
            ffn(&self.instance, &mut self.scratch, index)?;
            let Scratch {
                norm2, attn_proj, ..
            } = &mut self.scratch;
            attn_proj[..hidden].copy_from_slice(&norm2[..hidden]);
        } else {
            attention(
                &mut self.instance,
                &mut self.scratch,
                &self.config,
                self.specache.as_mut(),
                index,
                pos,
                rope_delta,
                pos_3d,
                trace.as_deref_mut(),
            )?;
        }
        if scale_out {
            for value in &mut self.scratch.attn_proj[..hidden] {
                *value *= attn_out_scale;
            }
        }
        if has_mamba {
            let Scratch {
                attn_proj,
                mamba_out,
                ..
            } = &mut self.scratch;
            add(&mut attn_proj[..hidden], &mamba_out[..hidden]);
        }
        drop(attn_timer);

        let residual_timer = profile::scope(Phase::PostAttnResidual);
        if streams {
            if let Some(trace) = trace.as_deref_mut() {
                trace.attention_output(index, &self.scratch.attn_proj[..hidden]);
            }
            self.stream_write(Sublayer::Attn)?;
        } else if let Some(rs) = &self.instance.layers[index].post_attn_residual_scale {
            if let Some(trace) = trace.as_deref_mut() {
                trace.attention_output(index, &self.scratch.attn_proj[..hidden]);
            }
            affine_residual_mix(
                &mut self.scratch.norm2[..hidden],
                &self.scratch.attn_proj[..hidden],
                &rs.hidden.scale.values,
                &rs.hidden.bias.values,
                &self.scratch.x[..hidden],
                &rs.residual.scale.values,
                &rs.residual.bias.values,
            );
            self.scratch.x[..hidden].copy_from_slice(&self.scratch.norm2[..hidden]);
        } else {
            let Model {
                instance,
                scratch,
                config,
                ..
            } = self;
            let post_eps = if config.post_norm_eps > 0.0 {
                config.post_norm_eps
            } else {
                eps
            };
            let post_norm = instance.layers[index]
                .post_attn_norm
                .as_ref()
                .map(|n| n.values.as_slice());
            apply_post_residual(
                scratch,
                ResidualTarget::Attn,
                post_norm,
                hidden,
                post_eps,
                scale,
                round_bf16,
                |out| {
                    if let Some(trace) = trace.as_deref_mut() {
                        trace.attention_output(index, out);
                    }
                },
            );
        }
        drop(residual_timer);
        if self.instance.layers[index].single_sublayer {
            return Ok(());
        }

        if streams {
            let _norm = profile::scope(Phase::FfnNorm);
            self.stream_read(index, Sublayer::Ffn)?;
        } else {
            let _norm = profile::scope(Phase::FfnNorm);
            let layer = &self.instance.layers[index];
            let (_, ffn_norm) = layer
                .single_norms()
                .ok_or_else(|| shape_error(&format!("layer {index}"), STREAMS_REFUSED))?;
            let Scratch { x, norm, .. } = &mut self.scratch;
            rms_norm(&mut norm[..hidden], &x[..hidden], &ffn_norm.values, eps);
        }
        if round_bf16 {
            round_bf16_in_place(&mut self.scratch.norm[..hidden]);
        }

        if round_bf16 {
            self.ffn_rounded(index)?;
        } else {
            let ffn_timer = profile::scope(Phase::Ffn);
            if self.instance.layers[index].zaya_moe.is_some() {
                zaya_moe_layer(&self.instance, &mut self.scratch, index, eps)?;
            } else if self.instance.layers[index].moe.is_some() {
                moe(
                    &self.instance,
                    &mut self.scratch,
                    index,
                    trace.as_deref_mut(),
                )?;
            } else {
                ffn(&self.instance, &mut self.scratch, index)?;
            }
            drop(ffn_timer);
        }

        let tail_timer = profile::scope(Phase::PostFfnResidual);
        if streams {
            if let Some(trace) = trace.as_deref_mut() {
                trace.ffn_output(index, &self.scratch.norm2[..hidden]);
            }
            self.stream_write(Sublayer::Ffn)?;
            if let Some(trace) = trace {
                trace.post_ffn_hidden(index, &self.scratch.streams.state);
            }
            // Post norms, per-layer inputs and layer scales are refused for
            // stream models at validation.
            return Ok(());
        } else if let Some(rs) = &self.instance.layers[index].post_mlp_residual_scale {
            if let Some(trace) = trace.as_deref_mut() {
                trace.ffn_output(index, &self.scratch.norm2[..hidden]);
            }
            affine_residual_mix(
                &mut self.scratch.attn_proj[..hidden],
                &self.scratch.norm2[..hidden],
                &rs.hidden.scale.values,
                &rs.hidden.bias.values,
                &self.scratch.x[..hidden],
                &rs.residual.scale.values,
                &rs.residual.bias.values,
            );
            self.scratch.x[..hidden].copy_from_slice(&self.scratch.attn_proj[..hidden]);
            if let Some(trace) = trace {
                trace.post_ffn_hidden(index, &self.scratch.x[..hidden]);
            }
        } else {
            let Model {
                instance,
                scratch,
                config,
                ..
            } = self;
            let post_eps = if config.post_norm_eps > 0.0 {
                config.post_norm_eps
            } else {
                eps
            };
            let post_norm = instance.layers[index]
                .post_ffn_norm
                .as_ref()
                .map(|n| n.values.as_slice());
            apply_post_residual(
                scratch,
                ResidualTarget::Ffn,
                post_norm,
                hidden,
                post_eps,
                scale,
                round_bf16,
                |out| {
                    if let Some(trace) = trace.as_deref_mut() {
                        trace.ffn_output(index, out);
                    }
                },
            );
            if let Some(trace) = trace {
                trace.post_ffn_hidden(index, &scratch.x[..hidden]);
            }
        }
        drop(tail_timer);

        if self.instance.layers[index].per_layer_input.is_some()
            && self.instance.per_layer_inputs.is_some()
        {
            self.ple_residual(index, eps)?;
        }

        let layer_scale = self.instance.layers[index].layer_scale;
        if layer_scale != 0.0 && layer_scale != 1.0 {
            for value in &mut self.scratch.x[..hidden] {
                *value *= layer_scale;
                if round_bf16 {
                    *value = self::round_bf16(*value);
                }
            }
        }
        Ok(())
    }

    /// Dense FFN with BF16 activation rounding and f64 exact activations.
    fn ffn_rounded(&mut self, index: usize) -> Result<(), ForwardError> {
        let Model {
            instance, scratch, ..
        } = self;
        let layer = &instance.layers[index];
        let hidden = instance.config.embedding_length;
        let (Some(up_weight), Some(gate_weight), Some(down_weight)) =
            (&layer.ffn_up, &layer.ffn_gate, &layer.ffn_down)
        else {
            return Err(shape_error("rounded ffn", "missing dense FFN"));
        };
        let ffn_len = up_weight.rows();
        let use_gelu = layer.ffn_activation.to_ascii_lowercase().contains("gelu");

        let Scratch {
            norm,
            norm2,
            ffn_up,
            ffn_gate,
            ffn_act,
            quant_q16,
            quant_scales,
            ..
        } = scratch;
        if ffn_len > ffn_up.len() || ffn_len > ffn_gate.len() || ffn_len > ffn_act.len() {
            return Err(shape_error(
                up_weight.name(),
                "FFN scratch shorter than the layer width",
            ));
        }
        let x = &norm[..hidden];
        matvec_group(
            [&mut ffn_up[..ffn_len], &mut ffn_gate[..ffn_len]],
            [up_weight, gate_weight],
            x,
            quant_q16,
            quant_scales,
        )?;
        round_bf16_in_place(&mut ffn_up[..ffn_len]);
        round_bf16_in_place(&mut ffn_gate[..ffn_len]);
        for i in 0..ffn_len {
            let gate = ffn_gate[i];
            let act = if use_gelu {
                exact_gelu_tanh_f64(gate)
            } else {
                exact_silu_f64(gate)
            };
            ffn_act[i] = round_bf16(round_bf16(act) * ffn_up[i]);
        }
        matvec(
            &mut norm2[..hidden],
            down_weight,
            &ffn_act[..ffn_len],
            quant_q16,
            quant_scales,
        )?;
        round_bf16_in_place(&mut norm2[..hidden]);
        Ok(())
    }

    /// Per-layer input (PLE) gated residual branch.
    fn ple_residual(&mut self, index: usize, eps: f32) -> Result<(), ForwardError> {
        let Model {
            instance, scratch, ..
        } = self;
        let layer = &instance.layers[index];
        let (Some(ple), Some(per_layer)) = (&layer.per_layer_input, &instance.per_layer_inputs)
        else {
            return Ok(());
        };
        let hidden = instance.config.embedding_length;
        let use_gelu = layer.ffn_activation.to_ascii_lowercase().contains("gelu");
        let per_layer_hidden = per_layer.hidden_size;
        let start = index * per_layer_hidden;
        let end = start + per_layer_hidden;
        let Scratch {
            x,
            norm,
            norm2,
            attn_proj,
            ffn_gate,
            ffn_act,
            per_layer_input,
            quant_q16,
            quant_scales,
            ..
        } = scratch;
        if per_layer_hidden > ffn_gate.len() || per_layer_hidden > ffn_act.len() {
            return Err(shape_error(
                per_layer.projection.name(),
                "per-layer scratch shorter than the per-layer width",
            ));
        }
        if end > per_layer_input.len() {
            return Err(shape_error(
                per_layer.embeddings.name(),
                "per-layer inputs shorter than this layer's segment",
            ));
        }
        for i in 0..hidden {
            attn_proj[i] = round_bf16(x[i]);
        }
        let rounded_x = &attn_proj[..hidden];
        matvec(
            &mut ffn_gate[..per_layer_hidden],
            &ple.input_gate,
            rounded_x,
            quant_q16,
            quant_scales,
        )?;
        round_bf16_in_place(&mut ffn_gate[..per_layer_hidden]);
        for i in 0..per_layer_hidden {
            let gate = ffn_gate[i];
            let act = if use_gelu {
                exact_gelu_tanh_f64(gate)
            } else {
                exact_silu_f64(gate)
            };
            ffn_act[i] = round_bf16(round_bf16(act) * per_layer_input[start + i]);
        }
        matvec(
            &mut norm2[..hidden],
            &ple.projection,
            &ffn_act[..per_layer_hidden],
            quant_q16,
            quant_scales,
        )?;
        round_bf16_in_place(&mut norm2[..hidden]);
        rms_norm(
            &mut norm[..hidden],
            &norm2[..hidden],
            &ple.post_norm.values,
            eps,
        );
        round_bf16_in_place(&mut norm[..hidden]);
        add_residual(x, norm, hidden, 1.0);
        round_bf16_in_place(&mut x[..hidden]);
        Ok(())
    }
}

impl crate::generate::Model for Model {
    fn forward_token(&mut self, id: i32) -> Result<Vec<f32>, String> {
        self.run_token::<dyn TraceSink>(id, None, None)
            .map_err(|err| err.to_string())
    }

    fn prefill(&mut self, ids: &[i32]) -> Result<Vec<f32>, String> {
        Model::prefill(self, ids).map_err(|err| err.to_string())
    }

    fn prefill_embeds(
        &mut self,
        ids: &[i32],
        embeds: &[Option<Vec<f32>>],
    ) -> Result<Vec<f32>, String> {
        Model::prefill_embeds(self, ids, embeds).map_err(|err| err.to_string())
    }

    fn prefill_multimodal(
        &mut self,
        prompt: &crate::multimodal::ExpandedPrompt,
    ) -> Result<Vec<f32>, String> {
        Model::prefill_multimodal(self, prompt).map_err(|err| err.to_string())
    }

    fn reset(&mut self) {
        Model::reset(self);
    }

    fn rewind(&mut self, pos: usize) -> bool {
        Model::rewind(self, pos)
    }

    fn forward_block(&mut self, ids: &[i32]) -> Option<Result<Vec<Vec<f32>>, String>> {
        Model::forward_block(self, ids).map(|res| res.map_err(|err| err.to_string()))
    }

    fn commit_block(&mut self, keep: usize) -> Result<(), String> {
        Model::commit_block(self, keep).map_err(|err| err.to_string())
    }

    fn needs_checkpoint(&self) -> bool {
        Model::needs_checkpoint(self)
    }

    fn checkpoint(&mut self) {
        Model::checkpoint(self);
    }

    fn rewind_to(&mut self, pos: usize) -> Option<usize> {
        Model::rewind_to(self, pos)
    }

    fn excise_kv(&mut self, cut_start: usize, cut_end: usize) -> bool {
        Model::excise_kv(self, cut_start, cut_end).is_ok()
    }

    fn forward_slots(
        &mut self,
        ids: &[i32],
        mask: &crate::d1::DecisionMask<'_>,
        code_slots: &[usize],
        pointer_slots: &[usize],
        state_width: usize,
    ) -> Result<crate::d1::SlotReadout, String> {
        crate::prefill::forward_slots(self, ids, mask, code_slots, pointer_slots, state_width)
            .map_err(|err| err.to_string())
    }

    fn prefetch_tokens(&mut self, ids: &[i32]) {
        if self.config.engram_prefetch && self.dims.streams.ngram_embed > 0 && !ids.is_empty() {
            streams::prefetch_engram_rows_with_buf(&self.instance, ids, &mut self.scratch.streams);
        }
    }
}

/// The hidden-tap closure as a [`TraceSink`], so the token loop takes one sink
/// and the closure API keeps working without a second capture mechanism.
pub(super) struct HiddenTapSink<'a>(&'a mut dyn FnMut(i32, &[f32]));

impl TraceSink for HiddenTapSink<'_> {
    fn hidden_state(&mut self, layer: i32, values: &[f32]) {
        (self.0)(layer, values)
    }
}
