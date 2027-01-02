//! The loaded decoder model and its per-token forward state.

use super::{
    BlockWithStreams, CpuCheckpoint, Dims, ForwardConfig, ForwardError, LatentLoopState,
    MAX_CPU_CHECKPOINTS, RopeDecode, Scratch, attn_params, restore_layers, shape_error, streams,
    validate,
};
use rayon::prelude::*;

use crate::prefill::{BatchScratch, PrefillStats};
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
    /// Per-axis `[t, h, w]` offsets `next_axis_pos - kv_pos` applied to decode
    /// MRoPE after a canvas multimodal prefill; `None` keeps the scalar
    /// `rope_delta` for every axis.
    pub(crate) decode_axis_delta: Option<[isize; 3]>,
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
            decode_axis_delta: None,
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

    /// Decode RoPE offsets currently carried by the model.
    pub(crate) fn rope_decode(&self) -> RopeDecode {
        RopeDecode {
            delta: self.rope_delta,
            axis: self.decode_axis_delta,
        }
    }

    fn has_mrope_decode_offset(&self) -> bool {
        self.rope_delta != 0 || self.decode_axis_delta.is_some()
    }

    /// True when mid-history KV excision is supported on this model's caches.
    pub fn can_excise_kv(&self) -> bool {
        !self.needs_checkpoint() && self.specache.is_none() && !self.has_mrope_decode_offset()
    }

    /// Excise KV rows `[cut_start, cut_end)` from every KV-owning attention layer
    /// without re-prefilling the surviving tail `[cut_end, self.pos)`.
    ///
    /// Preserves at least [`crate::kv::MIN_EXCISE_SINK_TOKENS`] leading sink
    /// tokens and rotates surviving tail keys by `R(-(cut_end - cut_start))`
    /// across layers in parallel. Refuses recurrent, QSA, or sliding-window
    /// ring caches so callers fall back to checkpoint rewind and re-prefill.
    pub fn excise_kv(&mut self, cut_start: usize, cut_end: usize) -> Result<usize, ForwardError> {
        if self.has_mrope_decode_offset() {
            return Err(ForwardError::Unsupported {
                tensor: "excise_kv".to_string(),
                message:
                    "KV excision is not supported with non-zero MRoPE rope_delta or axis delta"
                        .to_string(),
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

    /// Toggle lookahead prefetching for mapped n-gram tables and, on Unix,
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
        let rope = self.rope_decode();
        self.decoder_layer::<dyn TraceSink>(0, 0, pos, rope, None, eps, None)?;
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

    /// Run a speculative block from the current position, snapshotting the
    /// state that moving the position back cannot undo, and hold the block for
    /// [`Self::commit_block`]. `None` when the block does not fit the context.
    fn run_pending_block<T>(
        &mut self,
        tokens: &[i32],
        run: impl FnOnce(&mut Self, &[i32]) -> Result<T, ForwardError>,
    ) -> Option<Result<T, ForwardError>> {
        if tokens.is_empty() || tokens.len() > self.max_context().saturating_sub(self.pos) {
            return None;
        }
        self.pending_block = None;
        // Moving the position back undoes KV writes, because later stores
        // overwrite them. It cannot undo a recurrent update or a ring row
        // overwritten inside the window, so those are copied first.
        let before = self.needs_checkpoint().then(|| self.snapshot());
        let start = self.pos;
        let outputs = match run(self, tokens) {
            Ok(outputs) => outputs,
            Err(err) => return Some(Err(err)),
        };
        self.pending_block = Some(PendingBlock {
            start,
            tokens: tokens.to_vec(),
            before,
        });
        Some(Ok(outputs))
    }

    pub(crate) fn forward_block_capturing_streams(
        &mut self,
        tokens: &[i32],
    ) -> Option<Result<BlockWithStreams, ForwardError>> {
        self.run_pending_block(tokens, crate::prefill::forward_tokens_capturing_streams)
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
        self.latent_loop.is_none() && self.instance.mistral5.is_none()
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
        self.decode_axis_delta = None;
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
            if let Some(m5) = &mut layer.mistral5
                && let crate::runtime::DsaIndexerMode::Full(idx) = &mut m5.dsa_indexer
            {
                idx.reset();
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
            decode_axis_delta: self.decode_axis_delta,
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
        restore_state(
            &mut self.instance,
            &mut self.latent_loop,
            &mut self.pos,
            &mut self.rope_delta,
            &mut self.decode_axis_delta,
            &mut self.multimodal_prefill_end,
            &self.checkpoints[idx],
        );
        let pos = self.pos;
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
            self.decode_axis_delta = None;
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
            if pos > 0 && self.has_mrope_decode_offset() && pos < self.multimodal_prefill_end {
                return None;
            }
            self.rewind_kv_only(pos);
            return Some(pos);
        }
        let idx = self.checkpoints.iter().rposition(|c| {
            c.pos <= pos
                && (c.pos == 0
                    || !self.has_mrope_decode_offset()
                    || c.pos >= self.multimodal_prefill_end)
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
        if pos > 0 && self.has_mrope_decode_offset() && pos < self.multimodal_prefill_end {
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
                self.decode_axis_delta = None;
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
        if self.latent_loop.is_some() {
            return None;
        }
        self.run_pending_block(tokens, Self::forward_tokens)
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
                restore_state(
                    &mut self.instance,
                    &mut self.latent_loop,
                    &mut self.pos,
                    &mut self.rope_delta,
                    &mut self.decode_axis_delta,
                    &mut self.multimodal_prefill_end,
                    before,
                );
                if keep > 0 {
                    self.prefill(&block.tokens[..keep])?;
                }
            }
        }
        Ok(())
    }
}

/// Copy `ckpt`'s layer, latent-loop and position state back into the model
/// fields.
fn restore_state(
    instance: &mut Instance,
    latent_loop: &mut Option<LatentLoopState>,
    pos: &mut usize,
    rope_delta: &mut isize,
    decode_axis_delta: &mut Option<[isize; 3]>,
    multimodal_prefill_end: &mut usize,
    ckpt: &CpuCheckpoint,
) {
    let restored = restore_layers(&mut instance.layers, ckpt);
    if let Some(lp) = latent_loop {
        lp.restore_gdp(&ckpt.latent_loop_gdp);
    }
    *pos = restored;
    *rope_delta = ckpt.rope_delta;
    *decode_axis_delta = ckpt.decode_axis_delta;
    *multimodal_prefill_end = ckpt.multimodal_prefill_end;
}

impl crate::generate::Model for Model {
    fn forward_token(&mut self, id: i32) -> Result<Vec<f32>, String> {
        Model::forward_token(self, id).map_err(|err| err.to_string())
    }

    fn forward_token_into(&mut self, id: i32, logits: &mut Vec<f32>) -> Result<(), String> {
        let next = self
            .run_token_for_sampling(id)
            .map_err(|err| err.to_string())?;
        // The next output head overwrites every element, including any
        // penalties or masks the sampler applied to the previous row.
        logits.resize(next.len(), 0.0);
        std::mem::swap(logits, next);
        Ok(())
    }

    fn forward_token_greedy(&mut self, id: i32) -> Option<Result<i32, String>> {
        Some(
            self.run_token_for_sampling(id)
                .map(|logits| mantle_decoding::sampler::argmax(logits) as i32)
                .map_err(|err| err.to_string()),
        )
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
