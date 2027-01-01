//! Token generation loop.
//!
//! - After the last committed token the loop still runs one forward pass and
//!   one sample before the loop condition fails. That advances the model state
//!   and consumes one RNG draw, so a following `run` continues from the same
//!   place.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use mantle_decoding::sampler::{SampleDist, Sampler, SpeculativeDecision};
use mantle_decoding::think_budget::LogitProcessor;

use crate::lookup::{LookupDrafter, LookupIndex, PromptLookup};

/// Caps generation when `steps` is negative and no context limit is known.
pub const UNBOUNDED_STEP_LIMIT: usize = 1_000_000;

fn is_cancelled(cancel: Option<&AtomicBool>) -> bool {
    cancel.is_some_and(|flag| flag.load(Ordering::Relaxed))
}

/// Converts a tokenizer id to a backend index, rejecting negative values.
pub fn token_id(id: i32) -> Result<u32, String> {
    u32::try_from(id).map_err(|_| format!("token id {id} is negative"))
}

/// Outcome of one externally driven prompt-lookup step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LookupAdvance {
    /// Draft tokens accepted and committed after the anchor (excluding any stop token).
    pub accepted: Vec<i32>,
    /// Next token to emit (or a stop token if one ended the accepted draft).
    pub next: i32,
}

struct VerifiedLookup {
    drafted: usize,
    accepted: usize,
    kept: usize,
    replacement: SpeculateNext,
}

/// The model surface the loop needs.
///
/// `prefill` allows a model that can advance through several prompt tokens at
/// once to override the per-token loop; the default falls back to one
/// `forward_token` per position. Either way the returned logits belong to the
/// last input position and the model state must end where the per-token path
/// would leave it.
pub trait Model {
    fn forward_token(&mut self, id: i32) -> Result<Vec<f32>, String>;

    /// Replace the previous sampling row. Drivers with reusable output
    /// storage can exchange buffers instead of copying a vocabulary per step.
    fn forward_token_into(&mut self, id: i32, logits: &mut Vec<f32>) -> Result<(), String> {
        *logits = self.forward_token(id)?;
        Ok(())
    }

    fn reset(&mut self);

    /// Keep the first `pos` positions and drop the rest, so the next token
    /// runs at `pos`. Returns `false` when the driver cannot: a recurrent
    /// state has already absorbed the later tokens and keeps no earlier copy,
    /// or a ring cache has overwritten rows the kept prefix needs. The caller
    /// then resets.
    ///
    /// The default refuses, which keeps a driver without the hook correct.
    fn rewind(&mut self, _pos: usize) -> bool {
        false
    }

    /// True when the driver holds non-rewindable state (recurrent layers, QSA,
    /// looped state, or ring KV caches) that must be snapshotted at turn
    /// boundaries to reuse prefixes across edits or stripped thinking blocks.
    fn needs_checkpoint(&self) -> bool {
        false
    }

    /// Snapshot mutable model state at the current position for later
    /// [`Self::rewind_to`] calls. No-op by default.
    fn checkpoint(&mut self) {}

    /// Human-readable adaptive loop pass-count summary when enabled.
    fn adaptive_loop_summary(&self) -> Option<String> {
        None
    }

    /// Rewind to the highest recoverable position `<= pos`, returning that
    /// restored position when successful or `None` when a full reset is needed.
    fn rewind_to(&mut self, pos: usize) -> Option<usize> {
        self.rewind(pos).then_some(pos)
    }

    /// Excise cached KV rows `[cut_start, cut_end)` in place and compact the
    /// surviving tail by applying `-delta` RoPE rotation to tail keys.
    ///
    /// Returns `true` when the cache was compacted and the position decreased
    /// by `cut_end - cut_start`. Returns `false` (leaving model state untouched)
    /// when the driver cannot splice (recurrent/ring state or `cut_start` inside
    /// attention sinks).
    fn excise_kv(&mut self, _cut_start: usize, _cut_end: usize) -> bool {
        false
    }

    /// Run a single-pass masked forward (`d1_attention`) returning logits at
    /// `code_slots` and post-`output_norm` hidden states at `pointer_slots` and
    /// `0..state_width`. Leaves the driver in a clean reset state.
    fn forward_slots(
        &mut self,
        _ids: &[i32],
        _mask: &crate::d1::DecisionMask<'_>,
        _code_slots: &[usize],
        _pointer_slots: &[usize],
        _state_width: usize,
    ) -> Result<crate::d1::SlotReadout, String> {
        Err("this model driver does not support decision slot forward".to_string())
    }

    fn prefill(&mut self, ids: &[i32]) -> Result<Vec<f32>, String> {
        let mut logits = Vec::new();
        for &id in ids {
            logits = self.forward_token(id)?;
        }
        Ok(logits)
    }

    /// Prefill `ids` without computing or returning final-token logits.
    ///
    /// Called for the prefix pass before an automatic turn-boundary checkpoint,
    /// where the following tail pass produces the sampling logits. Drivers that
    /// can skip the final `lm_head` projection and host download may override
    /// this; the default forwards to [`Self::prefill`] and discards the logits.
    fn prefill_no_logits(&mut self, ids: &[i32]) -> Result<(), String> {
        let _ = self.prefill(ids)?;
        Ok(())
    }

    /// Why the last prompt pass did not batch, when the driver records it.
    ///
    /// A pass that refused to batch costs a decode step per prompt token, which
    /// is the difference between a fast prompt and a slow one, so the reason is
    /// worth surfacing rather than leaving in a struct nobody reads. Owned rather
    /// than borrowed because the CPU and device drivers keep that record in
    /// different types.
    fn prefill_fallback(&self) -> Option<String> {
        None
    }

    /// Prefill with per-position input rows, parallel to `ids`: `Some(row)`
    /// replaces the token embedding at that position and `None` keeps it.
    ///
    /// The default refuses, because a driver without the splice would
    /// otherwise run a media prompt as text and drop the media silently.
    fn prefill_embeds(
        &mut self,
        _ids: &[i32],
        _embeds: &[Option<Vec<f32>>],
    ) -> Result<Vec<f32>, String> {
        Err("this model driver does not accept input embedding overrides".to_string())
    }

    /// Prefill a pre-expanded multimodal prompt, carrying 3D MRoPE positions,
    /// `rope_delta`, `decode_axis_delta`, and image attention metadata when present.
    fn prefill_multimodal(
        &mut self,
        prompt: &crate::multimodal::ExpandedPrompt,
    ) -> Result<Vec<f32>, String> {
        if prompt.positions_3d.is_some()
            || prompt.rope_delta != 0
            || prompt.decode_axis_delta.is_some()
            || prompt.bidirectional_image_attn
        {
            return Err(
                "this model driver does not support multimodal MRoPE or bidirectional image attention"
                    .to_string(),
            );
        }
        self.prefill_embeds(&prompt.tokens, &prompt.embeds)
    }

    /// Run `ids` from the current position and return every position's
    /// logits, in order, keeping what [`Self::commit_block`] needs to keep
    /// any prefix of them. `None` means the driver cannot run this block (the
    /// default, or no room left in the context); the state is then untouched
    /// and the loop takes a plain step instead.
    fn forward_block(&mut self, _ids: &[i32]) -> Option<Result<Vec<Vec<f32>>, String>> {
        None
    }

    /// Keep the first `keep` tokens of the last [`Self::forward_block`] and
    /// drop the rest, so the next token runs at the block start plus `keep`.
    fn commit_block(&mut self, _keep: usize) -> Result<(), String> {
        Err("this model driver does not run verify blocks".to_string())
    }

    /// The fewest tokens worth a [`Self::forward_block`]: below it the
    /// driver's batched path costs more than the tokens it could save.
    fn min_verify_block(&self) -> usize {
        2
    }

    /// The draft half of a speculative pair. `None` (the default) runs the
    /// plain per-token loop.
    fn speculative_draft(&mut self) -> Option<&mut dyn SpeculativeDraft> {
        None
    }

    /// Optional greedy step: runs one token and returns its argmax id without
    /// copying the logits out of the backend. `None` (the
    /// default) uses [`Self::forward_token`] and host sampling.
    fn forward_token_greedy(&mut self, _id: i32) -> Option<Result<i32, String>> {
        None
    }

    /// Maximum exact candidates [`Self::forward_token_candidates`] can return
    /// (`0` when candidate screening is unavailable on this driver).
    fn screened_candidates_cap(&self) -> usize {
        0
    }

    /// Optional device-side screened top-k step: runs one token and returns a
    /// sparse set of `(token_id, exact_logit)` candidates without downloading
    /// the full vocabulary logits. `None` (the default) uses
    /// [`Self::forward_token`] and full-vocabulary host sampling.
    fn forward_token_candidates(&mut self, _id: i32) -> Option<Result<Vec<(usize, f32)>, String>> {
        None
    }

    /// Optional read-only lookahead hint for upcoming drafted tokens (e.g.
    /// prompt-lookup or workspace-index drafts). Drivers with tiered host/VRAM
    /// tables such as n-gram PLE blocks may prefetch pages and warm device
    /// caches without advancing model position or state.
    fn prefetch_tokens(&mut self, _ids: &[i32]) {}
}

/// Speculation settings. `tokens` is the draft block
/// length; `confidence` is the sampling-time acceptance threshold (0 disables
/// the override, giving exact rejection sampling).
#[derive(Clone, Copy, Debug, Default)]
pub struct Speculator {
    pub tokens: usize,
    pub confidence: f64,
}

/// Verification decision for a single drafted token slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VerifyAction {
    Accept,
    Reject(i32),
}

/// Target continuation returned by [`SpeculativeDraft::speculate`].
#[derive(Clone, Debug, PartialEq)]
pub enum SpeculateNext {
    /// Already-sampled replacement or greedy bonus token for the next anchor.
    Token(i32),
    /// Bonus-position target logits to sample the next anchor from.
    Logits(Vec<f32>),
}

/// Sampling and rejection-verification callbacks passed into [`SpeculativeDraft::speculate`].
pub trait SpeculateOracle {
    /// True when the active sampler is stochastic and needs full draft logits
    /// for exact rejection sampling.
    fn needs_draft_logits(&self) -> bool;

    /// Sample one draft token from `logits` and record its filtered distribution.
    fn sample_draft(&mut self, logits: &mut [f32]) -> i32;

    /// Sample one draft token from sparse `(token_id, exact_logit)` candidates
    /// and record its filtered distribution.
    fn sample_draft_candidates(&mut self, candidates: &[(usize, f32)]) -> i32 {
        let max_idx = candidates.iter().map(|&(idx, _)| idx).max().unwrap_or(0);
        let mut dense = vec![f32::NEG_INFINITY; max_idx + 1];
        for &(idx, val) in candidates {
            dense[idx] = val;
        }
        self.sample_draft(&mut dense)
    }

    /// Verify `drafted` at slot `slot` against `target_logits`.
    fn verify(
        &mut self,
        slot: usize,
        target_logits: &mut [f32],
        drafted: i32,
        conf: f32,
    ) -> VerifyAction;
}

struct RoundOracle<'a> {
    sampler: &'a mut Sampler,
    stop_ids: &'a [i32],
    run_toks: Vec<i32>,
    draft_toks: Vec<i32>,
    draft_dists: Vec<SampleDist>,
    confidence: f64,
}

impl SpeculateOracle for RoundOracle<'_> {
    fn needs_draft_logits(&self) -> bool {
        !self.sampler.is_greedy()
    }

    fn sample_draft(&mut self, logits: &mut [f32]) -> i32 {
        let (tok, dist) = self
            .sampler
            .sample_with_dist(logits, &self.draft_toks, self.stop_ids);
        let tok_i32 = tok as i32;
        self.draft_toks.push(tok_i32);
        self.draft_dists.push(dist);
        tok_i32
    }

    fn sample_draft_candidates(&mut self, candidates: &[(usize, f32)]) -> i32 {
        let (tok, dist) =
            self.sampler
                .sample_candidates_with_dist(candidates, &self.draft_toks, self.stop_ids);
        let tok_i32 = tok as i32;
        self.draft_toks.push(tok_i32);
        self.draft_dists.push(dist);
        tok_i32
    }

    fn verify(
        &mut self,
        slot: usize,
        target_logits: &mut [f32],
        drafted: i32,
        conf: f32,
    ) -> VerifyAction {
        let target_dist = self
            .sampler
            .distribution(target_logits, &self.run_toks, self.stop_ids);
        let draft_dist = self.draft_dists.get(slot);
        match self
            .sampler
            .verify_speculative(&target_dist, draft_dist, drafted as usize)
        {
            SpeculativeDecision::Accept => {
                self.run_toks.push(drafted);
                VerifyAction::Accept
            }
            SpeculativeDecision::Reject(rep) => {
                if self.confidence > 0.0 && conf >= self.confidence as f32 {
                    self.run_toks.push(drafted);
                    VerifyAction::Accept
                } else {
                    VerifyAction::Reject(rep as i32)
                }
            }
        }
    }
}

/// The draft half of a speculative pair.
pub trait SpeculativeDraft {
    fn speculator(&self) -> Speculator;
    /// How many drafted tokens a verification batch can still hold.
    fn room(&self) -> usize;
    /// Discard committed and drafted positions at and after `pos`; 0 resets.
    /// Minimum draft count this drafter accepts for a speculative round.
    fn min_draft_tokens(&self) -> usize {
        2
    }

    fn truncate(&mut self, pos: usize);
    /// Draft up to `n` tokens after `anchor` and verify them against the target
    /// in one batched forward using `oracle`. Returns the accepted tokens
    /// (always starting with `anchor`) and the continuation for the next anchor.
    fn speculate(
        &mut self,
        anchor: i32,
        n: usize,
        oracle: &mut dyn SpeculateOracle,
    ) -> Result<(Vec<i32>, SpeculateNext), String>;

    /// Optional device-side greedy speculative round: drafts, verifies, and
    /// computes argmax tokens on device without downloading full logits.
    fn speculate_greedy(
        &mut self,
        _anchor: i32,
        _n: usize,
    ) -> Option<Result<(Vec<i32>, i32), String>> {
        None
    }

    /// Actual number of draft tokens proposed and verified during the most
    /// recent `speculate` call, when the drafter may adaptively truncate below
    /// the requested `n`. `None` falls back to `n`.
    fn last_round_drafted(&self) -> Option<usize> {
        None
    }
}

/// Verify `drafted` against the target rows of a block that starts with its
/// anchor: row `k` is the target's prediction for `drafted[k]`, and row
/// `drafted.len()` is the bonus position. `conf[k]` is the drafter's
/// confidence in `drafted[k]`, 0 where it has none. Returns how many drafted
/// tokens were accepted and the continuation: the rejection replacement, or
/// the bonus row when every token was accepted.
///
/// Each row is verified on a copy, since the oracle may rewrite it, so
/// `rows` stays as the target produced it for callers that trace it.
pub fn accept_block(
    rows: &[Vec<f32>],
    drafted: &[i32],
    conf: &[f32],
    oracle: &mut dyn SpeculateOracle,
) -> (usize, SpeculateNext) {
    for (k, &tok) in drafted.iter().enumerate() {
        let mut row = rows[k].clone();
        let ck = conf.get(k).copied().unwrap_or(0.0);
        if let VerifyAction::Reject(rep) = oracle.verify(k, &mut row, tok, ck) {
            return (k, SpeculateNext::Token(rep));
        }
    }
    (
        drafted.len(),
        SpeculateNext::Logits(rows[drafted.len()].clone()),
    )
}

/// Token decoding for stream output.
pub trait Decoder {
    fn decode(&self, ids: &[i32]) -> Result<String, String>;
    fn decode_token_bytes(&self, id: i32) -> Result<Vec<u8>, String> {
        self.decode(&[id]).map(String::into_bytes)
    }
    /// Vocabulary size when the tokenizer exposes one; used to size the
    /// stop-token bitmap when available.
    fn vocab_size(&self) -> Option<usize> {
        None
    }
}

#[derive(Default)]
pub struct TokenStream {
    pending: Vec<u8>,
}

impl TokenStream {
    pub fn push(
        &mut self,
        decoder: &impl Decoder,
        id: i32,
        emit: &mut dyn FnMut(&str),
    ) -> Result<(), String> {
        let bytes = decoder.decode_token_bytes(id)?;
        let mut rest = if self.pending.is_empty() {
            bytes.as_slice()
        } else {
            self.pending.extend_from_slice(&bytes);
            self.pending.as_slice()
        };
        loop {
            match std::str::from_utf8(rest) {
                Ok(text) => {
                    if !text.is_empty() {
                        emit(text);
                    }
                    self.pending.clear();
                    return Ok(());
                }
                Err(error) => {
                    let (valid, tail) = rest.split_at(error.valid_up_to());
                    if !valid.is_empty() {
                        emit(std::str::from_utf8(valid).expect("validated UTF-8 prefix"));
                    }
                    if let Some(len) = error.error_len() {
                        emit("\u{fffd}");
                        rest = &tail[len..];
                    } else {
                        self.pending = tail.to_vec();
                        return Ok(());
                    }
                }
            }
        }
    }

    pub fn finish(&mut self, emit: &mut dyn FnMut(&str)) {
        if !self.pending.is_empty() {
            emit("\u{fffd}");
            self.pending.clear();
        }
    }
}

struct OutputStream<'a> {
    callback: Option<&'a mut dyn FnMut(&str)>,
    text: TokenStream,
}

impl OutputStream<'_> {
    fn emit(&mut self, decoder: &impl Decoder, tok: i32) -> Result<(), String> {
        if let Some(callback) = self.callback.as_mut() {
            self.text.push(decoder, tok, callback)?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub prompt_tokens: usize,
    pub tokens_generated: usize,
    pub prompt_duration: std::time::Duration,
    pub generation_duration: std::time::Duration,
    /// True when generation stopped early because the caller's cancellation
    /// flag was set.
    pub cancelled: bool,
    /// Speculative decoding rounds executed (`0` when running plain decode).
    pub spec_rounds: usize,
    /// Draft tokens proposed across speculative rounds (excluding anchors).
    pub spec_drafted: usize,
    /// Draft tokens accepted across speculative rounds (excluding anchors).
    pub spec_accepted: usize,
}

impl Stats {
    /// Mean committed tokens per speculative round (anchor + accepted draft tokens).
    pub fn spec_mean_tokens(&self) -> f64 {
        if self.spec_rounds == 0 {
            0.0
        } else {
            (self.spec_rounds + self.spec_accepted) as f64 / self.spec_rounds as f64
        }
    }

    /// Fraction of drafted tokens accepted (0.0..=1.0).
    pub fn spec_accept_rate(&self) -> f64 {
        if self.spec_drafted == 0 {
            0.0
        } else {
            self.spec_accepted as f64 / self.spec_drafted as f64
        }
    }
}

/// Per-drafter breakdown from the most recent `Generator::run*` call.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CascadeStats {
    pub lookup_rounds: usize,
    pub lookup_drafted: usize,
    pub lookup_accepted: usize,
    pub neural_rounds: usize,
    pub neural_drafted: usize,
    pub neural_accepted: usize,
    pub plain_steps: usize,
}

enum LookupRound {
    Skipped,
    Continue(SpeculateNext),
    Stopped,
}

enum StopSet {
    Bitmap(Vec<bool>),
    Set(BTreeSet<i32>),
}

impl StopSet {
    fn new(ids: &[i32], vocab: Option<usize>) -> Self {
        match vocab {
            Some(n) if n > 0 => {
                let mut bitmap = vec![false; n];
                for &id in ids {
                    if id >= 0 && (id as usize) < n {
                        bitmap[id as usize] = true;
                    }
                }
                Self::Bitmap(bitmap)
            }
            _ => Self::Set(ids.iter().copied().filter(|&id| id >= 0).collect()),
        }
    }

    fn contains(&self, id: i32) -> bool {
        match self {
            Self::Bitmap(bitmap) => id >= 0 && (id as usize) < bitmap.len() && bitmap[id as usize],
            Self::Set(set) => set.contains(&id),
        }
    }
}

/// Propose, verify, accept, and commit one prompt-lookup block starting from
/// `anchor`. Returns `Ok(None)` when lookup produces no draft or the driver
/// declines `forward_block`.
#[allow(clippy::too_many_arguments)]
fn verify_lookup_block<M: Model>(
    model: &mut M,
    context: &[i32],
    stop_ids: &[i32],
    stop: &StopSet,
    sampler: &mut Sampler,
    drafter: &mut LookupDrafter,
    anchor: i32,
    max_draft: usize,
    draft: &mut Vec<i32>,
    block: &mut Vec<i32>,
) -> Result<Option<VerifiedLookup>, String> {
    if max_draft == 0 {
        return Ok(None);
    }
    drafter.propose(context, draft);
    draft.truncate(max_draft);
    if draft.is_empty() {
        return Ok(None);
    }
    block.clear();
    block.push(anchor);
    block.extend_from_slice(draft);
    model.prefetch_tokens(block);
    let Some(verified) = model.forward_block(block) else {
        return Ok(None);
    };
    let rows = verified?;
    if rows.len() != block.len() {
        return Err(format!(
            "lookup: verify returned {} rows for {} tokens",
            rows.len(),
            block.len()
        ));
    }

    // The draft is a point mass, so `RoundOracle` with no draft
    // distributions applies exact rejection sampling.
    let mut oracle = RoundOracle {
        sampler,
        stop_ids,
        run_toks: context.to_vec(),
        draft_toks: Vec::new(),
        draft_dists: Vec::new(),
        confidence: 0.0,
    };
    let (accepted, replacement) = accept_block(&rows, draft, &[], &mut oracle);
    drafter.record(draft.len(), accepted);

    // A stop token ends the run uncommitted and unforwarded, as in
    // `run_plain`, so the model keeps only the tokens before it.
    let kept = draft[..accepted]
        .iter()
        .position(|&tok| stop.contains(tok))
        .unwrap_or(accepted);
    model.commit_block(1 + kept)?;
    Ok(Some(VerifiedLookup {
        drafted: draft.len(),
        accepted,
        kept,
        replacement,
    }))
}

/// Margin before the end of a prompt where a turn-boundary checkpoint is
/// captured when [`Model::needs_checkpoint`] is true, covering template-emitted
/// generation headers (such as `<think>`) that follow-up turns may rewrite.
const CHECKPOINT_TAIL_MARGIN: usize = 8;

/// Default minimum number of newly prefilled prefix tokens before
/// `CHECKPOINT_TAIL_MARGIN` required to split prefill into two passes for an
/// automatic turn-boundary checkpoint. Below this floor (fewer than 24 newly
/// prefilled tokens in total), a second prefill pass costs more than simply
/// re-prefilling the short prefix on a later turn.
pub const DEFAULT_MIN_CHECKPOINT_PREFIX: usize = 16;

/// A generation session over a model and sampler.
pub struct Generator<M, D> {
    model: M,
    sampler: Sampler,
    decoder: D,
    context: Vec<i32>,
    stop_ids: Vec<i32>,
    stop: StopSet,
    lookup: Option<LookupDrafter>,
    cascade_stats: CascadeStats,
    checkpoint_prefix: bool,
    min_checkpoint_prefix: usize,
}

impl<M: Model, D: Decoder> Generator<M, D> {
    pub fn new(model: M, sampler: Sampler, decoder: D, stop_tokens: Vec<i32>) -> Self {
        let stop = StopSet::new(&stop_tokens, decoder.vocab_size());
        Self {
            model,
            sampler,
            decoder,
            context: Vec::new(),
            stop_ids: stop_tokens,
            stop,
            lookup: None,
            cascade_stats: CascadeStats::default(),
            checkpoint_prefix: true,
            min_checkpoint_prefix: DEFAULT_MIN_CHECKPOINT_PREFIX,
        }
    }

    /// Enables or disables automatic turn-boundary prefix checkpointing during
    /// prefill. One-shot runs and cold benchmarks that reset between runs can
    /// pass `false` so prompts always run in a single prefill pass.
    pub fn set_checkpoint_prefix(&mut self, enabled: bool) {
        self.checkpoint_prefix = enabled;
    }

    /// Returns whether automatic turn-boundary prefix checkpointing is enabled.
    pub fn checkpoint_prefix(&self) -> bool {
        self.checkpoint_prefix
    }

    /// Sets the minimum newly prefilled prefix length (before the tail margin)
    /// required to split prefill into two passes for an automatic checkpoint.
    pub fn set_min_checkpoint_prefix(&mut self, min_tokens: usize) {
        self.min_checkpoint_prefix = min_tokens;
    }

    /// Returns the minimum newly prefilled prefix length for automatic
    /// turn-boundary checkpoints.
    pub fn min_checkpoint_prefix(&self) -> usize {
        self.min_checkpoint_prefix
    }

    /// Per-drafter breakdown from the most recent generation run.
    pub fn cascade_stats(&self) -> CascadeStats {
        self.cascade_stats
    }

    /// Draft by prompt lookup, either standalone or cascaded ahead of a
    /// neural speculative drafter when the model provides one. `None` turns it
    /// off. Output is unchanged for greedy sampling and keeps its distribution
    /// for stochastic sampling; only speed differs.
    ///
    /// Draft length adapts to how drafts fare and carries across turns,
    /// since a conversation tends to keep its character.
    pub fn set_lookup(&mut self, lookup: Option<PromptLookup>) {
        self.lookup = lookup.map(LookupDrafter::new);
    }

    /// Attach a workspace token index to the prompt-lookup drafter. Does
    /// nothing when lookup drafting is disabled.
    pub fn set_lookup_index(&mut self, index: Option<Arc<LookupIndex>>) {
        if let Some(drafter) = self.lookup.as_mut() {
            drafter.set_index(index);
        }
    }

    pub fn context(&self) -> &[i32] {
        &self.context
    }

    /// Replaces the tracked context token history after an out-of-band driver
    /// state restore (such as restoring a parked CUDA sequence into the live
    /// session).
    pub fn set_context(&mut self, tokens: Vec<i32>) {
        self.context = tokens;
    }

    /// The wrapped model, for inspection by callers and tests.
    pub fn model(&self) -> &M {
        &self.model
    }

    /// Mutable access, for callers that toggle model-side settings between runs.
    pub fn model_mut(&mut self) -> &mut M {
        &mut self.model
    }

    /// Decoder reference, for callers that reuse the codec alongside the session.
    pub fn decoder(&self) -> &D {
        &self.decoder
    }

    /// Replace the sampler between turns without clearing the KV cache.
    pub fn set_sampler(&mut self, sampler: Sampler) {
        self.sampler = sampler;
    }

    /// Drop model and context state.
    pub fn reset(&mut self) {
        self.model.reset();
        self.context.clear();
    }

    /// Snapshot the model's mutable state at the current position.
    pub fn checkpoint(&mut self) {
        self.model.checkpoint();
    }

    /// Rewind context and model state to `pos`, returning `false` if the
    /// underlying driver cannot restore that exact position.
    pub fn rewind_to(&mut self, pos: usize) -> bool {
        if pos >= self.context.len() {
            return pos == self.context.len();
        }
        if let Some(restored) = self.model.rewind_to(pos)
            && restored <= pos
        {
            self.context.truncate(restored);
            restored == pos
        } else {
            false
        }
    }

    /// Excise token span `[cut_start, cut_end)` from both the tracked context
    /// and the model's KV cache without recomputing the surviving tail.
    ///
    /// Returns `true` when both `context` and KV state were compacted in
    /// lockstep; returns `false` (leaving both untouched) when the range is
    /// invalid, violates [`crate::kv::MIN_EXCISE_SINK_TOKENS`], or the driver
    /// does not support KV excision.
    pub fn excise_range(&mut self, cut_start: usize, cut_end: usize) -> bool {
        if cut_start < crate::kv::MIN_EXCISE_SINK_TOKENS
            || cut_start >= cut_end
            || cut_end > self.context.len()
        {
            return false;
        }
        if !self.model.excise_kv(cut_start, cut_end) {
            return false;
        }
        self.context.drain(cut_start..cut_end);
        true
    }

    /// Run a stateless single-pass decision slot forward and clear tracked
    /// context (since the driver resets its KV/recurrent state).
    pub fn forward_slots(
        &mut self,
        ids: &[i32],
        mask: &crate::d1::DecisionMask<'_>,
        code_slots: &[usize],
        pointer_slots: &[usize],
        state_width: usize,
    ) -> Result<crate::d1::SlotReadout, String> {
        self.context.clear();
        self.model
            .forward_slots(ids, mask, code_slots, pointer_slots, state_width)
    }

    /// Generate up to `steps` tokens after `all_tokens`.
    ///
    /// `steps < 0` means unbounded (capped at [`UNBOUNDED_STEP_LIMIT`]); `steps == 0`
    /// processes the prompt and returns without generating.
    pub fn run(
        &mut self,
        all_tokens: &[i32],
        steps: i64,
        stream: Option<&mut dyn FnMut(&str)>,
    ) -> Result<(Vec<i32>, Stats), String> {
        self.run_cancellable(all_tokens, None, steps, None, stream)
    }

    /// `run` with the prompt's media rows, parallel to `all_tokens`.
    pub fn run_embeds(
        &mut self,
        all_tokens: &[i32],
        embeds: &[Option<Vec<f32>>],
        steps: i64,
        stream: Option<&mut dyn FnMut(&str)>,
    ) -> Result<(Vec<i32>, Stats), String> {
        self.run_cancellable(all_tokens, Some(embeds), steps, None, stream)
    }

    /// Prefill `all_tokens` (reusing any matching KV prefix via `rewind`) and
    /// return the final position's raw logits plus the count of newly prefilled
    /// tokens, keeping `self.context` synchronized with the model's KV cache.
    pub fn prefill_logits(&mut self, all_tokens: &[i32]) -> Result<(Vec<f32>, usize), String> {
        if all_tokens.is_empty() {
            return Err("prefill_logits requires at least one token".to_string());
        }
        let (logits, prompt_tokens, _) = self.prefill_prefix(all_tokens, None, None)?;
        Ok((logits, prompt_tokens))
    }

    pub(crate) fn advance(&mut self, token: i32) -> Result<Vec<f32>, String> {
        let logits = self.model.forward_token(token)?;
        self.context.push(token);
        Ok(logits)
    }

    /// Advance by `token` and sample the next token using `sampler`, taking
    /// device-side greedy or screened top-k candidate paths when eligible so
    /// the full vocabulary logits stay off the bus.
    pub(crate) fn advance_sampled(
        &mut self,
        token: i32,
        sampler: &mut Sampler,
        recent: &[i32],
        exclude_penalty: &[i32],
    ) -> Result<i32, String> {
        let next = if sampler.can_use_device_greedy()
            && let Some(step) = self.model.forward_token_greedy(token)
        {
            step?
        } else if sampler.can_use_screened_candidates(self.model.screened_candidates_cap())
            && let Some(step) = self.model.forward_token_candidates(token)
        {
            let candidates = step?;
            sampler.sample_candidates(&candidates, recent, exclude_penalty) as i32
        } else {
            let mut logits = self.model.forward_token(token)?;
            sampler.sample(&mut logits, recent, exclude_penalty) as i32
        };
        self.context.push(token);
        Ok(next)
    }

    /// Try one prompt-lookup verification round starting from `anchor`, using
    /// `sampler` instead of the session's default sampler. Returns `Ok(None)`
    /// without changing `self.context` or the model when lookup is disabled,
    /// produces no draft, or the driver declines the verify block.
    pub(crate) fn advance_lookup(
        &mut self,
        anchor: i32,
        max_draft: usize,
        sampler: &mut Sampler,
    ) -> Result<Option<LookupAdvance>, String> {
        if sampler.has_constraint() {
            return Ok(None);
        }
        let Some(mut drafter) = self.lookup.take() else {
            return Ok(None);
        };
        drafter.set_min_len(self.model.min_verify_block().saturating_sub(1));
        self.context.push(anchor);
        let mut draft = Vec::new();
        let mut block = Vec::new();
        let res = verify_lookup_block(
            &mut self.model,
            &self.context,
            &self.stop_ids,
            &self.stop,
            sampler,
            &mut drafter,
            anchor,
            max_draft,
            &mut draft,
            &mut block,
        );
        self.lookup = Some(drafter);
        let Some(verified) = (match res {
            Ok(v) => v,
            Err(err) => {
                self.context.pop();
                return Err(err);
            }
        }) else {
            self.context.pop();
            return Ok(None);
        };
        self.cascade_stats.lookup_rounds += 1;
        self.cascade_stats.lookup_drafted += verified.drafted;
        self.cascade_stats.lookup_accepted += verified.accepted;
        self.context.extend_from_slice(&draft[..verified.kept]);
        let next = if verified.kept < verified.accepted {
            draft[verified.kept]
        } else {
            match verified.replacement {
                SpeculateNext::Token(tok) => tok,
                SpeculateNext::Logits(mut bonus) => {
                    sampler.sample(&mut bonus, &self.context, &self.stop_ids) as i32
                }
            }
        };
        Ok(Some(LookupAdvance {
            accepted: draft[..verified.kept].to_vec(),
            next,
        }))
    }

    fn prefill_slice(
        &mut self,
        tokens: &[i32],
        embeds: Option<&[Option<Vec<f32>>]>,
        cancel: Option<&AtomicBool>,
        need_logits: bool,
    ) -> Result<(Vec<f32>, usize, bool), String> {
        let mut prompt_tokens = 0usize;
        // Prefer the prefill hook for a multi-token prompt and leave the
        // single-token (and empty) case to the per-token loop.
        let logits = match embeds {
            Some(embeds) if !tokens.is_empty() => {
                let out = self.model.prefill_embeds(tokens, embeds)?;
                self.context.extend_from_slice(tokens);
                prompt_tokens = tokens.len();
                if need_logits { out } else { Vec::new() }
            }
            _ if tokens.len() > 1 => {
                let out = if need_logits {
                    self.model.prefill(tokens)?
                } else {
                    self.model.prefill_no_logits(tokens)?;
                    Vec::new()
                };
                self.context.extend_from_slice(tokens);
                prompt_tokens = tokens.len();
                out
            }
            _ => {
                let mut last = Vec::new();
                for &id in tokens {
                    if is_cancelled(cancel) {
                        return Ok((last, prompt_tokens, true));
                    }
                    last = self.advance(id)?;
                    prompt_tokens += 1;
                }
                if need_logits { last } else { Vec::new() }
            }
        };
        Ok((logits, prompt_tokens, false))
    }

    /// Aligns `self.context` to the longest reusable prefix of `all_tokens`
    /// (keeping at most `all_tokens.len() - 1` tokens so the final position
    /// always produces logits) and prefills the remaining suffix.
    fn prefill_prefix(
        &mut self,
        all_tokens: &[i32],
        embeds: Option<&[Option<Vec<f32>>]>,
        cancel: Option<&AtomicBool>,
    ) -> Result<(Vec<f32>, usize, bool), String> {
        // A prompt that departs from the context partway (a chat template that
        // drops earlier thinking, a retry, an edit) keeps the common prefix when
        // the driver can rewind to it, so only the changed tail is prefilled.
        // At least one prompt token is always run, because sampling and logits
        // scoring need its output.
        let common = all_tokens
            .iter()
            .zip(&self.context)
            .take_while(|(a, b)| a == b)
            .count();
        let keep = common.min(all_tokens.len().saturating_sub(1));
        if self.context.len() > keep {
            if keep > 0
                && let Some(restored) = self.model.rewind_to(keep)
                && restored <= keep
            {
                self.context.truncate(restored);
            } else {
                self.model.reset();
                self.context.clear();
            }
        }

        let start = self.context.len();
        let ckpt_pos = if self.checkpoint_prefix && self.model.needs_checkpoint() {
            all_tokens.len().saturating_sub(CHECKPOINT_TAIL_MARGIN)
        } else {
            0
        };
        let min_prefix = self.min_checkpoint_prefix.max(1);
        if ckpt_pos.saturating_sub(start) >= min_prefix {
            let (_logits, n1, cancelled) = self.prefill_slice(
                &all_tokens[start..ckpt_pos],
                embeds.map(|e| &e[start..ckpt_pos]),
                cancel,
                false,
            )?;
            if cancelled || is_cancelled(cancel) {
                return Ok((Vec::new(), n1, true));
            }
            self.model.checkpoint();
            let (logits, n2, cancelled) = self.prefill_slice(
                &all_tokens[ckpt_pos..],
                embeds.map(|e| &e[ckpt_pos..]),
                cancel,
                true,
            )?;
            return Ok((logits, n1 + n2, cancelled));
        }
        self.prefill_slice(
            &all_tokens[start..],
            embeds.map(|e| &e[start..]),
            cancel,
            true,
        )
    }

    /// Generate up to `steps` tokens, checking `cancel` before prefill and
    /// before every decode step.
    ///
    /// When `cancel` becomes `true`, generation halts cleanly with
    /// `stats.cancelled == true`, returning all tokens committed so far while
    /// keeping `self.context` consistent with the model's KV state.
    pub fn run_cancellable(
        &mut self,
        all_tokens: &[i32],
        embeds: Option<&[Option<Vec<f32>>]>,
        steps: i64,
        cancel: Option<&AtomicBool>,
        stream: Option<&mut dyn FnMut(&str)>,
    ) -> Result<(Vec<i32>, Stats), String> {
        self.run_with_processor(all_tokens, embeds, steps, cancel, None, stream)
    }

    /// Generate up to `steps` tokens with an optional pre-sampling
    /// [`LogitProcessor`] hook.
    ///
    /// When a processor is attached, generation runs on the per-token path so
    /// the processor sees every step's raw logits and committed token; device
    /// greedy shortcuts are skipped while `processor.is_active()` is true.
    /// Generate up to `steps` tokens from a pre-expanded multimodal prompt.
    pub fn run_expanded(
        &mut self,
        expanded: &crate::multimodal::ExpandedPrompt,
        steps: i64,
        cancel: Option<&AtomicBool>,
        stream: Option<&mut dyn FnMut(&str)>,
    ) -> Result<(Vec<i32>, Stats), String> {
        self.run_inner(
            &expanded.tokens,
            Some(&expanded.embeds),
            Some(expanded),
            steps,
            cancel,
            None,
            stream,
        )
    }

    pub fn run_with_processor(
        &mut self,
        all_tokens: &[i32],
        embeds: Option<&[Option<Vec<f32>>]>,
        steps: i64,
        cancel: Option<&AtomicBool>,
        processor: Option<&mut dyn LogitProcessor>,
        stream: Option<&mut dyn FnMut(&str)>,
    ) -> Result<(Vec<i32>, Stats), String> {
        self.run_inner(all_tokens, embeds, None, steps, cancel, processor, stream)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_inner(
        &mut self,
        all_tokens: &[i32],
        embeds: Option<&[Option<Vec<f32>>]>,
        expanded: Option<&crate::multimodal::ExpandedPrompt>,
        steps: i64,
        cancel: Option<&AtomicBool>,
        processor: Option<&mut dyn LogitProcessor>,
        stream: Option<&mut dyn FnMut(&str)>,
    ) -> Result<(Vec<i32>, Stats), String> {
        if let Some(embeds) = embeds
            && embeds.len() != all_tokens.len()
        {
            return Err(format!(
                "prompt embeds: {} row(s) for {} token(s)",
                embeds.len(),
                all_tokens.len()
            ));
        }
        let mut stats = Stats::default();
        self.cascade_stats = CascadeStats::default();
        if is_cancelled(cancel) {
            stats.cancelled = true;
            return Ok((self.context.clone(), stats));
        }

        let prompt_started = std::time::Instant::now();
        let (logits, prompt_tokens, cancelled) = match expanded {
            Some(prompt)
                if prompt.positions_3d.is_some()
                    || prompt.rope_delta != 0
                    || prompt.decode_axis_delta.is_some()
                    || prompt.bidirectional_image_attn =>
            {
                if !self.context.is_empty() {
                    self.model.reset();
                    self.context.clear();
                }
                let logits = self.model.prefill_multimodal(prompt)?;
                self.context.extend_from_slice(&prompt.tokens);
                (logits, prompt.tokens.len(), false)
            }
            _ => self.prefill_prefix(all_tokens, embeds, cancel)?,
        };
        stats.prompt_tokens = prompt_tokens;
        stats.prompt_duration = prompt_started.elapsed();
        if cancelled || is_cancelled(cancel) {
            stats.cancelled = true;
            return Ok((self.context.clone(), stats));
        }

        let limit: usize = if steps < 0 {
            UNBOUNDED_STEP_LIMIT
        } else {
            steps as usize
        };
        if limit == 0 {
            return Ok((self.context.clone(), stats));
        }

        let generation_started = std::time::Instant::now();
        let mut stream = OutputStream {
            callback: stream,
            text: TokenStream::default(),
        };
        if processor.is_some() || self.sampler.has_constraint() {
            self.run_plain(logits, limit, cancel, processor, &mut stream, &mut stats)?;
        } else if self.model.speculative_draft().is_some() {
            if let Some(next) =
                self.run_speculative(logits, limit, cancel, &mut stream, &mut stats)?
                && !stats.cancelled
                && stats.tokens_generated < limit
            {
                // Context edge: the draft block no longer fits; finish with the
                // plain per-token loop from the distribution returned. Skip
                // this when the edge coincided with the step limit.
                self.run_plain(next, limit, cancel, None, &mut stream, &mut stats)?;
            }
        } else if let Some(mut drafter) = self.lookup.take() {
            let run = self.run_lookup(&mut drafter, logits, limit, cancel, &mut stream, &mut stats);
            self.lookup = Some(drafter);
            run?;
        } else {
            self.run_plain(logits, limit, cancel, None, &mut stream, &mut stats)?;
        }

        if let Some(callback) = stream.callback {
            stream.text.finish(callback);
        }
        stats.generation_duration = generation_started.elapsed();
        Ok((self.context.clone(), stats))
    }

    /// Advance the model by `token` when cancelling right after emitting it so
    /// model state stays aligned with `self.context` for follow-up turns.
    fn commit_cancelled_token(
        &mut self,
        token: i32,
        can_device_greedy: bool,
    ) -> Result<(), String> {
        if can_device_greedy && let Some(step) = self.model.forward_token_greedy(token) {
            let _ = step?;
        } else {
            let _ = self.model.forward_token(token)?;
        }
        self.cascade_stats.plain_steps += 1;
        Ok(())
    }

    fn sample_next(
        &mut self,
        logits: &mut [f32],
        processor: &mut Option<&mut dyn LogitProcessor>,
    ) -> i32 {
        if let Some(proc) = processor.as_deref_mut()
            && proc.is_active()
        {
            proc.process(logits, &self.context);
        }
        self.sampler.sample(logits, &self.context, &self.stop_ids) as i32
    }

    /// Plain per-token generation loop, using [`Model::forward_token_greedy`]
    /// when the sampler permits device-side argmax. After the last committed
    /// token the loop still forwards and samples once more so a following run
    /// continues from the same model state and RNG position.
    fn run_plain(
        &mut self,
        mut logits: Vec<f32>,
        limit: usize,
        cancel: Option<&AtomicBool>,
        mut processor: Option<&mut dyn LogitProcessor>,
        stream: &mut OutputStream<'_>,
        stats: &mut Stats,
    ) -> Result<(), String> {
        let can_device_greedy = self.sampler.can_use_device_greedy();
        let can_screened_cands = self
            .sampler
            .can_use_screened_candidates(self.model.screened_candidates_cap());
        let mut next = self.sample_next(&mut logits, &mut processor);
        while stats.tokens_generated < limit {
            if is_cancelled(cancel) {
                stats.cancelled = true;
                break;
            }
            if self.stop.contains(next) {
                break;
            }
            self.context.push(next);
            stats.tokens_generated += 1;
            if let Some(proc) = processor.as_deref_mut() {
                proc.observe_token(next);
            }
            stream.emit(&self.decoder, next)?;
            let proc_active = processor.as_deref().is_some_and(LogitProcessor::is_active);
            let use_device_greedy = can_device_greedy && !proc_active;
            if is_cancelled(cancel) {
                self.commit_cancelled_token(next, use_device_greedy)?;
                stats.cancelled = true;
                break;
            }
            if use_device_greedy && let Some(step) = self.model.forward_token_greedy(next) {
                next = step?;
                self.cascade_stats.plain_steps += 1;
                continue;
            }
            if can_screened_cands
                && !proc_active
                && let Some(step) = self.model.forward_token_candidates(next)
            {
                let candidates = step?;
                self.cascade_stats.plain_steps += 1;
                next = self
                    .sampler
                    .sample_candidates(&candidates, &self.context, &self.stop_ids)
                    as i32;
                continue;
            }
            self.model.forward_token_into(next, &mut logits)?;
            self.cascade_stats.plain_steps += 1;
            next = self.sample_next(&mut logits, &mut processor);
        }
        Ok(())
    }

    /// Try one prompt-lookup verification round starting from `anchor`,
    /// capping the proposed draft to `max_draft` tokens. Shared by standalone
    /// lookup and the Lookup -> neural speculative cascade.
    #[allow(clippy::too_many_arguments)]
    fn try_lookup_round(
        &mut self,
        drafter: &mut LookupDrafter,
        anchor: i32,
        max_draft: usize,
        draft: &mut Vec<i32>,
        block: &mut Vec<i32>,
        stream: &mut OutputStream<'_>,
        stats: &mut Stats,
    ) -> Result<LookupRound, String> {
        let Some(verified) = verify_lookup_block(
            &mut self.model,
            &self.context,
            &self.stop_ids,
            &self.stop,
            &mut self.sampler,
            drafter,
            anchor,
            max_draft,
            draft,
            block,
        )?
        else {
            return Ok(LookupRound::Skipped);
        };
        stats.spec_rounds += 1;
        stats.spec_drafted += verified.drafted;
        stats.spec_accepted += verified.accepted;
        self.cascade_stats.lookup_rounds += 1;
        self.cascade_stats.lookup_drafted += verified.drafted;
        self.cascade_stats.lookup_accepted += verified.accepted;

        for &tok in &draft[..verified.kept] {
            self.context.push(tok);
            stats.tokens_generated += 1;
            stream.emit(&self.decoder, tok)?;
        }
        if verified.kept < verified.accepted {
            return Ok(LookupRound::Stopped);
        }
        Ok(LookupRound::Continue(verified.replacement))
    }

    /// Plain loop with prompt-lookup drafting. Each step commits the anchor,
    /// proposes a continuation from the context, and verifies anchor and
    /// draft in one [`Model::forward_block`]. A step with no proposal, or one
    /// the driver cannot run, is a plain step, so text that never repeats
    /// costs what [`Self::run_plain`] costs. The end state matches
    /// `run_plain`: every committed token has been forwarded and the next
    /// anchor sampled.
    fn run_lookup(
        &mut self,
        drafter: &mut LookupDrafter,
        mut logits: Vec<f32>,
        limit: usize,
        cancel: Option<&AtomicBool>,
        stream: &mut OutputStream<'_>,
        stats: &mut Stats,
    ) -> Result<(), String> {
        let can_device_greedy = self.sampler.can_use_device_greedy();
        let mut next = self
            .sampler
            .sample(&mut logits, &self.context, &self.stop_ids) as i32;
        // A block holds the anchor plus the draft.
        drafter.set_min_len(self.model.min_verify_block().saturating_sub(1));
        let mut draft = Vec::new();
        let mut block = Vec::new();
        while stats.tokens_generated < limit {
            if is_cancelled(cancel) {
                stats.cancelled = true;
                break;
            }
            if self.stop.contains(next) {
                break;
            }
            self.context.push(next);
            stats.tokens_generated += 1;
            stream.emit(&self.decoder, next)?;
            if is_cancelled(cancel) {
                self.commit_cancelled_token(next, can_device_greedy)?;
                stats.cancelled = true;
                break;
            }

            let remaining = limit - stats.tokens_generated;
            match self.try_lookup_round(
                drafter, next, remaining, &mut draft, &mut block, stream, stats,
            )? {
                LookupRound::Stopped => break,
                LookupRound::Continue(replacement) => {
                    next = match replacement {
                        SpeculateNext::Token(tok) => tok,
                        SpeculateNext::Logits(mut bonus) => {
                            self.sampler
                                .sample(&mut bonus, &self.context, &self.stop_ids)
                                as i32
                        }
                    };
                }
                LookupRound::Skipped => {
                    if can_device_greedy && let Some(step) = self.model.forward_token_greedy(next) {
                        next = step?;
                        self.cascade_stats.plain_steps += 1;
                        continue;
                    }
                    if self
                        .sampler
                        .can_use_screened_candidates(self.model.screened_candidates_cap())
                        && let Some(step) = self.model.forward_token_candidates(next)
                    {
                        let candidates = step?;
                        self.cascade_stats.plain_steps += 1;
                        next = self.sampler.sample_candidates(
                            &candidates,
                            &self.context,
                            &self.stop_ids,
                        ) as i32;
                        continue;
                    }
                    self.model.forward_token_into(next, &mut logits)?;
                    self.cascade_stats.plain_steps += 1;
                    next = self
                        .sampler
                        .sample(&mut logits, &self.context, &self.stop_ids)
                        as i32;
                }
            }
        }
        Ok(())
    }

    /// Speculative generation loop, optionally cascading `self.lookup` ahead
    /// of the neural drafter. Returns `Some(next)` when the context can no
    /// longer hold a draft block, so the caller finishes with `run_plain`; the
    /// returned logits are the target distribution for the next position.
    fn run_speculative(
        &mut self,
        q: Vec<f32>,
        limit: usize,
        cancel: Option<&AtomicBool>,
        stream: &mut OutputStream<'_>,
        stats: &mut Stats,
    ) -> Result<Option<Vec<f32>>, String> {
        let mut lookup = self.lookup.take();
        let result =
            self.run_speculative_with_lookup(lookup.as_mut(), q, limit, cancel, stream, stats);
        self.lookup = lookup;
        result
    }

    fn run_speculative_with_lookup(
        &mut self,
        mut lookup: Option<&mut LookupDrafter>,
        q: Vec<f32>,
        limit: usize,
        cancel: Option<&AtomicBool>,
        stream: &mut OutputStream<'_>,
        stats: &mut Stats,
    ) -> Result<Option<Vec<f32>>, String> {
        if let Some(drafter) = lookup.as_mut() {
            drafter.set_min_len(self.model.min_verify_block().saturating_sub(1));
        }
        let mut lookup_draft = Vec::new();
        let mut lookup_block = Vec::new();
        let mut next_anchor = SpeculateNext::Logits(q);
        while stats.tokens_generated < limit {
            if is_cancelled(cancel) {
                stats.cancelled = true;
                return Ok(None);
            }
            let anchor = match next_anchor {
                SpeculateNext::Token(tok) => tok,
                SpeculateNext::Logits(mut logits) => {
                    self.sampler
                        .sample(&mut logits, &self.context, &self.stop_ids)
                        as i32
                }
            };
            if self.stop.contains(anchor) {
                return Ok(None);
            }
            self.context.push(anchor);
            stats.tokens_generated += 1;
            stream.emit(&self.decoder, anchor)?;
            if is_cancelled(cancel) {
                self.commit_cancelled_token(anchor, false)?;
                stats.cancelled = true;
                return Ok(None);
            }

            let (spec, room) = match self.model.speculative_draft() {
                Some(draft) => (draft.speculator(), draft.room()),
                None => return Err("speculative draft disappeared".to_string()),
            };
            let remaining = limit - stats.tokens_generated;

            // Cascade stage 1: zero-cost prompt/workspace lookup when enabled.
            if let Some(drafter) = lookup.as_mut() {
                let max_lookup = remaining.min(room);
                match self.try_lookup_round(
                    drafter,
                    anchor,
                    max_lookup,
                    &mut lookup_draft,
                    &mut lookup_block,
                    stream,
                    stats,
                )? {
                    LookupRound::Stopped => return Ok(None),
                    LookupRound::Continue(replacement) => {
                        next_anchor = replacement;
                        continue;
                    }
                    LookupRound::Skipped => {}
                }
            }

            // Cascade stage 2: neural speculative drafter.
            let min_n = self
                .model
                .speculative_draft()
                .as_deref()
                .map_or(2, SpeculativeDraft::min_draft_tokens);
            let mut n = spec.tokens;
            n = n.min(remaining);
            n = n.min(room);
            if n < min_n {
                // Context edge: commit the anchor plainly and let the plain
                // loop finish the tail.
                let next = self
                    .model
                    .forward_token(anchor)
                    .map_err(|e| e.to_string())?;
                self.cascade_stats.plain_steps += 1;
                return Ok(Some(next));
            }
            let can_device_greedy = self.sampler.can_use_device_greedy() && spec.confidence <= 0.0;
            let (accepted, next) = if can_device_greedy
                && let Some(draft) = self.model.speculative_draft()
                && let Some(res) = draft.speculate_greedy(anchor, n)
            {
                let (acc, next_tok) = res.map_err(|e| format!("speculate: {e}"))?;
                (acc, SpeculateNext::Token(next_tok))
            } else {
                // The penalty window for row i must include the round's accepted
                // prefix (anchor + drafted[:i]), matching the per-token loop
                // where every committed token is in the window.
                let mut oracle = RoundOracle {
                    sampler: &mut self.sampler,
                    stop_ids: &self.stop_ids,
                    run_toks: self.context.clone(),
                    draft_toks: self.context.clone(),
                    draft_dists: Vec::with_capacity(n),
                    confidence: spec.confidence,
                };
                let draft = match self.model.speculative_draft() {
                    Some(draft) => draft,
                    None => return Err("speculative draft disappeared".to_string()),
                };
                draft
                    .speculate(anchor, n, &mut oracle)
                    .map_err(|e| format!("speculate: {e}"))?
            };
            if accepted.first() != Some(&anchor) {
                return Err(format!(
                    "speculate: accepted block {accepted:?} does not start with anchor {anchor}"
                ));
            }
            let drafted_this_round = self
                .model
                .speculative_draft()
                .and_then(|draft| draft.last_round_drafted())
                .unwrap_or(n);
            let accepted_draft = accepted.len().saturating_sub(1);
            stats.spec_rounds += 1;
            stats.spec_drafted += drafted_this_round;
            stats.spec_accepted += accepted_draft;
            self.cascade_stats.neural_rounds += 1;
            self.cascade_stats.neural_drafted += drafted_this_round;
            self.cascade_stats.neural_accepted += accepted_draft;
            let committed_len = self.context.len() + accepted_draft;
            next_anchor = next;
            let mut stopped = false;
            for &tok in &accepted[1..] {
                if stats.tokens_generated >= limit {
                    break;
                }
                if is_cancelled(cancel) {
                    stats.cancelled = true;
                    stopped = true;
                    break;
                }
                if self.stop.contains(tok) {
                    stopped = true;
                    break;
                }
                self.context.push(tok);
                stats.tokens_generated += 1;
                stream.emit(&self.decoder, tok)?;
                if is_cancelled(cancel) {
                    stats.cancelled = true;
                    stopped = true;
                    break;
                }
            }
            if self.context.len() < committed_len
                && let Some(draft) = self.model.speculative_draft()
            {
                draft.truncate(self.context.len());
            }
            if stopped {
                return Ok(None);
            }
        }
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantle_decoding::sampler::{SamplerConfig, SplitMix64};

    #[test]
    fn token_ids_are_unsigned_and_negative_ids_are_named() {
        assert_eq!(token_id(0), Ok(0));
        assert_eq!(token_id(i32::MAX), Ok(i32::MAX as u32));
        assert_eq!(token_id(-1), Err("token id -1 is negative".to_string()));
        assert_eq!(
            token_id(i32::MIN),
            Err(format!("token id {} is negative", i32::MIN))
        );
    }

    struct FakeModel {
        seq: Vec<Vec<f32>>,
        i: usize,
        resets: usize,
    }

    impl FakeModel {
        fn new(seq: Vec<Vec<f32>>) -> Self {
            Self {
                seq,
                i: 0,
                resets: 0,
            }
        }
    }

    impl Model for FakeModel {
        fn forward_token(&mut self, _id: i32) -> Result<Vec<f32>, String> {
            let out = self
                .seq
                .get(self.i)
                .cloned()
                .ok_or_else(|| "exhausted".to_string())?;
            self.i += 1;
            Ok(out)
        }

        fn reset(&mut self) {
            self.i = 0;
            self.resets += 1;
        }
    }

    struct FakeDecoder;

    impl Decoder for FakeDecoder {
        fn decode(&self, ids: &[i32]) -> Result<String, String> {
            Ok(format!("<{}>", ids[0]))
        }
    }

    fn greedy() -> Sampler {
        Sampler::new(SamplerConfig {
            temperature: 0.0,
            ..Default::default()
        })
    }

    fn logits(picks: &[usize]) -> Vec<Vec<f32>> {
        picks
            .iter()
            .map(|&p| {
                let mut v = vec![0.0f32; 8];
                v[p] = 10.0;
                v
            })
            .collect()
    }

    #[test]
    fn greedy_generates_until_stop() {
        // Prompt one token consumes seq[0]; then tokens 3, 5, 2 are sampled.
        let model = FakeModel::new(logits(&[3, 5, 2, 7]));
        let mut g = Generator::new(model, greedy(), FakeDecoder, vec![2]);
        let (out, stats) = g.run(&[0], 10, None).unwrap();
        assert_eq!(out, vec![0, 3, 5]);
        assert_eq!(stats.tokens_generated, 2);
        assert_eq!(stats.prompt_tokens, 1);
    }

    #[test]
    fn steps_zero_only_prefills() {
        // Both prompt tokens are forwarded even though no token is generated.
        let model = FakeModel::new(logits(&[3, 4]));
        let mut g = Generator::new(model, greedy(), FakeDecoder, vec![]);
        let (out, stats) = g.run(&[0, 1], 0, None).unwrap();
        assert_eq!(out, vec![0, 1]);
        assert_eq!(stats.tokens_generated, 0);
    }

    #[test]
    fn steps_caps_generation() {
        let model = FakeModel::new(logits(&[3, 4, 5, 6, 7]));
        let mut g = Generator::new(model, greedy(), FakeDecoder, vec![]);
        let (out, stats) = g.run(&[0], 2, None).unwrap();
        assert_eq!(out, vec![0, 3, 4]);
        assert_eq!(stats.tokens_generated, 2);
    }

    #[test]
    fn changed_prompt_resets_model_and_context() {
        let model = FakeModel::new(logits(&[3, 4, 3, 4]));
        let mut g = Generator::new(model, greedy(), FakeDecoder, vec![]);
        let _ = g.run(&[0], 1, None).unwrap();
        let (out, _) = g.run(&[9, 9], 1, None).unwrap();
        // Reset happened, so the second run starts from the new prompt.
        assert_eq!(out, vec![9, 9, 4]);
    }

    /// A driver that records the rewinds it is asked for and the tokens it
    /// runs, and grants or refuses every rewind.
    struct RewindModel {
        inner: FakeModel,
        allow: bool,
        rewinds: Vec<usize>,
        ran: Vec<i32>,
    }

    impl RewindModel {
        fn new(allow: bool) -> Self {
            Self {
                inner: FakeModel::new(logits(&[3; 16])),
                allow,
                rewinds: Vec::new(),
                ran: Vec::new(),
            }
        }
    }

    impl Model for RewindModel {
        fn forward_token(&mut self, id: i32) -> Result<Vec<f32>, String> {
            self.ran.push(id);
            self.inner.forward_token(id)
        }

        fn reset(&mut self) {
            self.inner.reset();
        }

        fn rewind(&mut self, pos: usize) -> bool {
            self.rewinds.push(pos);
            self.allow
        }
    }

    /// What the model saw during the second of two runs.
    struct Seen {
        rewinds: Vec<usize>,
        resets: usize,
        ran: Vec<i32>,
        prompt_tokens: usize,
    }

    fn two_prompts(allow: bool, first: &[i32], second: &[i32]) -> Seen {
        let mut g = Generator::new(RewindModel::new(allow), greedy(), FakeDecoder, vec![]);
        g.run(first, 0, None).unwrap();
        g.model_mut().ran.clear();
        let (out, stats) = g.run(second, 0, None).unwrap();
        assert_eq!(out, second);
        let model = g.model();
        Seen {
            rewinds: model.rewinds.clone(),
            resets: model.inner.resets,
            ran: model.ran.clone(),
            prompt_tokens: stats.prompt_tokens,
        }
    }

    #[test]
    fn changed_prompt_rewinds_to_the_common_prefix() {
        let seen = two_prompts(true, &[0, 1, 2, 5], &[0, 1, 9, 9, 9]);
        assert_eq!(seen.rewinds, vec![2]);
        assert_eq!(seen.resets, 0);
        assert_eq!(seen.ran, vec![9, 9, 9]);
        assert_eq!(seen.prompt_tokens, 3);
    }

    /// A prompt that is a prefix of the context still runs its last token,
    /// because the sample after it needs that token's logits.
    #[test]
    fn a_shorter_prompt_reruns_its_last_token() {
        let seen = two_prompts(true, &[0, 1, 2, 5], &[0, 1]);
        assert_eq!(seen.rewinds, vec![1]);
        assert_eq!(seen.ran, vec![1]);
        assert_eq!(seen.prompt_tokens, 1);
    }

    #[test]
    fn a_refused_rewind_resets_and_prefills_everything() {
        let seen = two_prompts(false, &[0, 1, 2, 5], &[0, 1, 9, 9, 9]);
        assert_eq!(seen.rewinds, vec![2]);
        assert_eq!(seen.resets, 1);
        assert_eq!(seen.ran, vec![0, 1, 9, 9, 9]);
        assert_eq!(seen.prompt_tokens, 5);
    }

    /// Nothing in common: no rewind is asked for, the model resets.
    #[test]
    fn a_prompt_with_no_common_prefix_resets() {
        let seen = two_prompts(true, &[0, 1], &[7, 1]);
        assert!(seen.rewinds.is_empty());
        assert_eq!(seen.resets, 1);
    }

    #[test]
    fn extended_prompt_reuses_context() {
        let model = FakeModel::new(logits(&[3, 4, 5, 6]));
        let mut g = Generator::new(model, greedy(), FakeDecoder, vec![]);
        let _ = g.run(&[0], 1, None).unwrap();
        // The new prompt extends the previous context, so no reset happens and
        // the model continues from its existing state.
        let (out, _) = g.run(&[0, 3, 1], 1, None).unwrap();
        assert_eq!(out, vec![0, 3, 1, 5]);
    }

    struct CheckpointModel {
        pos: usize,
        resets: usize,
        checkpoints: Vec<usize>,
        rewound_to: Vec<usize>,
        ran: Vec<i32>,
        prefill_calls: Vec<usize>,
        prefill_no_logits_calls: Vec<usize>,
    }

    impl CheckpointModel {
        fn new() -> Self {
            Self {
                pos: 0,
                resets: 0,
                checkpoints: Vec::new(),
                rewound_to: Vec::new(),
                ran: Vec::new(),
                prefill_calls: Vec::new(),
                prefill_no_logits_calls: Vec::new(),
            }
        }

        fn clear_turn_trace(&mut self) {
            self.ran.clear();
            self.prefill_calls.clear();
            self.prefill_no_logits_calls.clear();
        }
    }

    impl Model for CheckpointModel {
        fn forward_token(&mut self, id: i32) -> Result<Vec<f32>, String> {
            self.pos += 1;
            self.ran.push(id);
            Ok(vec![1.0, 0.0, 0.0, 0.0])
        }

        fn prefill(&mut self, ids: &[i32]) -> Result<Vec<f32>, String> {
            self.prefill_calls.push(ids.len());
            let mut last = Vec::new();
            for &id in ids {
                last = self.forward_token(id)?;
            }
            Ok(last)
        }

        fn prefill_no_logits(&mut self, ids: &[i32]) -> Result<(), String> {
            self.prefill_no_logits_calls.push(ids.len());
            for &id in ids {
                let _ = self.forward_token(id)?;
            }
            Ok(())
        }

        fn reset(&mut self) {
            self.pos = 0;
            self.resets += 1;
            self.checkpoints.clear();
        }

        fn needs_checkpoint(&self) -> bool {
            true
        }

        fn checkpoint(&mut self) {
            self.checkpoints.push(self.pos);
        }

        fn rewind_to(&mut self, pos: usize) -> Option<usize> {
            let ckpt = self
                .checkpoints
                .iter()
                .copied()
                .filter(|&c| c <= pos)
                .max()?;
            self.pos = ckpt;
            self.rewound_to.push(ckpt);
            Some(ckpt)
        }
    }

    #[test]
    fn checkpointing_model_reuses_prefix_across_thinking_strip_rewind() {
        let mut g = Generator::new(CheckpointModel::new(), greedy(), FakeDecoder, vec![]);
        // Turn 1: 24 tokens meets the default threshold; Pass 1 skips logits for
        // the 16-token prefix, checkpoints at 16, and Pass 2 prefills the 8-token tail.
        let turn1: Vec<i32> = (0..24).collect();
        let (_, stats1) = g.run(&turn1, 0, None).unwrap();
        assert_eq!(stats1.prompt_tokens, 24);
        assert_eq!(g.model().checkpoints, vec![16]);
        assert_eq!(g.model().prefill_no_logits_calls, vec![16]);
        assert_eq!(g.model().prefill_calls, vec![8]);

        // Turn 2 strips the last 2 tokens of turn 1 (e.g. `<think>\n`) and adds 5 new tokens.
        // `common == 22`, `rewind(22)` would fail on recurrent models, `rewind_to(22)` hits 16.
        // The 11-token suffix is below the split threshold so it runs in a single pass.
        g.model_mut().clear_turn_trace();
        let mut turn2: Vec<i32> = (0..22).collect();
        turn2.extend_from_slice(&[90, 91, 92, 93, 94]);
        let (out2, stats2) = g.run(&turn2, 0, None).unwrap();
        assert_eq!(out2, turn2);
        assert_eq!(g.model().resets, 0, "must not fall back to full reset");
        assert_eq!(g.model().rewound_to, vec![16]);
        assert_eq!(g.model().ran, turn2[16..]);
        assert_eq!(stats2.prompt_tokens, turn2.len() - 16);
        assert!(g.model().prefill_no_logits_calls.is_empty());
        assert_eq!(g.model().prefill_calls, vec![turn2.len() - 16]);
    }

    #[test]
    fn checkpointing_model_short_prompt_uses_single_prefill_pass() {
        for len in [9usize, 16, 23] {
            let mut g = Generator::new(CheckpointModel::new(), greedy(), FakeDecoder, vec![]);
            let prompt: Vec<i32> = (0..len as i32).collect();
            let (out, stats) = g.run(&prompt, 0, None).unwrap();
            assert_eq!(out, prompt);
            assert_eq!(stats.prompt_tokens, len);
            assert!(
                g.model().checkpoints.is_empty(),
                "prompt of length {len} should not split for a checkpoint"
            );
            assert!(g.model().prefill_no_logits_calls.is_empty());
            assert_eq!(g.model().prefill_calls, vec![len]);
        }
    }

    #[test]
    fn checkpointing_model_disabling_prefix_checkpoint_uses_single_prefill_pass() {
        let mut g = Generator::new(CheckpointModel::new(), greedy(), FakeDecoder, vec![]);
        assert!(g.checkpoint_prefix());
        g.set_checkpoint_prefix(false);
        assert!(!g.checkpoint_prefix());

        let prompt: Vec<i32> = (0..38).collect();
        let (out, stats) = g.run(&prompt, 0, None).unwrap();
        assert_eq!(out, prompt);
        assert_eq!(stats.prompt_tokens, 38);
        assert!(g.model().checkpoints.is_empty());
        assert!(g.model().prefill_no_logits_calls.is_empty());
        assert_eq!(g.model().prefill_calls, vec![38]);

        // Re-enabling restores checkpointing on subsequent prompts.
        g.reset();
        g.model_mut().clear_turn_trace();
        g.set_checkpoint_prefix(true);
        let (_, stats2) = g.run(&prompt, 0, None).unwrap();
        assert_eq!(stats2.prompt_tokens, 38);
        assert_eq!(g.model().checkpoints, vec![30]);
        assert_eq!(g.model().prefill_no_logits_calls, vec![30]);
        assert_eq!(g.model().prefill_calls, vec![8]);
    }

    #[test]
    fn checkpointing_model_custom_min_prefix_controls_split_threshold() {
        let mut g = Generator::new(CheckpointModel::new(), greedy(), FakeDecoder, vec![]);
        assert_eq!(g.min_checkpoint_prefix(), DEFAULT_MIN_CHECKPOINT_PREFIX);
        g.set_min_checkpoint_prefix(64);
        assert_eq!(g.min_checkpoint_prefix(), 64);

        // 38 tokens has a 30-token prefix before the tail margin (< 64), so it runs in one pass.
        let short_prompt: Vec<i32> = (0..38).collect();
        let (_, short_stats) = g.run(&short_prompt, 0, None).unwrap();
        assert_eq!(short_stats.prompt_tokens, 38);
        assert!(g.model().checkpoints.is_empty());
        assert!(g.model().prefill_no_logits_calls.is_empty());
        assert_eq!(g.model().prefill_calls, vec![38]);

        // 72 tokens has a 64-token prefix (>= 64), so it checkpoints at 64 and reuses on turn 2.
        g.reset();
        g.model_mut().clear_turn_trace();
        let long_prompt: Vec<i32> = (0..72).collect();
        let (_, long_stats) = g.run(&long_prompt, 0, None).unwrap();
        assert_eq!(long_stats.prompt_tokens, 72);
        assert_eq!(g.model().checkpoints, vec![64]);
        assert_eq!(g.model().prefill_no_logits_calls, vec![64]);
        assert_eq!(g.model().prefill_calls, vec![8]);

        g.model_mut().clear_turn_trace();
        let mut turn2: Vec<i32> = (0..68).collect();
        turn2.extend_from_slice(&[200, 201, 202, 203]);
        let (out2, stats2) = g.run(&turn2, 0, None).unwrap();
        assert_eq!(out2, turn2);
        assert_eq!(g.model().rewound_to, vec![64]);
        assert_eq!(stats2.prompt_tokens, turn2.len() - 64);
        assert!(g.model().prefill_no_logits_calls.is_empty());
        assert_eq!(g.model().prefill_calls, vec![turn2.len() - 64]);
    }

    #[test]
    fn checkpointing_model_append_only_turn_does_not_rewind() {
        let mut g = Generator::new(CheckpointModel::new(), greedy(), FakeDecoder, vec![]);
        let turn1: Vec<i32> = (0..24).collect();
        g.run(&turn1, 0, None).unwrap();
        assert_eq!(g.model().checkpoints, vec![16]);

        g.model_mut().clear_turn_trace();
        let mut turn2 = turn1.clone();
        turn2.extend_from_slice(&[80, 81, 82]);
        let (out2, stats2) = g.run(&turn2, 0, None).unwrap();
        assert_eq!(out2, turn2);
        assert!(g.model().rewound_to.is_empty());
        assert_eq!(g.model().ran, vec![80, 81, 82]);
        assert_eq!(stats2.prompt_tokens, 3);
        assert!(g.model().prefill_no_logits_calls.is_empty());
        assert_eq!(g.model().prefill_calls, vec![3]);
    }

    #[test]
    fn streams_decoded_tokens() {
        let model = FakeModel::new(logits(&[3, 4, 5, 6]));
        let mut g = Generator::new(model, greedy(), FakeDecoder, vec![5]);
        let mut text = String::new();
        let _ = g
            .run(&[0], 10, Some(&mut |s: &str| text.push_str(s)))
            .unwrap();
        assert_eq!(text, "<3><4>");
    }

    #[test]
    fn streaming_preserves_split_characters_and_flushes_truncated_utf8_once() {
        struct Bytes;
        impl Decoder for Bytes {
            fn decode(&self, _: &[i32]) -> Result<String, String> {
                unreachable!()
            }
            fn decode_token_bytes(&self, id: i32) -> Result<Vec<u8>, String> {
                match id {
                    1 => Ok(b"hi\xe2".to_vec()),
                    2 => Ok(vec![0x86]),
                    3 => Ok(b"\x92!\xffx\xc3".to_vec()),
                    _ => Err("unexpected token".into()),
                }
            }
        }
        let model = FakeModel::new(logits(&[1, 2, 3, 4]));
        let mut g = Generator::new(model, greedy(), Bytes, vec![4]);
        let mut text = String::new();
        g.run(&[0], 8, Some(&mut |s| text.push_str(s))).unwrap();
        assert_eq!(text, "hi\u{2192}!\u{fffd}x\u{fffd}");
    }

    #[test]
    fn stop_id_outside_vocab_is_not_a_stop() {
        struct VocabDecoder;
        impl Decoder for VocabDecoder {
            fn decode(&self, ids: &[i32]) -> Result<String, String> {
                Ok(format!("<{}>", ids[0]))
            }
            fn vocab_size(&self) -> Option<usize> {
                Some(8)
            }
        }
        let model = FakeModel::new(logits(&[3, 4, 5, 6]));
        let mut g = Generator::new(model, greedy(), VocabDecoder, vec![100]);
        let (out, stats) = g.run(&[0], 2, None).unwrap();
        assert_eq!(out, vec![0, 3, 4]);
        assert_eq!(stats.tokens_generated, 2);
    }

    struct StubDraft {
        tokens: usize,
        confidence: f64,
        drafted: i32,
        conf: f32,
        row: Vec<f32>,
    }

    impl SpeculativeDraft for StubDraft {
        fn speculator(&self) -> Speculator {
            Speculator {
                tokens: self.tokens,
                confidence: self.confidence,
            }
        }

        fn room(&self) -> usize {
            16
        }

        fn truncate(&mut self, _pos: usize) {}

        fn speculate(
            &mut self,
            anchor: i32,
            _n: usize,
            oracle: &mut dyn SpeculateOracle,
        ) -> Result<(Vec<i32>, SpeculateNext), String> {
            let mut row = self.row.clone();
            match oracle.verify(0, &mut row, self.drafted, self.conf) {
                VerifyAction::Accept => Ok((
                    vec![anchor, self.drafted],
                    SpeculateNext::Logits(self.row.clone()),
                )),
                VerifyAction::Reject(rep) => Ok((vec![anchor], SpeculateNext::Token(rep))),
            }
        }
    }

    struct SpecModel {
        draft: StubDraft,
    }

    impl Model for SpecModel {
        fn forward_token(&mut self, _id: i32) -> Result<Vec<f32>, String> {
            let mut v = vec![0.0f32; 16];
            v[5] = 10.0;
            Ok(v)
        }

        fn reset(&mut self) {}

        fn speculative_draft(&mut self) -> Option<&mut dyn SpeculativeDraft> {
            Some(&mut self.draft)
        }
    }

    fn spec_row() -> Vec<f32> {
        let mut v = vec![0.0f32; 16];
        v[7] = 10.0;
        v
    }

    fn speculative_output(confidence: f64, conf: f32, drafted: i32) -> Vec<i32> {
        let model = SpecModel {
            draft: StubDraft {
                tokens: 4,
                confidence,
                drafted,
                conf,
                row: spec_row(),
            },
        };
        let mut g = Generator::new(model, greedy(), FakeDecoder, vec![]);
        let (out, _) = g.run(&[0, 1], 4, None).unwrap();
        out
    }

    #[test]
    fn speculative_acceptance_matches_the_target_sample() {
        // The row's argmax is 7. A drafted 7 is accepted; a drafted 9 is not.
        assert!(speculative_output(0.0, 0.0, 7).contains(&7));
        assert!(!speculative_output(0.0, 1.0, 9).contains(&9));
    }

    #[test]
    fn confidence_override_accepts_a_rejected_draft() {
        // A target mismatch is still accepted when the draft is confident
        // enough; a low confidence leaves the rejection in place.
        assert!(speculative_output(0.9, 0.95, 9).contains(&9));
        assert!(!speculative_output(0.9, 0.5, 9).contains(&9));
        assert!(!speculative_output(1.1, 1.0, 9).contains(&9));
    }

    #[test]
    fn stochastic_speculative_accepts_matching_draft_logits() {
        struct MatchingStochasticDraft {
            logits: Vec<f32>,
        }

        impl SpeculativeDraft for MatchingStochasticDraft {
            fn speculator(&self) -> Speculator {
                Speculator {
                    tokens: 3,
                    confidence: 0.0,
                }
            }

            fn room(&self) -> usize {
                32
            }

            fn truncate(&mut self, _pos: usize) {}

            fn speculate(
                &mut self,
                anchor: i32,
                n: usize,
                oracle: &mut dyn SpeculateOracle,
            ) -> Result<(Vec<i32>, SpeculateNext), String> {
                let mut drafted = Vec::with_capacity(n);
                for _ in 0..n {
                    let mut dl = self.logits.clone();
                    let tok = if oracle.needs_draft_logits() {
                        oracle.sample_draft(&mut dl)
                    } else {
                        0
                    };
                    drafted.push(tok);
                }
                let mut accepted = vec![anchor];
                for (k, &tok) in drafted.iter().enumerate() {
                    let mut tl = self.logits.clone();
                    match oracle.verify(k, &mut tl, tok, 0.0) {
                        VerifyAction::Accept => accepted.push(tok),
                        VerifyAction::Reject(rep) => {
                            return Ok((accepted, SpeculateNext::Token(rep)));
                        }
                    }
                }
                Ok((accepted, SpeculateNext::Logits(self.logits.clone())))
            }
        }

        struct MatchingModel {
            draft: MatchingStochasticDraft,
        }

        impl Model for MatchingModel {
            fn forward_token(&mut self, _id: i32) -> Result<Vec<f32>, String> {
                Ok(self.draft.logits.clone())
            }

            fn reset(&mut self) {}

            fn speculative_draft(&mut self) -> Option<&mut dyn SpeculativeDraft> {
                Some(&mut self.draft)
            }
        }

        let logits = vec![2.0, 1.5, 1.0, 0.5, 0.0, -0.5, -1.0, -1.5];
        let model = MatchingModel {
            draft: MatchingStochasticDraft { logits },
        };
        let sampler = Sampler::new(SamplerConfig {
            seed: 42,
            temperature: 0.8,
            top_k: 8,
            top_p: 0.95,
            repeat_penalty: 1.0,
            ..Default::default()
        });
        let mut g = Generator::new(model, sampler, FakeDecoder, vec![]);
        let (_out, stats) = g.run(&[0], 40, None).unwrap();
        assert!(stats.spec_rounds > 0);
        assert_eq!(stats.spec_accepted, stats.spec_drafted);
    }

    #[test]
    fn prefill_hook_runs_once_for_a_multi_token_prompt() {
        use std::cell::Cell;
        use std::rc::Rc;

        struct Counting {
            forward: Rc<Cell<usize>>,
            prefill: Rc<Cell<usize>>,
        }
        impl Model for Counting {
            fn forward_token(&mut self, _id: i32) -> Result<Vec<f32>, String> {
                self.forward.set(self.forward.get() + 1);
                Ok(vec![0.0, 1.0])
            }
            fn prefill(&mut self, _ids: &[i32]) -> Result<Vec<f32>, String> {
                self.prefill.set(self.prefill.get() + 1);
                Ok(vec![0.0, 1.0])
            }
            fn reset(&mut self) {}
        }

        let forward = Rc::new(Cell::new(0));
        let prefill = Rc::new(Cell::new(0));
        let model = Counting {
            forward: Rc::clone(&forward),
            prefill: Rc::clone(&prefill),
        };
        let mut g = Generator::new(model, greedy(), FakeDecoder, vec![]);

        // Three new tokens go through the hook once, not three forwards.
        let _ = g.run(&[0, 1, 2], 0, None).unwrap();
        assert_eq!(prefill.get(), 1);
        assert_eq!(forward.get(), 0);

        // Extending the context by one token takes the single-token path.
        let _ = g.run(&[0, 1, 2, 3], 0, None).unwrap();
        assert_eq!(prefill.get(), 1);
        assert_eq!(forward.get(), 1);
    }

    #[test]
    fn seeded_generator_is_deterministic() {
        let cfg = SamplerConfig {
            seed: 7,
            temperature: 0.8,
            top_k: 8,
            top_p: 1.0,
            ..Default::default()
        };
        let seq: Vec<Vec<f32>> = (0..16)
            .map(|i| (0..8).map(|j| ((i * 8 + j) % 5) as f32).collect())
            .collect();
        let mut a = Generator::new(
            FakeModel::new(seq.clone()),
            Sampler::with_rng(cfg, Box::new(SplitMix64::new(7))),
            FakeDecoder,
            vec![],
        );
        let mut b = Generator::new(
            FakeModel::new(seq),
            Sampler::with_rng(cfg, Box::new(SplitMix64::new(7))),
            FakeDecoder,
            vec![],
        );
        let (oa, _) = a.run(&[0], 5, None).unwrap();
        let (ob, _) = b.run(&[0], 5, None).unwrap();
        assert_eq!(oa, ob);
    }

    fn one_hot(vocab: usize, target: i32) -> Vec<f32> {
        let mut v = vec![-1.0f32; vocab];
        v[target as usize] = 10.0;
        v
    }

    struct GreedyCapableModel {
        inner: FakeModel,
        greedy_calls: usize,
        forward_calls: usize,
    }

    impl GreedyCapableModel {
        fn new(seq: Vec<Vec<f32>>) -> Self {
            Self {
                inner: FakeModel::new(seq),
                greedy_calls: 0,
                forward_calls: 0,
            }
        }
    }

    impl Model for GreedyCapableModel {
        fn forward_token(&mut self, id: i32) -> Result<Vec<f32>, String> {
            self.forward_calls += 1;
            self.inner.forward_token(id)
        }

        fn reset(&mut self) {
            self.inner.reset();
        }

        fn forward_token_greedy(&mut self, id: i32) -> Option<Result<i32, String>> {
            self.greedy_calls += 1;
            Some(self.inner.forward_token(id).map(|logits| {
                logits
                    .iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| a.total_cmp(b))
                    .map(|(idx, _)| idx as i32)
                    .unwrap_or(0)
            }))
        }
    }

    #[test]
    fn device_greedy_fast_path_used_when_sampler_allows() {
        let top_one = Sampler::new(SamplerConfig {
            temperature: 0.8,
            top_k: 1,
            ..Default::default()
        });
        for sampler in [greedy(), top_one] {
            let model = GreedyCapableModel::new(vec![
                one_hot(4, 1), // prompt token
                one_hot(4, 3), // greedy step 1
                one_hot(4, 2), // greedy step 2 (stop)
            ]);
            let mut g = Generator::new(model, sampler, FakeDecoder, vec![2]);
            let (out, stats) = g.run(&[0], 10, None).unwrap();
            assert_eq!(out, vec![0, 1, 3]);
            assert_eq!(stats.tokens_generated, 2);
            assert_eq!(g.model().forward_calls, 1);
            assert_eq!(g.model().greedy_calls, 2);
        }
    }

    #[test]
    fn device_greedy_skipped_when_repeat_penalty_is_active() {
        let model = GreedyCapableModel::new(vec![one_hot(4, 1), one_hot(4, 3), one_hot(4, 2)]);
        let sampler = Sampler::new(SamplerConfig {
            temperature: 0.0,
            repeat_penalty: 1.2,
            ..Default::default()
        });
        let mut g = Generator::new(model, sampler, FakeDecoder, vec![2]);
        let (out, stats) = g.run(&[0], 10, None).unwrap();
        assert_eq!(out, vec![0, 1, 3]);
        assert_eq!(stats.tokens_generated, 2);
        assert_eq!(g.model().greedy_calls, 0);
        assert_eq!(g.model().forward_calls, 3);
    }

    #[test]
    fn cancellation_before_prefill_does_no_work() {
        let model = FakeModel::new(vec![one_hot(4, 1)]);
        let mut g = Generator::new(model, greedy(), FakeDecoder, vec![]);
        let cancel = AtomicBool::new(true);
        let (out, stats) = g
            .run_cancellable(&[0, 1], None, 5, Some(&cancel), None)
            .unwrap();
        assert!(out.is_empty());
        assert_eq!(stats.prompt_tokens, 0);
        assert_eq!(stats.tokens_generated, 0);
        assert!(stats.cancelled);
    }

    #[test]
    fn cancellation_mid_generation_stops_immediately() {
        let model = FakeModel::new(vec![
            one_hot(5, 1),
            one_hot(5, 2),
            one_hot(5, 3),
            one_hot(5, 4),
        ]);
        let mut g = Generator::new(model, greedy(), FakeDecoder, vec![]);
        let cancel = AtomicBool::new(false);
        let mut emitted = 0usize;
        let mut stream = |_text: &str| {
            emitted += 1;
            if emitted == 2 {
                cancel.store(true, Ordering::Relaxed);
            }
        };
        let (out, stats) = g
            .run_cancellable(&[0], None, 10, Some(&cancel), Some(&mut stream))
            .unwrap();
        assert_eq!(out, vec![0, 1, 2]);
        assert_eq!(stats.tokens_generated, 2);
        assert!(stats.cancelled);
        assert_eq!(g.context(), &[0, 1, 2]);
    }

    #[test]
    fn prefill_logits_reuses_prefix_via_rewind_and_syncs_context() {
        let mut g = Generator::new(RewindModel::new(true), greedy(), FakeDecoder, vec![]);
        let (first_logits, first_n) = g.prefill_logits(&[10, 20, 30, 40]).unwrap();
        assert_eq!(first_n, 4);
        assert_eq!(first_logits.len(), 8);
        assert_eq!(g.context(), &[10, 20, 30, 40]);

        g.model_mut().ran.clear();
        let (second_logits, second_n) = g.prefill_logits(&[10, 20, 99, 100]).unwrap();
        assert_eq!(second_n, 2);
        assert_eq!(second_logits.len(), 8);
        assert_eq!(g.model().rewinds, vec![2]);
        assert_eq!(g.model().inner.resets, 0);
        assert_eq!(g.model().ran, vec![99, 100]);
        assert_eq!(g.context(), &[10, 20, 99, 100]);

        // Re-evaluating the exact same prompt still runs the final token so
        // fresh logits are returned.
        g.model_mut().ran.clear();
        let (same_logits, same_n) = g.prefill_logits(&[10, 20, 99, 100]).unwrap();
        assert_eq!(same_n, 1);
        assert_eq!(same_logits.len(), 8);
        assert_eq!(g.model().rewinds, vec![2, 3]);
        assert_eq!(g.model().ran, vec![100]);
        assert_eq!(g.context(), &[10, 20, 99, 100]);
    }

    #[test]
    fn prefill_logits_resets_when_rewind_is_refused() {
        let mut g = Generator::new(RewindModel::new(false), greedy(), FakeDecoder, vec![]);
        let (_, first_n) = g.prefill_logits(&[1, 2, 3, 4]).unwrap();
        assert_eq!(first_n, 4);

        g.model_mut().ran.clear();
        let (logits, second_n) = g.prefill_logits(&[1, 2, 8, 9]).unwrap();
        assert_eq!(logits.len(), 8);
        assert_eq!(second_n, 4);
        assert_eq!(g.model().rewinds, vec![2]);
        assert_eq!(g.model().inner.resets, 1);
        assert_eq!(g.model().ran, vec![1, 2, 8, 9]);
        assert_eq!(g.context(), &[1, 2, 8, 9]);
    }

    #[test]
    fn prefill_logits_rejects_empty_prompt() {
        let mut g = Generator::new(RewindModel::new(true), greedy(), FakeDecoder, vec![]);
        assert!(g.prefill_logits(&[]).is_err());
    }

    /// A model whose greedy next token is `(3 * last + 1) % 11`, so from 0
    /// it cycles 0, 1, 4, 2, 7. `history` is every token forwarded and kept,
    /// which after a run must equal the generator's context.
    struct ChainModel {
        history: Vec<i32>,
        block_start: Option<usize>,
    }

    impl ChainModel {
        fn new() -> Self {
            Self {
                history: Vec::new(),
                block_start: None,
            }
        }

        fn row(id: i32) -> Vec<f32> {
            let mut row = vec![0.0; 11];
            row[((3 * id + 1) % 11) as usize] = 1.0;
            row
        }
    }

    impl Model for ChainModel {
        fn forward_token(&mut self, id: i32) -> Result<Vec<f32>, String> {
            self.history.push(id);
            Ok(Self::row(id))
        }

        fn reset(&mut self) {
            self.history.clear();
        }

        fn forward_block(&mut self, ids: &[i32]) -> Option<Result<Vec<Vec<f32>>, String>> {
            self.block_start = Some(self.history.len());
            self.history.extend_from_slice(ids);
            Some(Ok(ids.iter().map(|&id| Self::row(id)).collect()))
        }

        fn commit_block(&mut self, keep: usize) -> Result<(), String> {
            let start = self.block_start.take().ok_or("no pending block")?;
            self.history.truncate(start + keep);
            Ok(())
        }
    }

    fn chain_run(prompt: &[i32], steps: i64, stop: Vec<i32>, lookup: bool) -> (Vec<i32>, Stats) {
        let mut g = Generator::new(ChainModel::new(), greedy(), FakeDecoder, stop);
        g.set_lookup(lookup.then(|| PromptLookup::new(6)));
        let (out, stats) = g.run(prompt, steps, None).unwrap();
        // The plain loop forwards every committed token; lookup must too.
        assert_eq!(g.model().history, out, "model state diverged from context");
        (out, stats)
    }

    #[test]
    fn lookup_matches_plain_through_rejections_and_acceptances() {
        // After the first anchor (4) the context ends [1, 4], which earlier
        // continued 9, 9: a wrong draft. Later rounds copy the cycle and hit.
        let prompt = [1, 4, 9, 9, 0, 1];
        for steps in [1, 2, 7, 23] {
            let (want, _) = chain_run(&prompt, steps, vec![], false);
            let (got, stats) = chain_run(&prompt, steps, vec![], true);
            assert_eq!(got, want, "steps {steps}");
            if steps == 23 {
                assert!(stats.spec_accepted > 0, "nothing accepted");
                assert!(stats.spec_accepted < stats.spec_drafted, "nothing rejected");
            }
        }
    }

    #[test]
    fn lookup_stops_on_a_stop_token_inside_an_accepted_draft() {
        // The cycle 0, 1, 4, 2, 7 is in the prompt, so 7 arrives inside an
        // accepted draft and must end the run without being committed.
        let prompt = [0, 1, 4, 2, 7, 0, 1];
        let (want, _) = chain_run(&prompt, 20, vec![7], false);
        let (got, stats) = chain_run(&prompt, 20, vec![7], true);
        assert_eq!(got, want);
        assert_eq!(got, vec![0, 1, 4, 2, 7, 0, 1, 4, 2]);
        assert!(stats.spec_rounds > 0, "lookup never drafted");
    }

    #[test]
    fn lookup_index_drafts_a_known_document_and_plain_run_matches_without_it() {
        fn run(with_index: bool) -> (Vec<i32>, Stats, String) {
            let mut g = Generator::new(ChainModel::new(), greedy(), FakeDecoder, vec![]);
            g.set_lookup(Some(PromptLookup::new(4)));
            if with_index {
                let mut index = LookupIndex::new();
                index.add_tokens(&[8, 3, 10, 9, 6]);
                g.set_lookup_index(Some(Arc::new(index)));
            }
            let mut text = String::new();
            let (out, stats) = g
                .run(&[8], 4, Some(&mut |chunk| text.push_str(chunk)))
                .unwrap();
            assert_eq!(g.model().history, out, "model state diverged from context");
            (out, stats, text)
        }

        let (plain, plain_stats, plain_text) = run(false);
        let (indexed, indexed_stats, indexed_text) = run(true);
        assert_eq!(indexed, vec![8, 3, 10, 9, 6]);
        assert_eq!(indexed, plain);
        assert_eq!(indexed_text, "<3><10><9><6>");
        assert_eq!(indexed_text, plain_text);
        assert_eq!(plain_stats.spec_rounds, 0);
        assert_eq!(plain_stats.spec_accepted, 0);
        assert_eq!(indexed_stats.spec_rounds, 1);
        assert_eq!(indexed_stats.spec_accepted, 3);
    }

    #[test]
    fn logit_processor_forces_think_close_and_skips_device_greedy_while_active() {
        use mantle_decoding::think_budget::{
            CloseReason, ThinkBudgetConfig, ThinkBudgetController, ThinkBudgetPolicy,
        };

        struct GreedyCountingModel {
            picks: Vec<usize>,
            i: usize,
            device_greedy_calls: usize,
        }

        impl Model for GreedyCountingModel {
            fn forward_token(&mut self, _id: i32) -> Result<Vec<f32>, String> {
                let p = self.picks.get(self.i).copied().unwrap_or(1);
                self.i += 1;
                let mut v = vec![0.0f32; 8];
                v[p] = 10.0;
                Ok(v)
            }

            fn forward_token_greedy(&mut self, _id: i32) -> Option<Result<i32, String>> {
                self.device_greedy_calls += 1;
                let p = self.picks.get(self.i).copied().unwrap_or(1);
                self.i += 1;
                Some(Ok(p as i32))
            }

            fn reset(&mut self) {
                self.i = 0;
            }
        }

        // Prompt token 0 -> emits open(5), think(2), think(3), then forced close(6), then answer(4), answer(1).
        let model = GreedyCountingModel {
            picks: vec![5, 2, 3, 2, 4, 1, 1],
            i: 0,
            device_greedy_calls: 0,
        };
        let mut g = Generator::new(model, greedy(), FakeDecoder, vec![7]);
        let mut ctrl = ThinkBudgetController::new(ThinkBudgetConfig {
            open_tokens: vec![5],
            close_tokens: vec![6],
            boundary_tokens: vec![],
            starts_inside_thinking: false,
            suppress_reopen: false,
            policy: ThinkBudgetPolicy::HardCutoff { budget: 2 },
        });
        let (out, stats) = g
            .run_with_processor(&[0], None, 6, None, Some(&mut ctrl), None)
            .unwrap();
        assert_eq!(out, vec![0, 5, 2, 3, 6, 4, 1]);
        assert_eq!(stats.tokens_generated, 6);
        assert_eq!(ctrl.stats().think_tokens, 2);
        assert_eq!(ctrl.stats().answer_tokens, 2);
        assert_eq!(ctrl.stats().close_reason, CloseReason::HardCap);
        // Once thinking closed with suppress_reopen=false, is_active() turned
        // false and device greedy re-engaged for the answer tokens.
        assert!(
            g.model().device_greedy_calls >= 2,
            "device greedy should resume after processor becomes inactive, got {}",
            g.model().device_greedy_calls
        );
    }

    /// A model with both `forward_block`/`commit_block` (for lookup) and a
    /// `SpeculativeDraft` (for neural fallback) over `ChainModel`, to verify
    /// the Lookup -> Neural cascade keeps exact parity and draft-state sync.
    struct CascadeModel {
        inner: ChainModel,
        draft_pos: usize,
        neural_calls: usize,
        prefetch_calls: usize,
        last_drafted: usize,
        truncate_to: Option<usize>,
    }

    impl CascadeModel {
        fn new() -> Self {
            Self {
                inner: ChainModel::new(),
                draft_pos: 0,
                neural_calls: 0,
                prefetch_calls: 0,
                last_drafted: 0,
                truncate_to: None,
            }
        }
    }

    impl Model for CascadeModel {
        fn forward_token(&mut self, id: i32) -> Result<Vec<f32>, String> {
            let row = self.inner.forward_token(id)?;
            self.draft_pos = self.inner.history.len();
            Ok(row)
        }

        fn reset(&mut self) {
            self.inner.reset();
            self.draft_pos = 0;
        }

        fn forward_block(&mut self, ids: &[i32]) -> Option<Result<Vec<Vec<f32>>, String>> {
            assert_eq!(
                self.draft_pos,
                self.inner.history.len(),
                "draft cache out of sync before forward_block"
            );
            self.inner.forward_block(ids)
        }

        fn commit_block(&mut self, keep: usize) -> Result<(), String> {
            self.inner.commit_block(keep)?;
            self.draft_pos = self.inner.history.len();
            Ok(())
        }

        fn speculative_draft(&mut self) -> Option<&mut dyn SpeculativeDraft> {
            Some(self)
        }

        fn prefetch_tokens(&mut self, ids: &[i32]) {
            if !ids.is_empty() {
                self.prefetch_calls += 1;
            }
        }
    }

    impl SpeculativeDraft for CascadeModel {
        fn speculator(&self) -> Speculator {
            Speculator {
                tokens: 4,
                confidence: 0.0,
            }
        }

        fn room(&self) -> usize {
            64usize.saturating_sub(self.inner.history.len())
        }

        fn truncate(&mut self, pos: usize) {
            self.draft_pos = pos;
        }

        fn last_round_drafted(&self) -> Option<usize> {
            Some(self.last_drafted)
        }

        fn speculate(
            &mut self,
            anchor: i32,
            n: usize,
            oracle: &mut dyn SpeculateOracle,
        ) -> Result<(Vec<i32>, SpeculateNext), String> {
            assert_eq!(
                self.draft_pos,
                self.inner.history.len(),
                "draft cache out of sync before neural speculate"
            );
            self.neural_calls += 1;
            let actual_n = self.truncate_to.map_or(n, |cap| cap.min(n));
            self.last_drafted = actual_n;
            if actual_n == 0 {
                let row = self.forward_token(anchor)?;
                return Ok((vec![anchor], SpeculateNext::Logits(row)));
            }
            // Propose the exact cycle for the first two slots, wrong thereafter.
            let mut drafted = Vec::with_capacity(actual_n);
            let mut cur = anchor;
            for i in 0..actual_n {
                let tok = if i < 2 { (3 * cur + 1) % 11 } else { 0 };
                drafted.push(tok);
                cur = tok;
            }
            let mut block = vec![anchor];
            block.extend_from_slice(&drafted);
            let start = self.inner.history.len();
            let rows = self
                .inner
                .forward_block(&block)
                .expect("block")
                .expect("rows");
            let (k, next) = accept_block(&rows, &drafted, &[], oracle);
            self.inner.commit_block(1 + k)?;
            self.draft_pos = start + 1 + k;
            Ok((block[..1 + k].to_vec(), next))
        }
    }

    #[test]
    fn lookup_and_neural_cascade_matches_plain_and_routes_both_stages() {
        // Prompt starts with novel tokens so neural drafts first, then enters
        // the cycle present in the workspace index so lookup takes over.
        let prompt = [0, 1];
        let (want, _) = chain_run(&prompt, 16, vec![], false);

        let mut index = LookupIndex::new();
        // Cycle from 0 is: 0, 1, 4, 2, 7, 0, 1, ...
        // Put `[4, 2, 7, 0, 1]` in the index so `[0, 1, 4]` misses (triggering
        // neural fallback first), and once context reaches `[..., 4, 2, 7, 0]`
        // lookup hits.
        index.add_tokens(&[4, 2, 7, 0, 1]);

        let mut g = Generator::new(CascadeModel::new(), greedy(), FakeDecoder, vec![]);
        g.set_lookup(Some(PromptLookup {
            min_ngram: 3,
            max_ngram: 4,
            max_draft: 5,
        }));
        g.set_lookup_index(Some(Arc::new(index)));
        let (got, stats) = g.run(&prompt, 16, None).unwrap();
        let cstats = g.cascade_stats();

        assert_eq!(got, want, "cascade diverged from plain");
        assert_eq!(g.model().inner.history, got);
        assert_eq!(g.model().draft_pos, got.len());
        assert!(cstats.lookup_rounds > 0, "lookup stage never fired");
        assert!(cstats.neural_rounds > 0, "neural fallback never fired");
        assert_eq!(
            g.model().prefetch_calls,
            cstats.lookup_rounds,
            "every lookup verify block should prefetch"
        );
        assert_eq!(
            stats.spec_drafted,
            cstats.lookup_drafted + cstats.neural_drafted
        );
        assert_eq!(
            stats.spec_accepted,
            cstats.lookup_accepted + cstats.neural_accepted
        );
    }

    #[test]
    fn cascade_lookup_stop_token_leaves_stop_uncommitted_and_synced() {
        // Cycle from 0 is: 0, 1, 4, 2, 7, 0, 1, ...
        // Seed the index with the full cycle so lookup fires on the first round,
        // and place a stop token mid-draft so lookup must truncate before it.
        let prompt = [0, 1, 4];
        let (want, _) = chain_run(&prompt, 12, vec![7], false);

        let mut index = LookupIndex::new();
        index.add_tokens(&[0, 1, 4, 2, 7, 0, 1]);

        let mut g = Generator::new(CascadeModel::new(), greedy(), FakeDecoder, vec![7]);
        g.set_lookup(Some(PromptLookup {
            min_ngram: 2,
            max_ngram: 4,
            max_draft: 5,
        }));
        g.set_lookup_index(Some(Arc::new(index)));
        let (got, _) = g.run(&prompt, 12, None).unwrap();

        assert_eq!(got, want, "stop inside cascaded lookup diverged from plain");
        assert_eq!(g.model().inner.history, got);
        assert_eq!(g.model().draft_pos, got.len());
        assert!(g.cascade_stats().lookup_rounds > 0);
    }

    struct SpecStopModel {
        history: Vec<i32>,
    }

    impl Model for SpecStopModel {
        fn forward_token(&mut self, id: i32) -> Result<Vec<f32>, String> {
            self.history.push(id);
            let mut v = vec![0.0f32; 8];
            v[3] = 10.0;
            Ok(v)
        }

        fn reset(&mut self) {
            self.history.clear();
        }

        fn speculative_draft(&mut self) -> Option<&mut dyn SpeculativeDraft> {
            Some(self)
        }
    }

    impl SpeculativeDraft for SpecStopModel {
        fn speculator(&self) -> Speculator {
            Speculator {
                tokens: 4,
                confidence: 0.0,
            }
        }

        fn room(&self) -> usize {
            64
        }

        fn truncate(&mut self, pos: usize) {
            self.history.truncate(pos);
        }

        fn speculate(
            &mut self,
            anchor: i32,
            _n: usize,
            _oracle: &mut dyn SpeculateOracle,
        ) -> Result<(Vec<i32>, SpeculateNext), String> {
            let block = vec![anchor, 9, 4];
            for &tok in &block {
                self.forward_token(tok)?;
            }
            Ok((block, SpeculateNext::Token(5)))
        }
    }

    #[test]
    fn neural_speculation_stop_token_leaves_model_and_context_consistent() {
        let mut g = Generator::new(
            SpecStopModel {
                history: Vec::new(),
            },
            greedy(),
            FakeDecoder,
            vec![9],
        );
        let (got, stats) = g.run(&[1, 2], 10, None).unwrap();
        assert!(!stats.cancelled);
        assert_eq!(got, vec![1, 2, 3]);
        assert_eq!(
            g.model().history,
            got,
            "model committed tokens past the stop token"
        );
    }

    #[test]
    fn adaptive_truncation_reports_actual_drafted_including_zero_draft_fallback() {
        let prompt = [0, 1];
        let (want, _) = chain_run(&prompt, 12, vec![], false);

        for cap in [0usize, 1, 2] {
            let mut model = CascadeModel::new();
            model.truncate_to = Some(cap);
            let mut g = Generator::new(model, greedy(), FakeDecoder, vec![]);
            let (got, stats) = g.run(&prompt, 12, None).unwrap();
            assert_eq!(got, want, "cap {cap} diverged from plain");
            let cstats = g.cascade_stats();
            assert_eq!(stats.spec_drafted, cstats.neural_rounds * cap);
            if cap == 0 {
                assert_eq!(stats.spec_drafted, 0);
                assert_eq!(stats.spec_accepted, 0);
            }
        }
    }

    #[test]
    fn advance_lookup_commits_draft_and_stops_before_eos() {
        // Cycle from 0 is: 0, 1, 4, 2, 7, 0, 1, ...
        let prompt = [0, 1, 4];
        let mut g = Generator::new(CascadeModel::new(), greedy(), FakeDecoder, vec![7]);
        let mut index = LookupIndex::new();
        index.add_tokens(&[0, 1, 4, 2, 7, 0, 1]);
        g.set_lookup(Some(PromptLookup {
            min_ngram: 2,
            max_ngram: 4,
            max_draft: 5,
        }));
        g.set_lookup_index(Some(Arc::new(index)));

        let (mut logits, _) = g.prefill_logits(&prompt).unwrap();
        let mut sampler = greedy();
        let anchor = sampler.sample(&mut logits, &prompt, &[7]) as i32;
        assert_eq!(anchor, 2);

        // No-op when max_draft is 0: context and model state must remain untouched.
        assert_eq!(g.advance_lookup(anchor, 0, &mut sampler).unwrap(), None);
        assert_eq!(g.context(), &prompt);
        assert_eq!(g.model().inner.history, prompt);

        // With budget, lookup drafts [7, 0, 1], hits stop token 7 immediately,
        // commits only the anchor, and returns 7 as the next token.
        let step = g
            .advance_lookup(anchor, 5, &mut sampler)
            .unwrap()
            .expect("lookup should draft from index");
        assert!(step.accepted.is_empty());
        assert_eq!(step.next, 7);
        assert_eq!(g.context(), &[0, 1, 4, 2]);
        assert_eq!(g.model().inner.history, vec![0, 1, 4, 2]);
        assert_eq!(g.cascade_stats().lookup_rounds, 1);

        // Without a stop token in the cycle, lookup accepts multiple tokens and
        // matches plain greedy generation.
        let (want, _) = chain_run(&prompt, 6, vec![], false);
        let mut g2 = Generator::new(CascadeModel::new(), greedy(), FakeDecoder, vec![]);
        let mut index2 = LookupIndex::new();
        index2.add_tokens(&[0, 1, 4, 2, 7, 0, 1, 4, 2]);
        g2.set_lookup(Some(PromptLookup {
            min_ngram: 2,
            max_ngram: 4,
            max_draft: 5,
        }));
        g2.set_lookup_index(Some(Arc::new(index2)));
        let (mut logits2, _) = g2.prefill_logits(&prompt).unwrap();
        let mut out = prompt.to_vec();
        let mut next = sampler.sample(&mut logits2, &out, &[]) as i32;
        while out.len() < want.len() {
            out.push(next);
            let remaining = want.len() - out.len();
            if let Some(step) = g2.advance_lookup(next, remaining, &mut sampler).unwrap() {
                out.extend_from_slice(&step.accepted);
                next = step.next;
            } else {
                let mut l = g2.advance(next).unwrap();
                next = sampler.sample(&mut l, &out, &[]) as i32;
            }
        }
        assert_eq!(out, want);
        assert!(g2.cascade_stats().lookup_rounds > 0);
        assert!(g2.cascade_stats().lookup_accepted > 0);
    }
}
