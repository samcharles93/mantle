//! One loaded model and the code that runs a turn on it.
//!
//! A one-shot answer, a conversation and a side-by-side run all go through
//! [`load`] and [`stream_turn`], so each backend is wired up once. The session
//! underneath keeps the KV cache up to where the next prompt departs from the
//! last one, when the model can rewind.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use mantle_app::stops::stop_tokens_for_resolved;
use mantle_decoding::gen_config::GenDefaults;
use mantle_decoding::reasoning::{DeltaKind, Splitter, ThinkTags};
use mantle_decoding::sampler::Sampler;
use mantle_engine::dspark::{DSparkModel, load_dspark_for_target};
use mantle_engine::generate::{Model as GenModel, Stats};
use mantle_engine::inkling::InklingMtpModel;
use mantle_engine::loader::LoadOptions;
use mantle_engine::lookup::PromptLookup;
use mantle_engine::minicpmo_token_names;
use mantle_engine::multimodal::{
    ExpandedPrompt, MediaInput, MiniCpmoSyntax, expand_minicpmo_prompt, expand_prompt,
};
use mantle_engine::nextn_mtp::NextnMtpModel;
use mantle_engine::runner::Runner;
use mantle_engine::runtime::Instance;
use mantle_engine::session::{Session, TurnResult};
use mantle_tokenizer::Tokenizer;
use mantle_tokenizer::from_mcf::TokenizerPaths;

use crate::style::{self, Output, RunSummary};
use crate::{
    BackendRequest, Engine, Prepared, RenderedPrompt, RunArgs, SamplerOverrides, TokenizerDecoder,
    build_sampler_config, config, cpu_only, fit, kv_dtype, prepare_model_verified, verify,
};

/// Backend driver for continuous batching in `mantle serve`.
pub(crate) enum BatchDriver<'a> {
    Cpu(&'a mut mantle_engine::forward::Model),
    #[cfg(feature = "cuda")]
    Cuda(&'a mut mantle_cuda::DeviceModel),
}

/// What a model driver needs beyond [`GenModel`] to run a turn.
pub(crate) trait Backend: GenModel {
    /// The context length the caches were sized for.
    fn context_limit(&self) -> usize;
    /// The CPU instance whose encoders expand media, if this driver has one.
    fn media_instance(&self) -> Option<&Instance> {
        None
    }
    fn expand_media(
        &self,
        media: &MediaInput,
        tokens: &[i32],
        encode: &mut dyn FnMut(&str) -> Result<Vec<i32>, String>,
    ) -> Result<ExpandedPrompt, String> {
        let instance = self
            .media_instance()
            .ok_or("this backend cannot take images, video or audio")?;
        expand_prompt(instance, media, tokens, encode).map_err(|e| e.to_string())
    }
    /// Expands media with a tokenizer-derived MiniCPM-o syntax. Backends that
    /// keep their own expansion ignore the syntax and use [`Self::expand_media`].
    fn expand_media_syntax(
        &self,
        media: &MediaInput,
        _prompt: &str,
        tokens: &[i32],
        _syntax: &MiniCpmoSyntax,
        encode: &mut dyn FnMut(&str) -> Result<Vec<i32>, String>,
    ) -> Result<ExpandedPrompt, String> {
        self.expand_media(media, tokens, encode)
    }
    /// The underlying driver when this backend supports continuous batching.
    fn batch_driver_mut(&mut self) -> Option<BatchDriver<'_>> {
        None
    }
    /// Clears any accumulated backend profile counters (between chat turns).
    fn reset_profile(&self) {}
}

impl Backend for Runner {
    fn context_limit(&self) -> usize {
        self.instance().max_context
    }

    fn media_instance(&self) -> Option<&Instance> {
        Some(self.instance())
    }

    fn expand_media_syntax(
        &self,
        media: &MediaInput,
        prompt: &str,
        tokens: &[i32],
        syntax: &MiniCpmoSyntax,
        encode: &mut dyn FnMut(&str) -> Result<Vec<i32>, String>,
    ) -> Result<ExpandedPrompt, String> {
        if self.instance().config.arch == "minicpmo" {
            expand_minicpmo_prompt(self.instance(), media, prompt, syntax, encode)
                .map_err(|err| err.to_string())
        } else {
            self.expand_media(media, tokens, encode)
        }
    }

    fn batch_driver_mut(&mut self) -> Option<BatchDriver<'_>> {
        self.dense_mut().map(BatchDriver::Cpu)
    }
}

impl Backend for DSparkModel {
    fn context_limit(&self) -> usize {
        self.target().max_context()
    }

    fn media_instance(&self) -> Option<&Instance> {
        Some(self.target().instance())
    }
}

impl Backend for InklingMtpModel {
    fn context_limit(&self) -> usize {
        self.instance().max_context
    }

    fn media_instance(&self) -> Option<&Instance> {
        Some(self.instance())
    }
}

impl Backend for NextnMtpModel {
    fn context_limit(&self) -> usize {
        self.instance().max_context
    }

    fn media_instance(&self) -> Option<&Instance> {
        Some(self.instance())
    }
}

#[cfg(feature = "cuda")]
impl Backend for mantle_cuda::DeviceModel {
    fn context_limit(&self) -> usize {
        mantle_cuda::DeviceModel::max_context(self)
    }

    fn expand_media(
        &self,
        media: &MediaInput,
        tokens: &[i32],
        encode: &mut dyn FnMut(&str) -> Result<Vec<i32>, String>,
    ) -> Result<ExpandedPrompt, String> {
        self.expand_media_prompt(media, tokens, encode)
    }

    fn batch_driver_mut(&mut self) -> Option<BatchDriver<'_>> {
        Some(BatchDriver::Cuda(self))
    }

    fn reset_profile(&self) {
        if let Some(handle) = self.profile_handle() {
            handle.reset();
        }
    }
}

#[cfg(feature = "vulkan")]
impl Backend for mantle_vulkan::VulkanModel {
    fn context_limit(&self) -> usize {
        mantle_vulkan::VulkanModel::max_context(self)
    }

    fn expand_media(
        &self,
        media: &MediaInput,
        tokens: &[i32],
        encode: &mut dyn FnMut(&str) -> Result<Vec<i32>, String>,
    ) -> Result<ExpandedPrompt, String> {
        mantle_vulkan::VulkanModel::expand_media_prompt(self, media, tokens, encode)
    }

    fn reset_profile(&self) {
        if let Some(handle) = self.profiler_handle()
            && let Ok(mut guard) = handle.lock()
        {
            guard.clear();
        }
    }
}

/// Resolves one MiniCPM-o placeholder token name to its single token id.
fn minicpmo_token_id(tokenizer: &Tokenizer, name: &str) -> Result<i32, String> {
    let ids = tokenizer.encode_raw(name).map_err(|err| err.to_string())?;
    let [id] = ids.as_slice() else {
        return Err(format!(
            "MiniCPM-o token {name:?} encoded to {} ids, want exactly one",
            ids.len()
        ));
    };
    i32::try_from(*id).map_err(|_| format!("MiniCPM-o token {name:?} id {id} is out of range"))
}

/// Builds the MiniCPM-o placeholder syntax from tokenizer names and the vision
/// tower's image options.
fn minicpmo_syntax(tokenizer: &Tokenizer, instance: &Instance) -> Result<MiniCpmoSyntax, String> {
    let names = minicpmo_token_names();
    let (use_image_id, slice_mode) = instance
        .vision
        .as_ref()
        .map(|tower| {
            let config = tower.config();
            (config.use_image_id, config.slice_mode)
        })
        .unwrap_or((true, true));
    Ok(MiniCpmoSyntax {
        image: minicpmo_token_id(tokenizer, names.image)?,
        image_end: minicpmo_token_id(tokenizer, names.image_end)?,
        slice: minicpmo_token_id(tokenizer, names.slice)?,
        slice_end: minicpmo_token_id(tokenizer, names.slice_end)?,
        image_id_start: minicpmo_token_id(tokenizer, names.image_id_start)?,
        image_id_end: minicpmo_token_id(tokenizer, names.image_id_end)?,
        audio_start: minicpmo_token_id(tokenizer, names.audio_start)?,
        audio_end: minicpmo_token_id(tokenizer, names.audio_end)?,
        unk: minicpmo_token_id(tokenizer, names.unk)?,
        listen: minicpmo_token_id(tokenizer, names.listen).ok(),
        newline: minicpmo_token_id(tokenizer, "\n").ok(),
        use_image_id,
        slice_mode,
    })
}

/// Why a reply ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Stop {
    /// The model emitted a stop token.
    Eos,
    /// `--steps` ran out.
    Length,
    /// The context limit was reached.
    Context,
    /// Ctrl-C.
    Cancelled,
    /// `--max-agent-secs` ran out.
    TimeBudget,
}

impl Stop {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Stop::Eos => "eos",
            Stop::Length => "length",
            Stop::Context => "context",
            Stop::Cancelled => "cancelled",
            Stop::TimeBudget => "time_budget",
        }
    }

    pub(crate) fn of(stats: &Stats, steps: i64, capped: bool) -> Self {
        let used_all = steps >= 0 && stats.tokens_generated as i64 >= steps;
        match () {
            _ if stats.cancelled => Stop::Cancelled,
            _ if used_all && capped => Stop::Context,
            _ if used_all => Stop::Length,
            _ => Stop::Eos,
        }
    }
}

/// The steps that fit after a prompt of `prompt_len` tokens, and whether the
/// context limit, not `--steps`, set them.
pub(crate) fn cap_steps(
    steps: i64,
    prompt_len: usize,
    limit: usize,
) -> Result<(i64, bool), String> {
    if limit == 0 {
        return Ok((steps, false));
    }
    if prompt_len >= limit {
        return Err(format!(
            "context full: the conversation is {prompt_len} tokens and the limit is {limit}"
        ));
    }
    let room = (limit - prompt_len) as i64;
    match steps {
        s if s < 0 || s > room => Ok((room, true)),
        s => Ok((s, false)),
    }
}

/// A turn: what was generated, the steps it was allowed and whether the
/// context limit set them.
pub(crate) struct Ran {
    pub result: TurnResult,
    pub prompt_len: usize,
    pub steps: i64,
    pub capped: bool,
}

/// The backend-independent surface of a loaded session.
pub(crate) trait Turns {
    fn turn(
        &mut self,
        prompt: &str,
        media: &MediaInput,
        steps: i64,
        cancel: &AtomicBool,
        stream: &mut dyn FnMut(&str),
    ) -> Result<Ran, String>;
    fn turn_with_input(
        &mut self,
        prompt: &str,
        media: &MediaInput,
        steps: i64,
        cancel: &AtomicBool,
        input: &mut dyn FnMut(&[i32]),
        stream: &mut dyn FnMut(&str),
    ) -> Result<Ran, String> {
        let ran = self.turn(prompt, media, steps, cancel, stream)?;
        if let Some(ids) = ran.result.tokens.get(..ran.prompt_len) {
            input(ids);
        }
        Ok(ran)
    }
    /// Replaces sampling parameters without clearing the KV cache.
    fn set_sampler(&mut self, sampler: Sampler);
    /// Prefills `tokens` (reusing any matching KV prefix) and returns the final
    /// position's raw logits plus the count of newly prefilled tokens.
    fn prefill_logits(&mut self, tokens: &[i32]) -> Result<(Vec<f32>, usize), String>;
    fn advance(&mut self, _token: i32) -> Result<Vec<f32>, String> {
        Err("session does not support externally sampled tokens".into())
    }
    /// Advance by `token` and sample the next token using `sampler`, allowing
    /// device-side greedy or screened top-k candidate paths when eligible.
    fn advance_sampled(
        &mut self,
        token: i32,
        sampler: &mut Sampler,
        recent: &[i32],
        exclude_penalty: &[i32],
    ) -> Result<i32, String> {
        let mut logits = self.advance(token)?;
        Ok(sampler.sample(&mut logits, recent, exclude_penalty) as i32)
    }
    /// Try one prompt-lookup draft-and-verify step starting from `anchor`.
    /// Returns `Ok(None)` when lookup is disabled, has no draft, or the driver
    /// declines `forward_block`.
    fn advance_lookup(
        &mut self,
        _anchor: i32,
        _max_draft: usize,
        _sampler: &mut Sampler,
    ) -> Result<Option<mantle_engine::generate::LookupAdvance>, String> {
        Ok(None)
    }
    fn set_lookup_index(&mut self, _index: Option<Arc<mantle_engine::lookup::LookupIndex>>) {}
    #[cfg(test)]
    fn cascade_stats(&self) -> mantle_engine::generate::CascadeStats {
        mantle_engine::generate::CascadeStats::default()
    }
    /// Drops the KV cache, after an error or when the conversation changes.
    fn reset(&mut self);
    fn context_limit(&self) -> usize;
    /// Current token sequence cached in the session, for span-aware compaction.
    fn context_tokens(&self) -> &[i32] {
        &[]
    }
    /// Replaces the tracked context tokens after restoring driver state directly
    /// into the live session.
    #[cfg(feature = "cuda")]
    fn set_context_tokens(&mut self, _tokens: Vec<i32>) {}
    /// Encodes `prompt` with the session's tokenizer without mutating KV state.
    fn encode_prompt(&self, _prompt: &str) -> Result<Vec<i32>, String> {
        Err("session does not expose prompt encoding".into())
    }
    /// Excises `[cut_start, cut_end)` from both the cached token context and KV
    /// cache via RoPE-shifted splicing without re-prefilling the surviving tail.
    /// Returns `false` (leaving state untouched) when unsupported or invalid.
    fn excise_range(&mut self, _cut_start: usize, _cut_end: usize) -> bool {
        false
    }
    /// Runs a stateless single-pass decision forward (`d1_attention`) returning
    /// code-slot logits and post-norm hidden states for pointer extraction.
    fn forward_slots(
        &mut self,
        _ids: &[i32],
        _mask: &mantle_engine::d1::DecisionMask<'_>,
        _code_slots: &[usize],
        _pointer_slots: &[usize],
        _state_width: usize,
    ) -> Result<mantle_engine::d1::SlotReadout, String> {
        Err("session does not support decision slot forward".into())
    }
    fn prefill_fallback(&self) -> Option<String>;
    /// True when the driver emits reasoning tokens in delayed synchronous
    /// batches (block diffusion) so the thinking timer anchors to turn start
    /// instead of the first streamed token callback.
    fn batches_reasoning_output(&self) -> bool {
        false
    }
    fn batch_driver_mut(&mut self) -> Option<BatchDriver<'_>> {
        None
    }
    /// Clears any accumulated backend profile counters (between chat turns).
    fn reset_profile(&mut self) {}
    /// Controls whether `prefill_prefix` splits prompts to save a rewind
    /// checkpoint before the tail margin.
    fn set_checkpoint_prefix(&mut self, _enabled: bool) {}
}

type Codec = TokenizerDecoder<Arc<Tokenizer>>;

/// A session plus the tokenizer, which the media path needs to encode the
/// whole prompt.
pub(crate) struct Live<M> {
    session: Session<M, Codec>,
    tokenizer: Arc<Tokenizer>,
}

impl<M: Backend> Live<M> {
    #[cfg(test)]
    pub(crate) fn new_for_test(
        model: M,
        sampler: Sampler,
        codec: Codec,
        stop_tokens: Vec<i32>,
        tokenizer: Arc<Tokenizer>,
    ) -> Self {
        Self {
            session: Session::new(model, sampler, codec, stop_tokens),
            tokenizer,
        }
    }
    #[cfg(test)]
    pub(crate) fn set_lookup(&mut self, lookup: Option<PromptLookup>) {
        self.session.set_lookup(lookup);
    }
}

/// Longest common prefix length between `cached` and `prompt`, capped at
/// `prompt.len() - 1` because the final prompt token is always evaluated.
fn prefill_cached_prefix(cached: &[i32], prompt: &[i32]) -> usize {
    let max_reuse = prompt.len().saturating_sub(1);
    cached
        .iter()
        .zip(prompt.iter().take(max_reuse))
        .take_while(|(a, b)| a == b)
        .count()
}

/// Shows an erasable live prefill indicator on interactive stderr after a short
/// grace delay so fast prefills never flicker, and clears it immediately when
/// the first generated token arrives or when the turn exits.
struct PrefillTicker {
    state: Arc<(Mutex<bool>, Condvar)>,
    shown: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl PrefillTicker {
    fn start(to_prefill: usize, cached: usize) -> Option<Self> {
        if !style::is_interactive() || to_prefill <= 1 {
            return None;
        }
        let state = Arc::new((Mutex::new(false), Condvar::new()));
        let shown = Arc::new(AtomicBool::new(false));
        let thread_state = Arc::clone(&state);
        let thread_shown = Arc::clone(&shown);
        let started = Instant::now();
        let label = if cached > 0 {
            format!(
                "  prefilling {} tok ({} cached)…",
                crate::human::count(to_prefill),
                crate::human::count(cached)
            )
        } else {
            format!("  prefilling {} tok…", crate::human::count(to_prefill))
        };
        let handle = std::thread::Builder::new()
            .name("prefill-ticker".into())
            .spawn(move || {
                let (lock, cvar) = &*thread_state;
                let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                let tick = Duration::from_millis(250);
                while !*guard {
                    let (g, _) = cvar
                        .wait_timeout(guard, tick)
                        .unwrap_or_else(|e| e.into_inner());
                    guard = g;
                    if *guard {
                        break;
                    }
                    let secs = started.elapsed().as_secs_f64();
                    style::progress_line(&format!("{label} {}", crate::human::duration(secs)));
                    thread_shown.store(true, Ordering::Relaxed);
                }
            })
            .ok()?;
        Some(Self {
            state,
            shown,
            handle: Some(handle),
        })
    }

    fn stop(&mut self) {
        let Some(handle) = self.handle.take() else {
            return;
        };
        let (lock, cvar) = &*self.state;
        if let Ok(mut done) = lock.lock() {
            *done = true;
            cvar.notify_one();
        }
        let _ = handle.join();
        if self.shown.load(Ordering::Relaxed) {
            style::clear_progress_line();
        }
    }
}

impl Drop for PrefillTicker {
    fn drop(&mut self) {
        self.stop();
    }
}

impl<M: Backend> Turns for Live<M> {
    fn turn(
        &mut self,
        prompt: &str,
        media: &MediaInput,
        steps: i64,
        cancel: &AtomicBool,
        stream: &mut dyn FnMut(&str),
    ) -> Result<Ran, String> {
        self.turn_with_input(prompt, media, steps, cancel, &mut |_| {}, stream)
    }

    fn turn_with_input(
        &mut self,
        prompt: &str,
        media: &MediaInput,
        steps: i64,
        cancel: &AtomicBool,
        input: &mut dyn FnMut(&[i32]),
        stream: &mut dyn FnMut(&str),
    ) -> Result<Ran, String> {
        let limit = self.session.model().context_limit();
        if media.is_empty() {
            let ids = self.session.encode_prompt(prompt)?;
            input(&ids);
            let prompt_len = ids.len();
            let (steps, capped) = cap_steps(steps, prompt_len, limit)?;
            let cached = prefill_cached_prefix(self.session.context(), &ids);
            let to_prefill = prompt_len.saturating_sub(cached).max(1);
            let mut ticker = PrefillTicker::start(to_prefill, cached);
            let mut on_token = |text: &str| {
                if let Some(t) = ticker.as_mut() {
                    t.stop();
                }
                stream(text);
            };
            let result = self.session.generate_tokens(
                prompt,
                &ids,
                steps,
                Some(cancel),
                Some(&mut on_token),
            )?;
            drop(ticker);
            return Ok(Ran {
                result,
                prompt_len,
                steps,
                capped,
            });
        }
        // Media rows replace placeholder tokens, so the whole prompt is
        // expanded and prefilled again each turn.
        let encode = |text: &str| {
            self.tokenizer
                .encode(text)
                .map(|ids| ids.into_iter().map(|id| id as i32).collect::<Vec<i32>>())
                .map_err(|err| err.to_string())
        };
        let ids = encode(prompt)?;
        let mut encode_text = encode;
        let model = self.session.model();
        let syntax = model
            .media_instance()
            .filter(|instance| instance.config.arch == "minicpmo")
            .map(|instance| minicpmo_syntax(&self.tokenizer, instance))
            .transpose()?;
        let expanded = match syntax {
            Some(syntax) => {
                model.expand_media_syntax(media, prompt, &ids, &syntax, &mut encode_text)?
            }
            None => model.expand_media(media, &ids, &mut encode_text)?,
        };
        input(&expanded.tokens);
        let prompt_len = expanded.tokens.len();
        let (steps, capped) = cap_steps(steps, prompt_len, limit)?;
        self.session.reset();
        let mut ticker = PrefillTicker::start(prompt_len, 0);
        let mut on_token = |text: &str| {
            if let Some(t) = ticker.as_mut() {
                t.stop();
            }
            stream(text);
        };
        let result = self.session.generate_with_expanded(
            prompt,
            &expanded,
            steps,
            Some(cancel),
            Some(&mut on_token),
        )?;
        drop(ticker);
        Ok(Ran {
            result,
            prompt_len,
            steps,
            capped,
        })
    }

    fn set_sampler(&mut self, sampler: Sampler) {
        self.session.set_sampler(sampler);
    }

    fn prefill_logits(&mut self, tokens: &[i32]) -> Result<(Vec<f32>, usize), String> {
        let limit = self.session.model().context_limit();
        if limit > 0 && tokens.len() > limit {
            return Err(format!(
                "context length exceeded: prompt is {} tokens, limit is {limit}",
                tokens.len()
            ));
        }
        self.session.prefill_logits(tokens)
    }

    fn advance(&mut self, token: i32) -> Result<Vec<f32>, String> {
        self.session.advance(token)
    }

    fn advance_sampled(
        &mut self,
        token: i32,
        sampler: &mut Sampler,
        recent: &[i32],
        exclude_penalty: &[i32],
    ) -> Result<i32, String> {
        self.session
            .advance_sampled(token, sampler, recent, exclude_penalty)
    }

    fn advance_lookup(
        &mut self,
        anchor: i32,
        max_draft: usize,
        sampler: &mut Sampler,
    ) -> Result<Option<mantle_engine::generate::LookupAdvance>, String> {
        self.session.advance_lookup(anchor, max_draft, sampler)
    }

    fn set_lookup_index(&mut self, index: Option<Arc<mantle_engine::lookup::LookupIndex>>) {
        self.session.set_lookup_index(index);
    }
    #[cfg(test)]
    fn cascade_stats(&self) -> mantle_engine::generate::CascadeStats {
        self.session.cascade_stats()
    }

    fn reset(&mut self) {
        self.session.reset();
    }

    fn context_limit(&self) -> usize {
        self.session.model().context_limit()
    }

    fn context_tokens(&self) -> &[i32] {
        self.session.context()
    }

    #[cfg(feature = "cuda")]
    fn set_context_tokens(&mut self, tokens: Vec<i32>) {
        self.session.set_context(tokens);
    }

    fn encode_prompt(&self, prompt: &str) -> Result<Vec<i32>, String> {
        self.session.encode_prompt(prompt)
    }

    fn excise_range(&mut self, cut_start: usize, cut_end: usize) -> bool {
        self.session.excise_range(cut_start, cut_end)
    }

    fn forward_slots(
        &mut self,
        ids: &[i32],
        mask: &mantle_engine::d1::DecisionMask<'_>,
        code_slots: &[usize],
        pointer_slots: &[usize],
        state_width: usize,
    ) -> Result<mantle_engine::d1::SlotReadout, String> {
        self.session
            .forward_slots(ids, mask, code_slots, pointer_slots, state_width)
    }

    fn prefill_fallback(&self) -> Option<String> {
        self.session
            .model()
            .prefill_fallback()
            .map(|reason| reason.trim().to_string())
            .filter(|reason| !reason.is_empty())
    }

    fn batch_driver_mut(&mut self) -> Option<BatchDriver<'_>> {
        self.session.model_mut().batch_driver_mut()
    }

    fn reset_profile(&mut self) {
        self.session.model().reset_profile();
    }

    fn set_checkpoint_prefix(&mut self, enabled: bool) {
        self.session.set_checkpoint_prefix(enabled);
    }
}

impl Loaded {
    /// Clears both backend GPU profile counters and CPU/host-MoE profile
    /// counters in one place so every turn starts clean.
    pub(crate) fn reset_profile(&mut self) {
        self.turns.reset_profile();
        mantle_engine::profile::reset();
    }
}

/// Configures process-wide CPU / host-MoE profiling in one place when
/// `--profile` is active: CPU runs enable full phase timers, while GPU runs
/// enable only `host_moe` counters so `PhaseScope` does not inject synchronous
/// GPU stalls per op.
fn configure_engine_profile(enabled: bool, is_cpu: bool) {
    if !enabled {
        return;
    }
    mantle_engine::profile::set_enabled(is_cpu);
    mantle_engine::profile::host_moe::enable();
    mantle_engine::profile::reset();
}

/// Minimum newly prefilled prefix tokens before `CHECKPOINT_TAIL_MARGIN` in
/// interactive sessions: avoids paying two full prefill passes on short
/// prompts (e.g. 38-token turns) where re-prefilling on rewind is cheaper than
/// an extra full MoE sweep.
const INTERACTIVE_MIN_CHECKPOINT_PREFIX: usize = 64;

fn configure_session_checkpoint<M: Backend>(session: &mut Session<M, Codec>) {
    session.set_min_checkpoint_prefix(INTERACTIVE_MIN_CHECKPOINT_PREFIX);
}

/// Renders the per-operation GPU table recorded so far.
pub(crate) type ProfileReport = Box<dyn Fn() -> String>;

/// A model ready to take turns, with what rendering a prompt needs.
pub(crate) struct Loaded {
    pub turns: Box<dyn Turns>,
    /// Present on GPU backends when `--profile` was given.
    pub profile: Option<ProfileReport>,
    pub tokenizer: Arc<Tokenizer>,
    pub gen_defaults: GenDefaults,
    pub tok_cfg: Vec<u8>,
    pub hf_cfg: Vec<u8>,
    pub arch: String,
    pub path: PathBuf,
    pub name: String,
    pub backend: &'static str,
    pub stop_tokens: Vec<i32>,
    /// Active external or sidecar speculative drafter container, if attached.
    pub draft_model: Option<PathBuf>,
    /// Active SpeCache configuration, if enabled for this loaded model.
    pub specache: Option<crate::SpecacheCliOpts>,
    /// Compact GPU/CPU residency line displayed in the interactive chat banner.
    pub residency: Option<String>,
    /// Present when the loaded container declares a D1 System One decision model.
    pub d1: Option<mantle_engine::d1::prompt::D1Config>,
}

impl Loaded {
    /// Skips host-pinned CUDA buffer teardown on final process exit when the
    /// OS is about to reclaim the process address space immediately. Never call
    /// on `/model` switches, multi-model loops, `serve`, or tests.
    #[cfg(not(test))]
    pub fn leak_for_process_exit(self) {
        if self.backend == "cuda" {
            std::mem::forget(self.turns);
        }
    }
}

/// Adapts [`Tokenizer`] to [`mantle_engine::d1::prompt::DecisionTokenizer`].
pub(crate) struct AppDecisionTokenizer<'a> {
    tok: &'a Tokenizer,
    specials: Vec<String>,
    bos: Option<String>,
}

impl<'a> AppDecisionTokenizer<'a> {
    pub(crate) fn new(tok: &'a Tokenizer) -> Self {
        let specials = tok.special_tokens();
        let bos = tok.bos_id().map(|id| tok.token_string(id).to_string());
        Self { tok, specials, bos }
    }
}

impl mantle_engine::d1::prompt::DecisionTokenizer for AppDecisionTokenizer<'_> {
    fn encode_raw(&self, text: &str) -> Result<Vec<i32>, String> {
        self.tok
            .encode_raw(text)
            .map(|ids| ids.into_iter().map(|id| id as i32).collect())
            .map_err(|e| e.to_string())
    }

    fn decode_bytes(&self, ids: &[i32]) -> Result<Vec<u8>, String> {
        let u32s: Vec<u32> = ids.iter().map(|&id| id as u32).collect();
        self.tok.decode_bytes(&u32s).map_err(|e| e.to_string())
    }

    fn special_tokens(&self) -> Vec<String> {
        self.specials.clone()
    }

    fn bos_token(&self) -> Option<String> {
        self.bos.clone()
    }
}

/// Builds the byte-level [`VocabTable`] once for a loaded tokenizer and stop
/// token list so constrained decoding requests can share it.
pub(crate) fn build_vocab_table(
    tokenizer: &Tokenizer,
    stop_tokens: &[i32],
) -> Arc<mantle_decoding::constraint::VocabTable> {
    let n = tokenizer.decoder_len();
    let mut pieces = Vec::with_capacity(n);
    for id in 0..n {
        let bytes = u32::try_from(id)
            .ok()
            .and_then(|uid| tokenizer.decode_bytes(&[uid]).ok())
            .unwrap_or_default();
        pieces.push(bytes);
    }
    let eos_ids: Vec<usize> = stop_tokens
        .iter()
        .filter_map(|&id| usize::try_from(id).ok())
        .collect();
    Arc::new(mantle_decoding::constraint::VocabTable::new(
        pieces, eos_ids,
    ))
}

/// Model-loading options for `mantle serve` slots.
#[derive(Clone, Debug)]
pub(crate) struct ServeLoadOpts {
    pub backend: String,
    pub cache_type: String,
    pub max_context: Option<usize>,
    pub loops: Option<usize>,
    pub verify: String,
    pub verify_key: Option<String>,
    pub mtp: bool,
    pub mtp_steps: Option<usize>,
    pub draft_verify_rollback: crate::DraftVerifyRollbackArg,
    pub draft_model: Option<PathBuf>,
    pub draft_tokens: usize,
    pub draft_confidence: f64,
    pub draft_codebook_placement: crate::DraftCodebookPlacementArg,
    pub lookup: usize,
    pub lookup_index: Option<PathBuf>,
    pub prefix_cache_tokens: usize,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub max_parked_sequences: usize,
    pub specache: Option<crate::SpecacheCliOpts>,
    pub sigma: crate::sigma::Request,
}

/// Shared model-loading parameters used by both `run` and `serve`.
struct ModelLoadOpts {
    backend: String,
    cache_type: String,
    max_context: Option<usize>,
    loops: Option<usize>,
    loops_optional: bool,
    loop_exit: Option<(
        mantle_engine::inkling::AdaptiveExitRule,
        mantle_engine::inkling::KvSkipPolicy,
    )>,
    no_swa: bool,
    profile: bool,
    show_plan: bool,
    cpu_only: Option<&'static str>,
    mtp: bool,
    mtp_steps: Option<usize>,
    draft_verify_rollback: crate::DraftVerifyRollbackArg,
    specache: Option<crate::SpecacheCliOpts>,
    draft_model: Option<PathBuf>,
    draft_tokens: usize,
    draft_confidence: f64,
    draft_codebook_placement: crate::DraftCodebookPlacementArg,
    lookup: usize,
    lookup_index: Option<PathBuf>,
    tokenizer_paths: TokenizerPaths,
    chat_template: Option<String>,
    verify: String,
    verify_key: Option<String>,
    sampling: SamplerOverrides,
    seed: i64,
    sigma: crate::sigma::Request,
}

/// Validates mutually exclusive and dependent speculative decoding CLI flags.
pub(crate) fn validate_speculative_flags(
    mtp: bool,
    mtp_steps: Option<usize>,
    draft_model: Option<&Path>,
    lookup: usize,
    lookup_index: Option<&Path>,
) -> Result<(), crate::paths::Usage> {
    use crate::paths::Usage;
    if mtp && draft_model.is_some() {
        return Err(Usage("--mtp and --draft-model cannot be combined".into()));
    }
    if mtp_steps.is_some() && !mtp {
        return Err(Usage("--mtp-steps requires --mtp".into()));
    }
    if mtp_steps == Some(0) {
        return Err(Usage("--mtp-steps must be at least 1".into()));
    }
    if lookup > 0 && (mtp || draft_model.is_some()) {
        return Err(Usage(
            "--lookup cannot be combined with --mtp or --draft-model".into(),
        ));
    }
    if lookup == 0 && lookup_index.is_some() {
        return Err(Usage("--lookup-index requires --lookup".into()));
    }
    Ok(())
}

/// Resolves effective MTP draft steps, aliasing `--draft-tokens` when `--mtp`
/// is enabled and `--mtp-steps` is unset.
pub(crate) fn resolve_mtp_steps(
    mtp: bool,
    mtp_steps: Option<usize>,
    draft_tokens: usize,
) -> Option<usize> {
    if !mtp {
        return None;
    }
    mtp_steps.or((draft_tokens > 0).then_some(draft_tokens))
}

/// Loads `path` with the run flags, ready to take turns.
pub(crate) fn load(
    path: &Path,
    cli: &RunArgs,
    cfg: &config::Config,
    seed: i64,
) -> Result<Loaded, Box<dyn std::error::Error>> {
    validate_speculative_flags(
        cli.mtp,
        cli.mtp_steps,
        cli.draft_model.as_deref(),
        cli.lookup,
        cli.lookup_index.as_deref(),
    )?;
    let mtp_steps = resolve_mtp_steps(cli.mtp, cli.mtp_steps, cli.draft_tokens);
    let cpu_only = cpu_only(cli.draft_model.as_deref())?;
    let opts = ModelLoadOpts {
        backend: cli.backend.clone(),
        cache_type: cli.cache_type.clone(),
        max_context: cli.max_context,
        loops: cli.loops,
        loops_optional: false,
        loop_exit: crate::parse_loop_exit_args(cli.loop_exit.as_deref(), &cli.loop_kv_policy)?,
        no_swa: cli.no_swa,
        profile: cli.profile,
        show_plan: cli.show_plan,
        cpu_only,
        mtp: cli.mtp,
        mtp_steps,
        draft_verify_rollback: cli.draft_verify_rollback,
        specache: cli.specache.options(),
        draft_model: cli.draft_model.clone(),
        draft_tokens: cli.draft_tokens,
        draft_confidence: cli.draft_confidence,
        draft_codebook_placement: cli.draft_codebook_placement,
        lookup: cli.lookup,
        lookup_index: cli.lookup_index.clone(),
        tokenizer_paths: TokenizerPaths {
            tokenizer_json: cli.tokenizer_json.clone(),
            tokenizer_config: cli.tokenizer_config.clone(),
            tiktoken_model: cli.tiktoken_model.clone(),
            tekken_json: cli.tekken_json.clone(),
        },
        chat_template: cli.chat_template.clone(),
        verify: cli.verify.clone(),
        verify_key: cli.verify_key.clone(),
        sampling: SamplerOverrides {
            temperature: cli.temperature,
            top_k: cli.top_k,
            top_p: cli.top_p,
            min_p: cfg.min_p.map(|v| v as f32),
            repeat_penalty: cli.repeat_penalty,
            seed: Some(seed),
        },
        seed,
        sigma: crate::sigma::Request::from_args(cli)?,
    };
    load_model(path, &opts)
}

/// Loads `path` for a `mantle serve` worker slot through the shared loader.
pub(crate) fn load_for_serve(
    path: &Path,
    serve: &ServeLoadOpts,
) -> Result<Loaded, Box<dyn std::error::Error>> {
    validate_speculative_flags(
        serve.mtp,
        serve.mtp_steps,
        serve.draft_model.as_deref(),
        serve.lookup,
        serve.lookup_index.as_deref(),
    )?;
    let mtp_steps = resolve_mtp_steps(serve.mtp, serve.mtp_steps, serve.draft_tokens);
    let cpu_only = cpu_only(serve.draft_model.as_deref())?;
    let opts = ModelLoadOpts {
        backend: serve.backend.clone(),
        cache_type: serve.cache_type.clone(),
        max_context: serve.max_context,
        loops: serve.loops,
        loops_optional: true,
        loop_exit: None,
        no_swa: false,
        profile: false,
        show_plan: false,
        cpu_only,
        mtp: serve.mtp,
        mtp_steps,
        draft_verify_rollback: serve.draft_verify_rollback,
        specache: serve.specache,
        draft_model: serve.draft_model.clone(),
        draft_tokens: serve.draft_tokens,
        draft_confidence: serve.draft_confidence,
        draft_codebook_placement: serve.draft_codebook_placement,
        lookup: serve.lookup,
        lookup_index: serve.lookup_index.clone(),
        tokenizer_paths: TokenizerPaths::default(),
        chat_template: None,
        verify: serve.verify.clone(),
        verify_key: serve.verify_key.clone(),
        sampling: SamplerOverrides::default(),
        seed: 0,
        sigma: serve.sigma.clone(),
    };
    load_model(path, &opts)
}

fn load_model(path: &Path, opts: &ModelLoadOpts) -> Result<Loaded, Box<dyn std::error::Error>> {
    let load_opts = LoadOptions {
        build_quant_cache: true,
        cache_q8: false,
        cache_type: kv_dtype(&opts.cache_type),
        disable_swa: opts.no_swa,
        load_mtp: opts.mtp,
    };
    let verify_policy = verify::VerifyPolicy::parse(&opts.verify)?;
    if let Some(loaded) = crate::sigma::try_load(
        path,
        &opts.sigma,
        &opts.backend,
        &opts.cache_type,
        opts.max_context,
        opts.no_swa,
        opts.profile,
        opts.show_plan,
        verify_policy,
        opts.verify_key.as_deref(),
        &opts.tokenizer_paths,
        opts.chat_template.as_deref(),
        opts.seed,
    )? {
        return Ok(loaded);
    }
    let Prepared {
        engine,
        tokenizer,
        gen_defaults,
        tok_cfg,
        hf_cfg,
        arch,
    } = prepare_model_verified(
        BackendRequest {
            model: path,
            tokenizer_paths: &opts.tokenizer_paths,
            backend: &opts.backend,
            max_context: opts.max_context,
            loops: opts.loops,
            loops_optional: opts.loops_optional,
            loop_exit: opts.loop_exit,
            cpu_only: opts.cpu_only,
            profile: opts.profile,
            mtp: opts.mtp,
            mtp_steps: opts.mtp_steps,
            draft_verify_rollback: opts.draft_verify_rollback,
            draft_model: opts.draft_model.as_deref(),
            draft_tokens: opts.draft_tokens,
            draft_confidence: opts.draft_confidence,
            draft_codebook_placement: opts.draft_codebook_placement,
            specache: opts.specache,
            fp4_kv: opts.cache_type == "fp4",
        },
        &load_opts,
        verify_policy,
        opts.verify_key.as_deref(),
    )?;
    let tokenizer = Arc::new(tokenizer);
    let lookup_index = match (opts.lookup_index.as_deref(), opts.lookup) {
        (Some(dir), n) if n > 0 => Some(Arc::new(crate::lookup_index::build(dir, &tokenizer)?)),
        _ => None,
    };
    let sampler = Sampler::new(build_sampler_config(
        opts.sampling,
        &gen_defaults,
        opts.seed,
    ));
    let stop = stop_tokens_for_resolved(
        &tokenizer,
        &gen_defaults,
        &tok_cfg,
        &hf_cfg,
        &arch,
        opts.chat_template.as_deref(),
    );
    let codec = TokenizerDecoder(Arc::clone(&tokenizer));
    let stop_tokens = stop.clone();
    let d1 = load_d1_config(path, &hf_cfg)?;
    let live = |turns: Box<dyn Turns>,
                profile: Option<ProfileReport>,
                backend,
                specache: Option<crate::SpecacheCliOpts>,
                residency: Option<String>| Loaded {
        turns,
        profile,
        tokenizer: Arc::clone(&tokenizer),
        gen_defaults: gen_defaults.clone(),
        tok_cfg,
        hf_cfg,
        arch,
        path: path.to_path_buf(),
        name: crate::catalog::model_name(path),
        backend,
        stop_tokens: stop_tokens.clone(),
        draft_model: opts.draft_model.clone(),
        specache,
        residency,
        d1: d1.clone(),
    };
    let (turns, active_specache, residency): (
        Box<dyn Turns>,
        Option<crate::SpecacheCliOpts>,
        Option<String>,
    ) = match engine {
        #[cfg(feature = "cuda")]
        Engine::Cuda(device) => {
            let report = device.residency();
            let active_specache = device
                .specache_stats()
                .is_some()
                .then_some(opts.specache)
                .flatten();
            if let Some(requested) = report.requested_context {
                style::notice(&fit::lowered_notice(report.context, requested));
            }
            if let Some(notice) = fit::clamped_notice(opts.max_context, report.context) {
                style::notice(&notice);
            }
            if opts.show_plan {
                style::notice(&fit::cuda_plan(report, active_specache));
            } else if let Some(sc) = active_specache {
                style::notice(&sc.banner_label());
            }
            configure_engine_profile(opts.profile, false);
            let sidecar_bytes = device.sidecar_residency_bytes();
            let residency = Some(fit::cuda_banner_residency(report, sidecar_bytes));
            let profile = device.profile_handle().map(|handle| {
                let residency_header = format_residency_header(&report.summary(), sidecar_bytes);
                Box::new(move || format!("{residency_header}\n{}", handle.report()))
                    as ProfileReport
            });
            let mut session = Session::new(*device, sampler, codec, stop);
            session.set_lookup((opts.lookup > 0).then(|| PromptLookup::new(opts.lookup)));
            session.set_lookup_index(lookup_index);
            return Ok(live(
                boxed(session, &tokenizer),
                profile,
                "cuda",
                active_specache,
                residency,
            ));
        }
        #[cfg(feature = "vulkan")]
        Engine::Vulkan(device) => {
            let report = device.residency();
            if let Some(requested) = report.requested_context {
                style::notice(&fit::lowered_notice(report.context, requested));
            }
            if let Some(notice) = fit::clamped_notice(opts.max_context, report.context) {
                style::notice(&notice);
            }
            if opts.show_plan {
                style::notice(&fit::vulkan_plan(report));
            }
            let residency = Some(fit::vulkan_banner_residency(report));
            let profile = device.profiler_handle().map(|handle| {
                Box::new(move || handle.lock().map(|g| g.clone()).unwrap_or_default())
                    as ProfileReport
            });
            let mut session = Session::new(*device, sampler, codec, stop);
            session.set_lookup((opts.lookup > 0).then(|| PromptLookup::new(opts.lookup)));
            session.set_lookup_index(lookup_index);
            return Ok(live(
                boxed(session, &tokenizer),
                profile,
                "vulkan",
                None,
                residency,
            ));
        }
        Engine::Cpu(mut instance) => {
            configure_engine_profile(opts.profile, true);
            let model_bytes = std::fs::metadata(path).map_or(0, |meta| meta.len());
            let available = crate::catalog::available_memory();
            // Unknown memory gives no budget, which keeps the fitting floor.
            let budget = opts
                .max_context
                .is_none()
                .then(|| fit::host_kv_budget(available.unwrap_or(0), model_bytes));
            let cpu_notices =
                |context: usize,
                 lowered: Option<usize>,
                 kv_bytes: usize,
                 active_specache: Option<crate::SpecacheCliOpts>| {
                    if let Some(requested) = lowered {
                        style::notice(&fit::lowered_notice(context, requested));
                    }
                    if let Some(notice) = fit::clamped_notice(opts.max_context, context) {
                        style::notice(&notice);
                    }
                    if opts.show_plan {
                        style::notice(&fit::cpu_plan(
                            model_bytes,
                            kv_bytes,
                            context,
                            available,
                            active_specache,
                        ));
                    } else if let Some(sc) = active_specache {
                        style::notice(&sc.banner_label());
                    }
                };
            let (turns, active_specache) = match &opts.draft_model {
                Some(draft) => {
                    crate::inspect_draft_model_kind(draft)?.check_backend("cpu", "load")?;
                    if opts.specache.is_some() {
                        style::notice(
                            "--specache is not available with --draft-model; decoding without it",
                        );
                    }
                    // shortcut: the draft model's own KV cache is not in the
                    // budget; it is small beside the target's, and counting
                    // it needs the draft loaded first.
                    let lowered = budget.and_then(|b| fit::fit_instance(&mut instance, b));
                    let context = instance.max_context;
                    let kv_bytes = instance.kv_cache_bytes(context).unwrap_or(0);
                    cpu_notices(context, lowered, kv_bytes, None);
                    let model = load_dspark_for_target(
                        *instance,
                        draft,
                        &load_opts,
                        opts.draft_tokens,
                        opts.draft_confidence,
                    )?;
                    (
                        boxed(Session::new(model, sampler, codec, stop), &tokenizer),
                        None,
                    )
                }
                None if opts.mtp => {
                    if opts.specache.is_some() {
                        style::notice(
                            "--specache is not available with --mtp; decoding without it",
                        );
                    }
                    let lowered = budget.and_then(|b| fit::fit_instance(&mut instance, b));
                    if instance.nextn_mtp.is_some() {
                        let model = NextnMtpModel::new(*instance, opts.mtp_steps)?;
                        let context = model.instance().max_context;
                        let kv_bytes = model.kv_cache_bytes(context).unwrap_or(0);
                        cpu_notices(context, lowered, kv_bytes, None);
                        (
                            boxed(Session::new(model, sampler, codec, stop), &tokenizer),
                            None,
                        )
                    } else {
                        let effective_loops = match (opts.loops, opts.loops_optional) {
                            (Some(req), true) => instance.config.resolve_optional_loop_passes(req),
                            (other, _) => other,
                        };
                        let passes = effective_loops
                            .unwrap_or_else(|| instance.config.loop_passes_max.max(1));
                        let model = InklingMtpModel::new(*instance, passes, opts.mtp_steps)?;
                        let context = model.instance().max_context;
                        let kv_bytes = model.kv_cache_bytes(context).unwrap_or(0);
                        cpu_notices(context, lowered, kv_bytes, None);
                        (
                            boxed(Session::new(model, sampler, codec, stop), &tokenizer),
                            None,
                        )
                    }
                }
                None => {
                    let effective_loops = match (opts.loops, opts.loops_optional) {
                        (Some(req), true) => instance.config.resolve_optional_loop_passes(req),
                        (other, _) => other,
                    };
                    let passes =
                        effective_loops.unwrap_or_else(|| instance.config.default_loop_passes());
                    let mut model = Runner::load_with_passes(*instance, passes)?;
                    let arch_name = model.instance().config.arch.clone();
                    let active_specache = match (opts.specache, model.supports_specache()) {
                        (Some(sc), true) => {
                            if let Some(dense) = model.dense_mut() {
                                dense.enable_specache(sc.to_engine_config());
                            }
                            Some(sc)
                        }
                        (Some(_), false) => {
                            style::notice(&format!(
                                "--specache is not available for {arch_name}; decoding without it"
                            ));
                            None
                        }
                        (None, _) => None,
                    };
                    let lookup = match (opts.lookup, model.supports_lookup()) {
                        (0, _) => None,
                        (n, true) => Some(PromptLookup::new(n)),
                        (_, false) => {
                            style::notice(&format!(
                                "--lookup is not available for {arch_name}; decoding without it"
                            ));
                            None
                        }
                    };
                    let lowered = budget.and_then(|b| fit::fit_runner(&mut model, b));
                    let context = model.instance().max_context;
                    let kv_bytes = model.kv_cache_bytes(context).unwrap_or(0);
                    cpu_notices(context, lowered, kv_bytes, active_specache);
                    let mut session = Session::new(model, sampler, codec, stop);
                    session.set_lookup(lookup);
                    session.set_lookup_index(lookup_index);
                    (boxed(session, &tokenizer), active_specache)
                }
            };
            let residency = (model_bytes > 0)
                .then(|| format!("cpu ram · {} mapped", crate::human::bytes(model_bytes)));
            (turns, active_specache, residency)
        }
    };
    Ok(live(turns, None, "cpu", active_specache, residency))
}

/// Appends the attached sidecar drafter's VRAM footprint to a CUDA residency
/// summary line before `, free ...` so `--profile` reports sidecar memory.
#[cfg(any(feature = "cuda", test))]
fn format_residency_header(summary: &str, sidecar_bytes: usize) -> String {
    if sidecar_bytes == 0 {
        return summary.to_string();
    }
    let sidecar = crate::human::bytes(sidecar_bytes as u64);
    match summary.rsplit_once(", free ") {
        Some((head, tail)) => format!("{head}, sidecar {sidecar}, free {tail}"),
        None => format!("{summary}, sidecar {sidecar}"),
    }
}

fn load_d1_config(
    path: &Path,
    hf_cfg_bytes: &[u8],
) -> Result<Option<mantle_engine::d1::prompt::D1Config>, Box<dyn std::error::Error>> {
    if hf_cfg_bytes.is_empty() {
        return Ok(None);
    }
    let cal_bytes = match mcf::File::open(path) {
        Ok(file) => mcf::read_aux_entry_bytes(&file, mcf::CALIBRATION_ENTRY_NAME)?,
        Err(_) => None,
    };
    let cfg =
        mantle_engine::d1::prompt::D1Config::from_hf_bytes(hf_cfg_bytes, cal_bytes.as_deref())?;
    Ok(cfg)
}

fn boxed<M: Backend + 'static>(
    mut session: Session<M, Codec>,
    tokenizer: &Arc<Tokenizer>,
) -> Box<dyn Turns> {
    configure_session_checkpoint(&mut session);
    Box::new(Live {
        session,
        tokenizer: Arc::clone(tokenizer),
    })
}

/// One finished turn.
pub(crate) struct Outcome {
    /// The reply content before framing tokens were stripped, for tool-call parsing.
    pub raw_answer: String,
    pub reasoning: String,
    /// Why generation stopped.
    pub stopped: Stop,
    pub summary: RunSummary,
}

pub(crate) fn prompt_starts_inside_thinking(prompt: &str, tags: &ThinkTags) -> bool {
    let prompt = prompt.trim_end().as_bytes();
    let open = tags.open.as_bytes();
    !open.is_empty()
        && prompt.len() >= open.len()
        && prompt[prompt.len() - open.len()..].eq_ignore_ascii_case(open)
}

/// Signals a scoped deadline watcher to exit as soon as generation ends.
struct ScopeSignal<'a>(&'a (Mutex<bool>, Condvar));

impl Drop for ScopeSignal<'_> {
    fn drop(&mut self) {
        let (lock, cvar) = self.0;
        let mut finished = lock.lock().unwrap_or_else(|e| e.into_inner());
        *finished = true;
        cvar.notify_all();
    }
}

/// Runs one turn and streams it through `output`: thinking dim on stderr,
/// the answer on stdout.
pub(crate) fn stream_turn(
    loaded: &mut Loaded,
    rendered: &RenderedPrompt,
    media: &MediaInput,
    cli: &RunArgs,
    steps: i64,
    output: &mut Output<'_>,
    cancel: &AtomicBool,
) -> Result<Outcome, String> {
    stream_turn_with_deadline(loaded, rendered, media, cli, steps, output, cancel, None)
}

/// Runs one turn like [`stream_turn`], cancelling generation early if
/// `deadline` expires before the reply completes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn stream_turn_with_deadline(
    loaded: &mut Loaded,
    rendered: &RenderedPrompt,
    media: &MediaInput,
    cli: &RunArgs,
    steps: i64,
    output: &mut Output<'_>,
    cancel: &AtomicBool,
    deadline: Option<Instant>,
) -> Result<Outcome, String> {
    let started = Instant::now();
    if let Some(dl) = deadline
        && Instant::now() >= dl
    {
        let stopped = if cancel.load(Ordering::SeqCst) {
            Stop::Cancelled
        } else {
            Stop::TimeBudget
        };
        return Ok(Outcome {
            raw_answer: String::new(),
            reasoning: String::new(),
            stopped,
            summary: RunSummary {
                gen_tps: 0.0,
                gen_tokens: 0,
                gen_secs: 0.0,
                prompt_tps: 0.0,
                prompt_tokens: 0,
                prompt_secs: 0.0,
                total_secs: started.elapsed().as_secs_f64(),
                context: 0,
                thought_tokens: 0,
                context_limit: loaded.turns.context_limit(),
                stop: stopped.label(),
                spec_rounds: 0,
                spec_drafted: 0,
                spec_accepted: 0,
            },
        });
    }
    if loaded.turns.batches_reasoning_output() {
        output.note_generation_start(started);
    }
    let round_cancel = AtomicBool::new(cancel.load(Ordering::SeqCst));
    let deadline_hit = AtomicBool::new(false);
    let active_cancel: &AtomicBool = if deadline.is_some() {
        &round_cancel
    } else {
        cancel
    };
    let mut run = |stream: &mut dyn FnMut(&str)| {
        let check_deadline = || {
            if let Some(dl) = deadline {
                if cancel.load(Ordering::SeqCst) {
                    round_cancel.store(true, Ordering::SeqCst);
                } else if Instant::now() >= dl {
                    deadline_hit.store(true, Ordering::SeqCst);
                    round_cancel.store(true, Ordering::SeqCst);
                }
            }
        };
        let mut wrapped_stream = |text: &str| {
            stream(text);
            check_deadline();
        };
        if let Some(dl) = deadline {
            let done = (Mutex::new(false), Condvar::new());
            std::thread::scope(|scope| {
                let _ = std::thread::Builder::new()
                    .name("turn-deadline".into())
                    .spawn_scoped(scope, || {
                        let (lock, cvar) = &done;
                        let mut finished = lock.lock().unwrap_or_else(|e| e.into_inner());
                        while !*finished {
                            if cancel.load(Ordering::SeqCst) {
                                round_cancel.store(true, Ordering::SeqCst);
                                break;
                            }
                            let now = Instant::now();
                            if now >= dl {
                                deadline_hit.store(true, Ordering::SeqCst);
                                round_cancel.store(true, Ordering::SeqCst);
                                break;
                            }
                            let wait = dl
                                .saturating_duration_since(now)
                                .min(Duration::from_millis(50));
                            let (guard, _) = cvar
                                .wait_timeout(finished, wait)
                                .unwrap_or_else(|e| e.into_inner());
                            finished = guard;
                        }
                    });
                let _signal = ScopeSignal(&done);
                loaded.turns.turn_with_input(
                    &rendered.text,
                    media,
                    steps,
                    active_cancel,
                    &mut |ids| {
                        if cli.show_tokens {
                            style::input_tokens(ids);
                        }
                    },
                    &mut wrapped_stream,
                )
            })
        } else {
            loaded.turns.turn_with_input(
                &rendered.text,
                media,
                steps,
                active_cancel,
                &mut |ids| {
                    if cli.show_tokens {
                        style::input_tokens(ids);
                    }
                },
                &mut wrapped_stream,
            )
        }
    };
    let mut answer = String::new();
    let mut reasoning_text = String::new();
    let mut ended_inside_thinking = false;
    let ran = if cli.reasoning_format.eq_ignore_ascii_case("none") {
        let mut ran = run(&mut |text| output.content(text))?;
        answer = std::mem::take(&mut ran.result.generated_text);
        ran
    } else {
        let tags = match (
            &rendered.display.thinking_open,
            &rendered.display.thinking_close,
        ) {
            (Some(open), Some(close)) => ThinkTags::new(open, close),
            _ => ThinkTags::for_arch(&loaded.arch),
        };
        let starts_inside = prompt_starts_inside_thinking(&rendered.text, &tags);
        let mut splitter = Splitter::with_tags(tags);
        if starts_inside {
            splitter.start_inside_thinking();
        }
        if cli.reasoning_budget >= 0 {
            splitter.set_reasoning_budget(cli.reasoning_budget);
        }
        let mut route = |kind: DeltaKind, text: &str| match kind {
            DeltaKind::Reasoning => {
                reasoning_text.push_str(text);
                output.reasoning(text);
            }
            DeltaKind::Content => {
                answer.push_str(text);
                output.content(text);
            }
        };
        let ran = run(&mut |text| {
            for delta in splitter.push(text) {
                route(delta.kind, &delta.text);
            }
        });
        for delta in splitter.flush() {
            route(delta.kind, &delta.text);
        }
        ended_inside_thinking = splitter.ended_inside_thinking();
        ran?
    };
    output.finish_content();
    output.end_thinking();
    let stopped = match Stop::of(&ran.result.stats, ran.steps, ran.capped) {
        Stop::Cancelled
            if !cancel.load(Ordering::SeqCst) && deadline_hit.load(Ordering::SeqCst) =>
        {
            Stop::TimeBudget
        }
        other => other,
    };
    if ended_inside_thinking
        && answer.trim().is_empty()
        && !reasoning_text.trim().is_empty()
        && matches!(stopped, Stop::Length | Stop::Context)
    {
        style::notice(&format!(
            "the token budget ran out inside a thinking block ({} reasoning tokens, no answer). \
             Increase --max-tokens (or -n) to let the model finish.",
            output.thought_tokens(),
        ));
    }
    let stats = ran.result.stats;
    let rate = |tokens: usize, secs: f64| {
        if secs > 0.0 {
            tokens as f64 / secs
        } else {
            0.0
        }
    };
    let gen_secs = stats.generation_duration.as_secs_f64();
    let prompt_secs = stats.prompt_duration.as_secs_f64();
    Ok(Outcome {
        raw_answer: answer,
        reasoning: reasoning_text,
        stopped,
        summary: RunSummary {
            gen_tps: rate(stats.tokens_generated, gen_secs),
            gen_tokens: stats.tokens_generated,
            gen_secs,
            prompt_tps: rate(stats.prompt_tokens, prompt_secs),
            prompt_tokens: stats.prompt_tokens,
            prompt_secs,
            total_secs: started.elapsed().as_secs_f64(),
            context: ran.result.tokens.len(),
            thought_tokens: output.thought_tokens(),
            context_limit: loaded.turns.context_limit(),
            stop: stopped.label(),
            spec_rounds: stats.spec_rounds,
            spec_drafted: stats.spec_drafted,
            spec_accepted: stats.spec_accepted,
        },
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn lookup_index_requires_lookup() {
        let mut cli = run_args(&["--lookup-index", "workspace"]);
        cli.mtp = false;
        cli.mtp_steps = None;
        let err = load(
            Path::new("missing.mcf"),
            &cli,
            &config::Config::default(),
            1,
        )
        .err()
        .expect("must refuse");
        assert!(err.to_string().contains("--lookup"), "{err}");
    }

    #[test]
    fn mtp_steps_requires_mtp_and_positive_steps() {
        let mut cli = run_args(&["--mtp-steps", "3"]);
        cli.mtp = false;
        let err = load(
            Path::new("missing.mcf"),
            &cli,
            &config::Config::default(),
            1,
        )
        .err()
        .expect("must refuse --mtp-steps without --mtp");
        assert!(err.to_string().contains("--mtp"), "{err}");

        let mut zero_cli = run_args(&["--mtp", "--mtp-steps", "0"]);
        zero_cli.mtp = true;
        zero_cli.mtp_steps = Some(0);
        let err = load(
            Path::new("missing.mcf"),
            &zero_cli,
            &config::Config::default(),
            1,
        )
        .err()
        .expect("must refuse --mtp-steps 0");
        assert!(err.to_string().contains("at least 1"), "{err}");

        assert_eq!(resolve_mtp_steps(false, None, 4), None);
        assert_eq!(resolve_mtp_steps(true, None, 4), Some(4));
        assert_eq!(resolve_mtp_steps(true, Some(2), 4), Some(2));
        assert_eq!(resolve_mtp_steps(true, None, 0), None);
    }

    #[test]
    fn load_for_serve_propagates_invalid_draft_model_error() {
        let opts = ServeLoadOpts {
            backend: "auto".into(),
            cache_type: "q8".into(),
            max_context: Some(64),
            loops: None,
            verify: "off".into(),
            verify_key: None,
            mtp: false,
            mtp_steps: None,
            draft_verify_rollback: crate::DraftVerifyRollbackArg::Auto,
            draft_model: Some(PathBuf::from("/nonexistent/mantle-serve-draft.mcf")),
            draft_tokens: 0,
            draft_confidence: 0.0,
            draft_codebook_placement: crate::DraftCodebookPlacementArg::Auto,
            lookup: 0,
            lookup_index: None,
            prefix_cache_tokens: 0,
            max_parked_sequences: 0,
            specache: None,
            sigma: crate::sigma::Request::default(),
        };
        let err = match load_for_serve(Path::new("missing.mcf"), &opts) {
            Ok(_) => panic!("missing draft model must fail"),
            Err(err) => err,
        };
        assert!(err.to_string().contains("open draft model"), "{err}");
    }

    #[test]
    fn steps_are_capped_to_the_room_left_in_the_context() {
        assert_eq!(cap_steps(-1, 10, 100), Ok((90, true)));
        assert_eq!(cap_steps(500, 10, 100), Ok((90, true)));
        assert_eq!(cap_steps(20, 10, 100), Ok((20, false)));
        assert_eq!(cap_steps(-1, 10, 0), Ok((-1, false)), "no known limit");
        let full = cap_steps(5, 100, 100).expect_err("no room at all");
        assert!(full.starts_with("context full"), "{full}");
    }

    fn stats(generated: usize, cancelled: bool) -> Stats {
        Stats {
            tokens_generated: generated,
            cancelled,
            ..Stats::default()
        }
    }

    #[test]
    fn prompt_open_tag_detection_uses_model_specific_tags() {
        let gemma4 = ThinkTags::for_arch("gemma4");
        assert!(prompt_starts_inside_thinking(
            "<|turn>model\n<|channel>thought\n",
            &gemma4
        ));
        assert!(!prompt_starts_inside_thinking(
            "<|turn>model\n<think>\n",
            &gemma4
        ));
        let chatml = ThinkTags::chatml();
        assert!(prompt_starts_inside_thinking(
            "<|im_start|>assistant\n<THINK>  ",
            &chatml
        ));
        assert!(!prompt_starts_inside_thinking("🙂abcde", &chatml));
        assert!(!prompt_starts_inside_thinking("short", &chatml));
        assert!(!prompt_starts_inside_thinking(
            "answer",
            &ThinkTags::new("", "end")
        ));
    }

    #[test]
    fn the_stop_reason_says_what_ended_the_reply() {
        assert_eq!(Stop::of(&stats(3, false), 10, false), Stop::Eos);
        assert_eq!(Stop::of(&stats(10, false), 10, false), Stop::Length);
        assert_eq!(Stop::of(&stats(10, false), 10, true), Stop::Context);
        assert_eq!(Stop::of(&stats(4, true), 10, true), Stop::Cancelled);
        assert_eq!(Stop::of(&stats(4, false), -1, false), Stop::Eos);
        assert_eq!(Stop::TimeBudget.label(), "time_budget");
    }

    #[test]
    fn residency_header_inserts_sidecar_bytes_before_free() {
        let base = "residency: ctx 20992, moe 1 dev / 23 host (0 pooled, 23 pinned 12.28GiB), weights 1.77GiB, kv 798.7MiB, free 373.2MiB";
        assert_eq!(format_residency_header(base, 0), base);
        assert_eq!(
            format_residency_header(base, 280 << 20),
            "residency: ctx 20992, moe 1 dev / 23 host (0 pooled, 23 pinned 12.28GiB), weights 1.77GiB, kv 798.7MiB, sidecar 280MiB, free 373.2MiB"
        );
        assert_eq!(
            format_residency_header("residency: custom", 64 << 20),
            "residency: custom, sidecar 64MiB"
        );
    }

    /// Parses `mantle run` with these arguments.
    pub(crate) fn run_args(argv: &[&str]) -> RunArgs {
        use clap::{CommandFactory, FromArgMatches};
        let mut full = vec!["mantle", "run"];
        full.extend_from_slice(argv);
        let matches = crate::Cli::command()
            .try_get_matches_from(full)
            .expect("parse");
        match crate::Cli::from_arg_matches(&matches)
            .expect("args")
            .command
        {
            Some(crate::Commands::Run(args)) => *args,
            other => panic!("expected run, got {other:?}"),
        }
    }

    /// The small model the conversation tests run on, or `None` to skip.
    #[cfg(feature = "full-parity")]
    pub(crate) fn small_model() -> Option<PathBuf> {
        let path = mantle_testkit::model_dir().join("gemma-3-270m-it.k4.mcf");
        if path.exists() {
            return Some(path);
        }
        mantle_testkit::skip!("skip: {} not present", path.display());
        None
    }

    /// A second turn prefills only what is new: the session keeps the first
    /// turn in the KV cache. The first turn's prefill is the yardstick, so a
    /// full re-prefill on turn two would fail the check.
    #[cfg(feature = "full-parity")]
    #[test]
    fn a_second_turn_reuses_the_first_from_the_kv_cache() {
        let Some(model) = small_model() else {
            return;
        };
        let cli = run_args(&[
            "--backend",
            "cpu",
            "-c",
            "512",
            "-n",
            "8",
            "--seed",
            "1",
            "-q",
        ]);
        let mut loaded = load(&model, &cli, &config::Config::default(), 1).expect("load");
        let media = MediaInput::default();
        let cancel = AtomicBool::new(false);
        let mut messages = vec![crate::user_message("Say hello.", &media)];
        let mut output = Output::detect().with_stats(crate::style::Stats::Off);
        let rendered = crate::render_conversation(&loaded, &messages, &cli).expect("render");
        let first = stream_turn(
            &mut loaded,
            &rendered,
            &media,
            &cli,
            cli.steps,
            &mut output,
            &cancel,
        )
        .expect("turn one");
        messages.push(crate::assistant_message(output.unframed(first.raw_answer)));
        messages.push(crate::user_message("And goodbye.", &media));
        let rendered = crate::render_conversation(&loaded, &messages, &cli).expect("render");
        let expected = loaded.tokenizer.encode(&rendered.text).expect("encode");
        let full = expected.len();
        let second = stream_turn(
            &mut loaded,
            &rendered,
            &media,
            &cli,
            cli.steps,
            &mut output,
            &cancel,
        )
        .expect("turn two");
        assert!(
            second.summary.prompt_tokens < full - first.summary.prompt_tokens + 2,
            "turn two prefilled {} of {full} prompt tokens; turn one alone was {}",
            second.summary.prompt_tokens,
            first.summary.prompt_tokens
        );
        assert_eq!(second.summary.context_limit, 512);

        // A history that changes partway, as when a template drops earlier
        // thinking, keeps the cache up to the change: everything before the
        // first answer is reused.
        let mut edited = messages.clone();
        edited[1] = crate::assistant_message("Hi there, nice to meet you!");
        let rendered_edit = crate::render_conversation(&loaded, &edited, &cli).expect("render");
        let edited_len = loaded
            .tokenizer
            .encode(&rendered_edit.text)
            .expect("encode")
            .len();
        let third = stream_turn(
            &mut loaded,
            &rendered_edit,
            &media,
            &cli,
            cli.steps,
            &mut output,
            &cancel,
        )
        .expect("edited turn");
        assert!(
            third.summary.prompt_tokens < edited_len - first.summary.prompt_tokens + 2,
            "the edited turn prefilled {} of {edited_len} prompt tokens; turn one alone was {}",
            third.summary.prompt_tokens,
            first.summary.prompt_tokens
        );

        // After a reset nothing is reused: the whole prompt is prefilled.
        loaded.turns.reset();
        let mut reported = Vec::new();
        let again = loaded
            .turns
            .turn_with_input(
                &rendered.text,
                &media,
                cli.steps,
                &cancel,
                &mut |ids| reported.extend(ids.iter().map(|&id| id as u32)),
                &mut |_| {},
            )
            .expect("after reset");
        assert_eq!(again.result.stats.prompt_tokens, full);
        assert_eq!(reported, expected, "diagnostics exclude generated tokens");
    }

    #[test]
    fn load_retargets_stop_tokens_for_cli_chat_template_override() {
        let model =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../oracle/qwen3_5/tiny-model/tiny.mcf");
        let dir = std::env::temp_dir().join(format!("mantle_load_stop_{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let tok_json_path = dir.join("tokenizer.json");
        let tok_cfg_path = dir.join("tokenizer_config.json");
        let tok_json = br#"{
            "version": "1.0",
            "added_tokens": [
                {"id": 0, "content": "<|endoftext|>", "special": true},
                {"id": 1, "content": "<|im_start|>", "special": true},
                {"id": 2, "content": "<|im_end|>", "special": true},
                {"id": 3, "content": "<|eot_id|>", "special": true}
            ],
            "model": {
                "type": "BPE",
                "vocab": {"<|endoftext|>": 0, "<|im_start|>": 1, "<|im_end|>": 2, "<|eot_id|>": 3, "hi": 4},
                "merges": []
            }
        }"#;
        let tok_cfg = br#"{
            "eos_token": "<|endoftext|>",
            "chat_template": "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
        }"#;
        std::fs::write(&tok_json_path, tok_json).expect("write tokenizer.json");
        std::fs::write(&tok_cfg_path, tok_cfg).expect("write tokenizer_config.json");

        let tj = tok_json_path.to_str().expect("utf8 path");
        let tc = tok_cfg_path.to_str().expect("utf8 path");
        let cli_default = run_args(&[
            "--backend",
            "cpu",
            "-c",
            "64",
            "--tokenizer-json",
            tj,
            "--tokenizer-config",
            tc,
        ]);
        let loaded_default =
            load(&model, &cli_default, &config::Config::default(), 1).expect("load default");

        let override_tpl =
            "{% for m in messages %}{{ m['role'] }}\n{{ m['content'] }}<|eot_id|>\n{% endfor %}";
        let cli_override = run_args(&[
            "--backend",
            "cpu",
            "-c",
            "64",
            "--tokenizer-json",
            tj,
            "--tokenizer-config",
            tc,
            "--chat-template",
            override_tpl,
        ]);
        let loaded_override =
            load(&model, &cli_override, &config::Config::default(), 1).expect("load override");

        std::fs::remove_dir_all(&dir).ok();

        assert!(
            loaded_default.stop_tokens.contains(&2) && !loaded_default.stop_tokens.contains(&3),
            "default load should derive embedded <|im_end|> (2), not <|eot_id|> (3): {:?}",
            loaded_default.stop_tokens
        );
        assert!(
            loaded_override.stop_tokens.contains(&3) && !loaded_override.stop_tokens.contains(&2),
            "override load should retarget to <|eot_id|> (3) instead of embedded <|im_end|> (2): {:?}",
            loaded_override.stop_tokens
        );
    }

    #[test]
    fn prefill_cached_prefix_keeps_last_token_for_logits() {
        assert_eq!(prefill_cached_prefix(&[], &[1, 2, 3]), 0);
        assert_eq!(prefill_cached_prefix(&[1, 2, 9], &[1, 2, 3]), 2);
        assert_eq!(prefill_cached_prefix(&[1, 2, 3], &[1, 2, 3]), 2);
        assert_eq!(prefill_cached_prefix(&[1, 2, 3, 4], &[1, 2, 3]), 2);
        assert_eq!(prefill_cached_prefix(&[1], &[1]), 0);
    }

    #[test]
    fn minicpmo_token_id_requires_a_single_id() {
        let tok_json = br#"{
            "model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "<image>": 3, "<unk>": 4}, "merges": []},
            "added_tokens": [
                {"id": 3, "content": "<image>", "special": true},
                {"id": 4, "content": "<unk>", "special": true}
            ]
        }"#;
        let tok = Tokenizer::from_slices(tok_json, br#"{}"#).expect("tokenizer");
        assert_eq!(minicpmo_token_id(&tok, "<image>"), Ok(3));
        assert_eq!(minicpmo_token_id(&tok, "<unk>"), Ok(4));
        let err = minicpmo_token_id(&tok, "ab").expect_err("two ids must be rejected");
        assert!(err.contains("want exactly one"), "{err}");
    }
}
