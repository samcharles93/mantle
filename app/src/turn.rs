//! One loaded model and the code that runs a turn on it.
//!
//! A one-shot answer, a conversation and a side-by-side run all go through
//! [`load`] and [`stream_turn`], so each backend is wired up once. The session
//! underneath keeps the KV cache up to where the next prompt departs from the
//! last one, when the model can rewind.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use mantle_app::template::resolve::prompt_template;
use mantle_app::template::{
    Engine as TemplateEngine, Message, RenderOptions as TemplateOptions, Value,
};
use mantle_decoding::gen_config::{GenDefaults, build_stop_tokens};
use mantle_decoding::reasoning::{DeltaKind, Splitter, ThinkTags};
use mantle_decoding::sampler::Sampler;
use mantle_engine::dspark::{DSparkModel, load_dspark_for_target};
use mantle_engine::generate::{Model as GenModel, Stats};
use mantle_engine::inkling::InklingMtpModel;
use mantle_engine::loader::LoadOptions;
use mantle_engine::lookup::PromptLookup;
use mantle_engine::multimodal::{ExpandedPrompt, MediaInput, expand_prompt};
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
    /// The underlying driver when this backend supports continuous batching.
    fn batch_driver_mut(&mut self) -> Option<BatchDriver<'_>> {
        None
    }
}

impl Backend for Runner {
    fn context_limit(&self) -> usize {
        self.instance().max_context
    }

    fn media_instance(&self) -> Option<&Instance> {
        Some(self.instance())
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
}

#[cfg(feature = "vulkan")]
impl Backend for mantle_vulkan::VulkanModel {
    fn context_limit(&self) -> usize {
        mantle_vulkan::VulkanModel::max_context(self)
    }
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
}

impl Stop {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Stop::Eos => "eos",
            Stop::Length => "length",
            Stop::Context => "context",
            Stop::Cancelled => "cancelled",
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
    fn batch_driver_mut(&mut self) -> Option<BatchDriver<'_>> {
        None
    }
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
            let result =
                self.session
                    .generate_tokens(prompt, &ids, steps, Some(cancel), Some(stream))?;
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
        let expanded = self
            .session
            .model()
            .expand_media(media, &ids, &mut encode_text)?;
        input(&expanded.tokens);
        let prompt_len = expanded.tokens.len();
        let (steps, capped) = cap_steps(steps, prompt_len, limit)?;
        self.session.reset();
        let result = self.session.generate_with_expanded(
            prompt,
            &expanded,
            steps,
            Some(cancel),
            Some(stream),
        )?;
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
}

/// Renders the per-operation GPU table recorded so far.
pub(crate) type ProfileReport = Box<dyn Fn() -> String>;

/// A model ready to take turns, with what rendering a prompt needs.
pub(crate) struct Loaded {
    pub turns: Box<dyn Turns>,
    /// Present on the CUDA backend when `--profile` was given.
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
    /// Active SpeCache configuration, if enabled for this loaded model.
    pub specache: Option<crate::SpecacheCliOpts>,
    /// Present when the loaded container declares a D1 System One decision model.
    pub d1: Option<mantle_engine::d1::prompt::D1Config>,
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
    pub verify: String,
    pub verify_key: Option<String>,
    pub mtp: bool,
    pub mtp_steps: Option<usize>,
    pub draft_model: Option<PathBuf>,
    pub draft_tokens: usize,
    pub draft_confidence: f64,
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
    specache: Option<crate::SpecacheCliOpts>,
    draft_model: Option<PathBuf>,
    draft_tokens: usize,
    draft_confidence: f64,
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

/// Loads `path` with the run flags, ready to take turns.
pub(crate) fn load(
    path: &Path,
    cli: &RunArgs,
    cfg: &config::Config,
    seed: i64,
) -> Result<Loaded, Box<dyn std::error::Error>> {
    if cli.mtp && cli.draft_model.is_some() {
        return Err("--mtp and --draft-model cannot be combined".into());
    }
    if cli.lookup > 0 && (cli.mtp || cli.draft_model.is_some()) {
        return Err("--lookup cannot be combined with --mtp or --draft-model".into());
    }
    if cli.lookup == 0 && cli.lookup_index.is_some() {
        return Err("--lookup-index requires --lookup".into());
    }
    let mtp_steps = cli
        .mtp_steps
        .or((cli.draft_tokens > 0).then_some(cli.draft_tokens));
    let opts = ModelLoadOpts {
        backend: cli.backend.clone(),
        cache_type: cli.cache_type.clone(),
        max_context: cli.max_context,
        loops: cli.loops,
        loop_exit: crate::parse_loop_exit_args(cli.loop_exit.as_deref(), &cli.loop_kv_policy)?,
        no_swa: cli.no_swa,
        profile: cli.profile,
        show_plan: cli.show_plan,
        cpu_only: cpu_only(cli),
        mtp: cli.mtp,
        mtp_steps,
        specache: cli.specache.options(),
        draft_model: cli.draft_model.clone(),
        draft_tokens: cli.draft_tokens,
        draft_confidence: cli.draft_confidence,
        lookup: cli.lookup,
        lookup_index: cli.lookup_index.clone(),
        tokenizer_paths: TokenizerPaths {
            tokenizer_json: cli.tokenizer_json.clone(),
            tokenizer_config: cli.tokenizer_config.clone(),
            tiktoken_model: cli.tiktoken_model.clone(),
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
    let mtp_steps = serve
        .mtp_steps
        .or((serve.draft_tokens > 0).then_some(serve.draft_tokens));
    let opts = ModelLoadOpts {
        backend: serve.backend.clone(),
        cache_type: serve.cache_type.clone(),
        max_context: serve.max_context,
        loops: None,
        loop_exit: None,
        no_swa: false,
        profile: false,
        show_plan: false,
        cpu_only: serve
            .draft_model
            .as_ref()
            .map(|_| "--draft-model runs on the CPU backend only"),
        mtp: serve.mtp,
        mtp_steps,
        specache: serve.specache,
        draft_model: serve.draft_model.clone(),
        draft_tokens: serve.draft_tokens,
        draft_confidence: serve.draft_confidence,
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
            loop_exit: opts.loop_exit,
            cpu_only: opts.cpu_only,
            profile: opts.profile,
            mtp: opts.mtp,
            mtp_steps: opts.mtp_steps,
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
                specache: Option<crate::SpecacheCliOpts>| Loaded {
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
        specache,
        d1: d1.clone(),
    };
    let (turns, active_specache): (Box<dyn Turns>, Option<crate::SpecacheCliOpts>) = match engine {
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
            let profile = device
                .profile_handle()
                .map(|handle| Box::new(move || handle.report()) as ProfileReport);
            let mut session = Session::new(*device, sampler, codec, stop);
            session.set_lookup((opts.lookup > 0).then(|| PromptLookup::new(opts.lookup)));
            session.set_lookup_index(lookup_index);
            return Ok(live(
                boxed(session, &tokenizer),
                profile,
                "cuda",
                active_specache,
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
            let profile = device.profiler_handle().map(|handle| {
                Box::new(move || handle.lock().map(|g| g.clone()).unwrap_or_default())
                    as ProfileReport
            });
            let mut session = Session::new(*device, sampler, codec, stop);
            session.set_lookup((opts.lookup > 0).then(|| PromptLookup::new(opts.lookup)));
            session.set_lookup_index(lookup_index);
            return Ok(live(boxed(session, &tokenizer), profile, "vulkan", None));
        }
        Engine::Cpu(mut instance) => {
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
            match &opts.draft_model {
                Some(draft) => {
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
                        let passes = opts
                            .loops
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
                    let passes = opts
                        .loops
                        .unwrap_or_else(|| instance.config.loop_passes_max.max(1));
                    let mut model = Runner::load_with_passes(*instance, passes)?;
                    let active_specache = match (opts.specache, model.dense_mut()) {
                        (Some(sc), Some(dense)) => {
                            dense.enable_specache(sc.to_engine_config());
                            Some(sc)
                        }
                        (Some(_), None) => {
                            style::notice(
                                "--specache is not available for inkling2_loop; decoding without it",
                            );
                            None
                        }
                        (None, _) => None,
                    };
                    let lookup = match (opts.lookup, model.dense_mut().is_some()) {
                        (0, _) => None,
                        (n, true) => Some(PromptLookup::new(n)),
                        (_, false) => {
                            style::notice(
                                "--lookup is not available for inkling2_loop; decoding without it",
                            );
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
            }
        }
    };
    Ok(live(turns, None, "cpu", active_specache))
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
    session: Session<M, Codec>,
    tokenizer: &Arc<Tokenizer>,
) -> Box<dyn Turns> {
    Box::new(Live {
        session,
        tokenizer: Arc::clone(tokenizer),
    })
}

pub(crate) fn stop_tokens(tokenizer: &Tokenizer, gen_defaults: &GenDefaults) -> Vec<i32> {
    build_stop_tokens(
        tokenizer.eos_id().map(|id| id as i32).unwrap_or(-1),
        &gen_defaults.eos_token_ids,
    )
}

/// Extends [`stop_tokens`] with the special token emitted after a synthetic
/// assistant reply in the checkpoint's embedded chat template.
#[cfg(test)]
pub(crate) fn stop_tokens_for(
    tokenizer: &Tokenizer,
    gen_defaults: &GenDefaults,
    tok_cfg: &[u8],
) -> Vec<i32> {
    stop_tokens_for_resolved(tokenizer, gen_defaults, tok_cfg, b"", "", None)
}

/// Extends [`stop_tokens`] using the resolved template, including an explicit
/// `--chat-template` override and architecture defaults.
pub(crate) fn stop_tokens_for_resolved(
    tokenizer: &Tokenizer,
    gen_defaults: &GenDefaults,
    tok_cfg: &[u8],
    hf_cfg: &[u8],
    arch: &str,
    template_override: Option<&str>,
) -> Vec<i32> {
    let mut stops = stop_tokens(tokenizer, gen_defaults);
    let resolved = prompt_template(template_override, tok_cfg, hf_cfg, arch);
    let engine = if template_override.is_some_and(|s| !s.trim().is_empty()) {
        TemplateEngine::Jinja
    } else {
        TemplateEngine::Auto
    };
    let Some(marker) = turn_end_marker(tokenizer, &resolved.template, arch, engine) else {
        return stops;
    };
    if let Ok(ids) = tokenizer.encode_raw(&marker)
        && ids.len() == 1
    {
        let id = ids[0] as i32;
        if !stops.contains(&id) {
            stops.push(id);
        }
    }
    stops
}

const TURN_CONTENT_PROBE: &str = "ZZTURNENDZZ";
const TURN_REASONING_PROBE: &str = "ZZREASONINGZZ";

fn trim_probe_whitespace(text: &str) -> &str {
    text.trim_matches(|ch: char| ch.is_ascii_whitespace())
}

fn render_turn_probe(
    tokenizer: &Tokenizer,
    template: &str,
    arch: &str,
    engine: TemplateEngine,
) -> Option<mantle_app::template::Rendered> {
    let message = Message {
        role: "assistant".to_string(),
        content: Some(Value::String(TURN_CONTENT_PROBE.to_string())),
        reasoning_content: Some(TURN_REASONING_PROBE.to_string()),
        ..Message::default()
    };
    let bos = tokenizer
        .bos_id()
        .map(|id| tokenizer.token_string(id))
        .unwrap_or_default();
    let eos = tokenizer
        .eos_id()
        .map(|id| tokenizer.token_string(id))
        .unwrap_or_default();
    let rendered = mantle_app::template::render(&TemplateOptions {
        template,
        arch,
        bos_token: bos,
        eos_token: eos,
        add_bos: tokenizer.add_bos(),
        messages: std::slice::from_ref(&message),
        engine,
        ..TemplateOptions::default()
    })
    .ok()?;
    rendered.matched.then_some(rendered)
}

/// Returns a final turn marker only when it occurs once in the probe, so a
/// reasoning boundary cannot become a stop token.
fn turn_end_marker(
    tokenizer: &Tokenizer,
    template: &str,
    arch: &str,
    engine: TemplateEngine,
) -> Option<String> {
    let rendered = render_turn_probe(tokenizer, template, arch, engine)?;
    let eos = tokenizer
        .eos_id()
        .map(|id| tokenizer.token_string(id))
        .unwrap_or_default();
    let suffix = trim_probe_whitespace(rendered.output.rsplit_once(TURN_CONTENT_PROBE)?.1);
    let marker = tokenizer
        .special_tokens()
        .into_iter()
        .find(|token| suffix.starts_with(token.as_str()))?;
    if rendered.output.matches(marker.as_str()).count() != 1 {
        return None;
    }

    let mut tail = trim_probe_whitespace(&rendered.output);
    if !eos.is_empty() && marker != eos {
        tail = trim_probe_whitespace(tail.strip_suffix(eos).unwrap_or(tail));
    }
    tail.ends_with(marker.as_str()).then_some(marker)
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
    let started = Instant::now();
    output.note_generation_start(started);
    let mut run = |stream: &mut dyn FnMut(&str)| {
        loaded.turns.turn_with_input(
            &rendered.text,
            media,
            steps,
            cancel,
            &mut |ids| {
                if cli.show_tokens {
                    style::input_tokens(ids);
                }
            },
            stream,
        )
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
    let stopped = Stop::of(&ran.result.stats, ran.steps, ran.capped);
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
        let cli = run_args(&["--lookup-index", "workspace"]);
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
    fn stop_tokens_for_adds_chat_template_turn_end_special_token() {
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
        let tokenizer = Tokenizer::from_slices(tok_json, tok_cfg).expect("tokenizer");
        let defaults = GenDefaults::default();
        assert_eq!(stop_tokens(&tokenizer, &defaults), vec![0]);
        let stops = stop_tokens_for(&tokenizer, &defaults, tok_cfg);
        assert_eq!(
            stops,
            vec![0, 2],
            "must add <|im_end|> used by chat_template, without adding unused <|eot_id|>"
        );
    }

    fn probe_tokenizer(tokens: &[(&str, u32)], tok_cfg: &[u8]) -> Tokenizer {
        let added = tokens
            .iter()
            .map(|(text, id)| serde_json::json!({"id": id, "content": text, "special": true}))
            .collect::<Vec<_>>();
        let vocab = tokens
            .iter()
            .map(|(text, id)| ((*text).to_string(), serde_json::json!(id)))
            .collect::<serde_json::Map<String, serde_json::Value>>();
        let json = serde_json::json!({
            "version": "1.0",
            "added_tokens": added,
            "model": {"type": "BPE", "vocab": vocab, "merges": []}
        });
        let bytes = serde_json::to_vec(&json).expect("tokenizer json");
        Tokenizer::from_slices(&bytes, tok_cfg).expect("tokenizer")
    }

    #[test]
    fn stop_tokens_for_derives_a_custom_marker_after_whitespace() {
        let tok_cfg = br#"{
            "eos_token": "<|endoftext|>",
            "chat_template": "{% for m in messages %}<|turn>{{ m['role'] }}\n{{ m['content'] }}\t<turn|>\n{% endfor %}"
        }"#;
        let tokenizer = probe_tokenizer(
            &[("<|endoftext|>", 0), ("<|turn>", 1), ("<turn|>", 2)],
            tok_cfg,
        );
        let stops = stop_tokens_for(&tokenizer, &GenDefaults::default(), tok_cfg);
        assert_eq!(stops, vec![0, 2], "the opener must not become a stop");
    }

    #[test]
    fn stop_tokens_for_rejects_a_reasoning_boundary_marker() {
        let tok_cfg = br#"{
            "eos_token": "<|endoftext|>",
            "chat_template": "{% for m in messages %}<|message_model|>{% if m.role == 'assistant' %}<|content_thinking|>{{ m.reasoning_content }}<|end_message|>{% endif %}<|content_text|>{{ m.content }}<|end_message|>{% endfor %}"
        }"#;
        let tokenizer = probe_tokenizer(
            &[
                ("<|endoftext|>", 0),
                ("<|message_model|>", 1),
                ("<|content_thinking|>", 2),
                ("<|content_text|>", 3),
                ("<|end_message|>", 4),
            ],
            tok_cfg,
        );
        let config: serde_json::Value = serde_json::from_slice(tok_cfg).expect("config");
        let template = config["chat_template"].as_str().expect("chat template");
        let rendered = render_turn_probe(&tokenizer, template, "test", TemplateEngine::Auto)
            .expect("probe renders");
        assert_eq!(
            rendered.output.matches("<|end_message|>").count(),
            2,
            "the probe must reach both reasoning and content boundaries: {}",
            rendered.output
        );
        let stops = stop_tokens_for(&tokenizer, &GenDefaults::default(), tok_cfg);
        assert_eq!(stops, vec![0]);
    }

    #[test]
    fn stop_tokens_for_uses_the_architecture_default_template() {
        let tok_cfg = br#"{"eos_token": "<|endoftext|>"}"#;
        let tokenizer = probe_tokenizer(
            &[("<|endoftext|>", 0), ("<|im_start|>", 1), ("<|im_end|>", 2)],
            tok_cfg,
        );
        let defaults = GenDefaults::default();
        assert_eq!(
            stop_tokens_for_resolved(&tokenizer, &defaults, tok_cfg, b"", "lfm2", None),
            vec![0, 2]
        );
        assert_eq!(
            stop_tokens_for_resolved(&tokenizer, &defaults, tok_cfg, b"", "unknown", None),
            vec![0]
        );
    }

    #[test]
    fn stop_tokens_for_resolved_retargets_explicit_chat_template_override() {
        let tok_cfg = br#"{
            "eos_token": "<|endoftext|>",
            "chat_template": "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
        }"#;
        let tokenizer = probe_tokenizer(
            &[
                ("<|endoftext|>", 0),
                ("<|im_start|>", 1),
                ("<|im_end|>", 2),
                ("<|eot_id|>", 3),
                ("<turn|>", 4),
            ],
            tok_cfg,
        );
        let defaults = GenDefaults::default();
        // No override and whitespace-only override preserve the embedded template's stop.
        assert_eq!(
            stop_tokens_for_resolved(&tokenizer, &defaults, tok_cfg, b"", "qwen3", None),
            vec![0, 2]
        );
        assert_eq!(
            stop_tokens_for_resolved(&tokenizer, &defaults, tok_cfg, b"", "qwen3", Some("   ")),
            vec![0, 2]
        );

        // An inline override retargets stop tokens to the override's turn-end marker.
        let override_tpl =
            "{% for m in messages %}{{ m['role'] }}\n{{ m['content'] }}<|eot_id|>\n{% endfor %}";
        assert_eq!(
            stop_tokens_for_resolved(
                &tokenizer,
                &defaults,
                tok_cfg,
                b"",
                "qwen3",
                Some(override_tpl),
            ),
            vec![0, 3],
            "explicit override must retarget to <|eot_id|> instead of embedded <|im_end|>"
        );

        // A file-path override is read from disk and retargets stop tokens as well.
        let path =
            std::env::temp_dir().join(format!("mantle_stop_override_{}.jinja", std::process::id()));
        std::fs::write(
            &path,
            "{% for m in messages %}{{ m['role'] }}\n{{ m['content'] }}<turn|>\n{% endfor %}",
        )
        .expect("write override template");
        let stops =
            stop_tokens_for_resolved(&tokenizer, &defaults, tok_cfg, b"", "qwen3", path.to_str());
        std::fs::remove_file(&path).ok();
        assert_eq!(
            stops,
            vec![0, 4],
            "file-path override must retarget to <turn|>"
        );
    }

    #[test]
    fn stop_tokens_for_resolved_does_not_fall_back_to_arch_default_on_bad_override() {
        let tok_cfg = br#"{"eos_token": "<|endoftext|>"}"#;
        let tokenizer = probe_tokenizer(
            &[("<|endoftext|>", 0), ("<|im_start|>", 1), ("<|im_end|>", 2)],
            tok_cfg,
        );
        let defaults = GenDefaults::default();
        assert_eq!(
            stop_tokens_for_resolved(&tokenizer, &defaults, tok_cfg, b"", "lfm2", None),
            vec![0, 2]
        );
        assert_eq!(
            stop_tokens_for_resolved(
                &tokenizer,
                &defaults,
                tok_cfg,
                b"",
                "lfm2",
                Some("{{ raise_exception('bad template') }}"),
            ),
            vec![0],
            "a caller-supplied override must not silently fall back to the lfm2 default"
        );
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
}
