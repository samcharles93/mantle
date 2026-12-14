//! Worker-thread slot manager for `mantle serve`.
//!
//! Model sessions (`turn::Loaded`) are `!Send + !Sync`, so each residency slot
//! lives exclusively on a dedicated OS thread communicating with async HTTP
//! handlers over bounded channels:
//! - Main Slot: always running, dynamically switches models with strict
//!   unload-before-load (`active = None` before loading the replacement), and
//!   supports optional `--idle-unload`.
//! - Decide Slot (optional): loads one pinned model at startup before any Main
//!   Slot preload and never evicts it.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError, SyncSender, TrySendError};
use std::sync::{Arc, Mutex, RwLock};
use std::task::{Context, Poll};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use futures_core::Stream;
use mantle_app::template::{Message, ToolCall, Value};
use mantle_app::tools::parse::{ToolStreamFilter, parse_tool_calls};
use mantle_decoding::reasoning::{DeltaKind, Splitter, ThinkTags};
use mantle_decoding::sampler::Sampler;
use mantle_engine::batch_decode::{ContinuousBatcher, SequenceState};
use mantle_engine::generate::Decoder as GenDecoder;
use mantle_engine::multimodal::MediaInput;
use serde::Serialize;
use tokio::sync::{mpsc as tokio_mpsc, oneshot};

use crate::style::{flush_framing, push_framing, strip_framing_tokens};
use crate::turn::{self, BatchDriver, Loaded, ServeLoadOpts, Stop, prompt_starts_inside_thinking};
use crate::{SamplerOverrides, build_sampler_config, render_messages_prompt};

use super::error::ApiError;
use super::models::{ModelCatalog, ResolvedModel};

/// RAII cancellation guard: dropping the stream flips the shared flag so
/// `Generator::run_cancellable` exits at the next token boundary.
pub(crate) struct CancelOnDrop(pub(crate) Arc<AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

/// Async stream of generation events that cancels the active decode if dropped
/// early (for example, when an HTTP peer disconnects).
pub(crate) struct EventStream {
    model_id: String,
    rx: tokio_mpsc::Receiver<StreamEvent>,
    _cancel: CancelOnDrop,
}

impl EventStream {
    pub(crate) fn new(
        model_id: String,
        rx: tokio_mpsc::Receiver<StreamEvent>,
        cancel: CancelOnDrop,
    ) -> Self {
        Self {
            model_id,
            rx,
            _cancel: cancel,
        }
    }

    pub(crate) fn model_id(&self) -> &str {
        &self.model_id
    }

    pub(crate) async fn next_event(&mut self) -> Option<StreamEvent> {
        self.rx.recv().await
    }
}

impl Stream for EventStream {
    type Item = StreamEvent;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.rx.poll_recv(cx)
    }
}

/// Shared generation request executed by the Main Slot for all text/chat/tool
/// endpoints.
#[derive(Clone, Debug, Default)]
pub(crate) struct GenerateJob {
    pub model: Option<String>,
    pub messages: Vec<Message>,
    pub tools: Vec<Value>,
    pub max_output_tokens: Option<usize>,
    pub sampling: SamplerOverrides,
    pub stop: Vec<String>,
    pub reasoning_effort: Option<String>,
    pub disable_thinking: bool,
    pub reasoning_budget: i32,
}

/// Incremental and terminal events produced by one [`GenerateJob`].
#[derive(Clone, Debug)]
pub(crate) enum StreamEvent {
    ReasoningDelta(String),
    TextDelta(String),
    ToolCalls(Vec<ToolCall>),
    Done(GenerateOutcome),
    Error(ApiError),
}

/// Final summary emitted when a [`GenerateJob`] finishes.
#[derive(Clone, Debug)]
pub(crate) struct GenerateOutcome {
    pub model: String,
    pub backend: String,
    pub text: String,
    pub reasoning: String,
    pub tool_calls: Vec<ToolCall>,
    pub stop_reason: &'static str,
    pub input_tokens: usize,
    pub cached_tokens: usize,
    pub output_tokens: usize,
    pub reasoning_tokens: usize,
    pub prompt_tps: f64,
    pub gen_tps: f64,
}

/// One scored question inside a [`DecideJob`].
#[derive(Clone, Debug)]
pub(crate) struct DecideItem {
    pub messages: Vec<Message>,
    /// Candidate token groups tried in order; the first group whose entries
    /// all encode to a single vocabulary token is scored.
    pub candidate_groups: Vec<Vec<String>>,
}

/// Single-prefill multi-question scoring request.
#[derive(Clone, Debug)]
pub(crate) struct DecideJob {
    pub model: Option<String>,
    pub items: Vec<DecideItem>,
}

/// Raw candidate logits and token accounting for one [`DecideItem`].
#[derive(Clone, Debug)]
pub(crate) struct DecideItemResult {
    #[allow(dead_code)]
    pub group_index: usize,
    pub candidate_logits: Vec<f32>,
    #[allow(dead_code)]
    pub input_tokens: usize,
    #[allow(dead_code)]
    pub prefilled_tokens: usize,
}

/// Aggregate result of a [`DecideJob`].
#[derive(Clone, Debug)]
pub(crate) struct DecideOutcome {
    pub model: String,
    pub backend: String,
    pub slot: &'static str,
    pub items: Vec<DecideItemResult>,
    pub total_input_tokens: usize,
    pub cached_tokens: usize,
    pub latency_ms: f64,
}

/// Live residency status for one slot.
#[derive(Clone, Debug, Default, Serialize, PartialEq, Eq)]
pub(crate) struct SlotInfo {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub backend: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_limit: Option<usize>,
}

/// Snapshot of both slots for `/healthz` and `/v1/models`.
#[derive(Clone, Debug, Default, Serialize, PartialEq, Eq)]
pub(crate) struct SlotStatusSnapshot {
    pub main: SlotInfo,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decide: Option<SlotInfo>,
}

/// One queued generation request handed to a continuous-batching session.
pub(crate) struct BatchGenerateRequest {
    pub job: GenerateJob,
    pub cancel: Arc<AtomicBool>,
    pub tx: tokio_mpsc::Sender<StreamEvent>,
}

/// Backend session owned by a worker thread (`!Send` allowed).
pub(crate) trait SlotSession {
    fn model_id(&self) -> &str;
    fn backend_name(&self) -> &'static str;
    fn context_limit(&self) -> usize;
    fn supports_continuous_batch(&self) -> bool {
        false
    }
    fn execute_generate(
        &mut self,
        job: &GenerateJob,
        cancel: &AtomicBool,
        emit: &mut dyn FnMut(StreamEvent),
    ) -> Result<GenerateOutcome, ApiError>;
    fn execute_generate_batch(
        &mut self,
        initial: Vec<BatchGenerateRequest>,
        _admit: &mut dyn FnMut(usize) -> Option<BatchGenerateRequest>,
    ) {
        for req in initial {
            if req.cancel.load(Ordering::Relaxed) {
                continue;
            }
            let cancel = &req.cancel;
            let tx = &req.tx;
            let mut emit = |event: StreamEvent| {
                if tx.blocking_send(event).is_err() {
                    cancel.store(true, Ordering::Relaxed);
                }
            };
            match self.execute_generate(&req.job, cancel, &mut emit) {
                Ok(outcome) => {
                    let _ = tx.blocking_send(StreamEvent::Done(outcome));
                }
                Err(err) => {
                    let _ = tx.blocking_send(StreamEvent::Error(err));
                }
            }
        }
    }
    fn execute_decide(&mut self, job: &DecideJob) -> Result<DecideOutcome, ApiError>;
}

/// Factory that loads a model onto a worker thread.
pub(crate) trait SlotLoader: Send + Sync + 'static {
    fn load(
        &self,
        model_id: &str,
        path: &Path,
        opts: &ServeLoadOpts,
    ) -> Result<Box<dyn SlotSession>, ApiError>;
}

/// Production loader backed by `turn::load_for_serve` (`prepare_model_verified`).
pub(crate) struct ProductionLoader;

impl SlotLoader for ProductionLoader {
    fn load(
        &self,
        model_id: &str,
        path: &Path,
        opts: &ServeLoadOpts,
    ) -> Result<Box<dyn SlotSession>, ApiError> {
        let loaded = turn::load_for_serve(path, opts)
            .map_err(|err| ApiError::from_load_error(format!("load {model_id}: {err}")))?;
        Ok(Box::new(LoadedSession {
            model_id: model_id.to_string(),
            loaded,
        }))
    }
}

struct LoadedSession {
    model_id: String,
    loaded: Loaded,
}

impl SlotSession for LoadedSession {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn backend_name(&self) -> &'static str {
        self.loaded.backend
    }

    fn context_limit(&self) -> usize {
        self.loaded.turns.context_limit()
    }

    fn supports_continuous_batch(&self) -> bool {
        !self.loaded.arch.eq_ignore_ascii_case("inkling2_loop")
            && (self.loaded.backend == "cpu"
                || (cfg!(feature = "cuda") && self.loaded.backend == "cuda"))
    }

    fn execute_generate(
        &mut self,
        job: &GenerateJob,
        cancel: &AtomicBool,
        emit: &mut dyn FnMut(StreamEvent),
    ) -> Result<GenerateOutcome, ApiError> {
        let fallback = job
            .messages
            .iter()
            .rev()
            .find(|m| m.role.eq_ignore_ascii_case("user"))
            .and_then(|m| m.text())
            .unwrap_or("");
        let rendered = render_messages_prompt(
            &job.messages,
            &job.tools,
            fallback,
            &self.loaded.tokenizer,
            &self.loaded.tok_cfg,
            &self.loaded.hf_cfg,
            &self.loaded.arch,
            None,
            job.reasoning_effort.as_deref(),
            job.disable_thinking,
        )
        .map_err(|err| ApiError::internal(format!("render prompt: {err}")))?;

        let default_seed = crate::random_seed();
        let sampler = Sampler::new(build_sampler_config(
            job.sampling,
            &self.loaded.gen_defaults,
            default_seed,
        ));
        self.loaded.turns.set_sampler(sampler);

        let tags = match (
            &rendered.display.thinking_open,
            &rendered.display.thinking_close,
        ) {
            (Some(open), Some(close)) => ThinkTags::new(open.clone(), close.clone()),
            _ => ThinkTags::for_arch(&self.loaded.arch),
        };
        let mut splitter = Splitter::with_tags(tags.clone());
        if prompt_starts_inside_thinking(&rendered.text, &tags) {
            splitter.start_inside_thinking();
        }
        if job.reasoning_budget >= 0 {
            splitter.set_reasoning_budget(job.reasoning_budget);
        }

        let framing = rendered.display.framing;
        let has_tools = !job.tools.is_empty();
        let mut tool_filter = has_tools.then(ToolStreamFilter::new);
        let mut stop_matcher = StopMatcher::new(&job.stop);
        let mut content_framing_pending = String::new();
        let mut reasoning_framing_pending = String::new();
        let mut raw_answer = String::new();
        let mut emitted_text = String::new();
        let mut reasoning = String::new();
        let mut reasoning_tokens = 0usize;
        let mut hit_stop_sequence = false;
        let mut answered = false;

        let steps = job.max_output_tokens.map(|n| n as i64).unwrap_or(-1);
        let media = MediaInput::default();

        let ran = {
            let mut handle_delta = |kind: DeltaKind, text: &str| {
                if hit_stop_sequence || text.is_empty() {
                    return;
                }
                match kind {
                    DeltaKind::Reasoning => {
                        reasoning_tokens += 1;
                        let cleaned = push_framing(&framing, &mut reasoning_framing_pending, text);
                        if !cleaned.is_empty() {
                            reasoning.push_str(&cleaned);
                            emit(StreamEvent::ReasoningDelta(cleaned));
                        }
                    }
                    DeltaKind::Content => {
                        raw_answer.push_str(text);
                        let filtered = match tool_filter.as_mut() {
                            Some(filter) => filter.push(text),
                            None => text.to_string(),
                        };
                        let cleaned =
                            push_framing(&framing, &mut content_framing_pending, &filtered);
                        let (ready, matched) = stop_matcher.push(&cleaned);
                        emit_prose(&ready, &mut answered, &mut emitted_text, emit);
                        if matched {
                            hit_stop_sequence = true;
                            cancel.store(true, Ordering::Relaxed);
                        }
                    }
                }
            };

            let mut on_chunk = |chunk: &str| {
                for delta in splitter.push(chunk) {
                    handle_delta(delta.kind, &delta.text);
                }
            };

            let ran = self
                .loaded
                .turns
                .turn(&rendered.text, &media, steps, cancel, &mut on_chunk);

            for delta in splitter.flush() {
                handle_delta(delta.kind, &delta.text);
            }
            ran.map_err(ApiError::from_engine_error)?
        };

        let reasoning_tail = flush_framing(&framing, &mut reasoning_framing_pending);
        if !reasoning_tail.is_empty() {
            reasoning.push_str(&reasoning_tail);
            emit(StreamEvent::ReasoningDelta(reasoning_tail));
        }

        if let Some(filter) = tool_filter.as_mut() {
            let tail = filter.flush();
            let cleaned = push_framing(&framing, &mut content_framing_pending, &tail);
            if !hit_stop_sequence {
                let (ready, matched) = stop_matcher.push(&cleaned);
                emit_prose(&ready, &mut answered, &mut emitted_text, emit);
                if matched {
                    hit_stop_sequence = true;
                }
            }
        }
        let framing_tail = flush_framing(&framing, &mut content_framing_pending);
        if !hit_stop_sequence {
            let (ready, matched) = stop_matcher.push(&framing_tail);
            emit_prose(&ready, &mut answered, &mut emitted_text, emit);
            if matched {
                hit_stop_sequence = true;
            } else {
                let final_tail = stop_matcher.flush();
                emit_prose(&final_tail, &mut answered, &mut emitted_text, emit);
            }
        }

        let mut tool_calls = Vec::new();
        if has_tools {
            let mut next_call_id = 1usize;
            let unframed_raw = strip_framing_tokens(&framing, &raw_answer);
            let parsed = parse_tool_calls(&unframed_raw, &mut next_call_id);
            if !parsed.calls.is_empty() {
                if let Some(filter) = tool_filter.as_mut() {
                    filter.clear_suppressed();
                }
                tool_calls = parsed.calls;
                emit(StreamEvent::ToolCalls(tool_calls.clone()));
                emitted_text = parsed.text;
            } else if let Some(filter) = tool_filter.as_mut() {
                let suppressed = filter.take_suppressed();
                if !suppressed.is_empty() && !hit_stop_sequence {
                    let cleaned = strip_framing_tokens(&framing, &suppressed);
                    emit_prose(&cleaned, &mut answered, &mut emitted_text, emit);
                }
            }
        }

        let stats = ran.result.stats;
        let cached_tokens = ran.prompt_len.saturating_sub(stats.prompt_tokens);
        let stop_reason = if !tool_calls.is_empty() {
            "tool_calls"
        } else if hit_stop_sequence {
            "stop"
        } else {
            Stop::of(&stats, ran.steps, ran.capped).label()
        };
        let prompt_secs = stats.prompt_duration.as_secs_f64();
        let gen_secs = stats.generation_duration.as_secs_f64();

        Ok(GenerateOutcome {
            model: self.model_id.clone(),
            backend: self.loaded.backend.to_string(),
            text: emitted_text,
            reasoning,
            tool_calls,
            stop_reason,
            input_tokens: ran.prompt_len,
            cached_tokens,
            output_tokens: stats.tokens_generated,
            reasoning_tokens,
            prompt_tps: rate(stats.prompt_tokens, prompt_secs),
            gen_tps: rate(stats.tokens_generated, gen_secs),
        })
    }

    fn execute_generate_batch(
        &mut self,
        initial: Vec<BatchGenerateRequest>,
        admit: &mut dyn FnMut(usize) -> Option<BatchGenerateRequest>,
    ) {
        let can_batch = match self.loaded.turns.batch_driver_mut() {
            Some(BatchDriver::Cpu(dense)) => ContinuousBatcher::supports(dense),
            #[cfg(feature = "cuda")]
            Some(BatchDriver::Cuda(dev)) => dev.supports_continuous_batch(),
            None => false,
        };
        if !can_batch {
            for req in initial {
                if req.cancel.load(Ordering::Relaxed) {
                    continue;
                }
                let cancel = &req.cancel;
                let tx = &req.tx;
                let mut emit = |event: StreamEvent| {
                    if tx.blocking_send(event).is_err() {
                        cancel.store(true, Ordering::Relaxed);
                    }
                };
                match self.execute_generate(&req.job, cancel, &mut emit) {
                    Ok(outcome) => {
                        let _ = tx.blocking_send(StreamEvent::Done(outcome));
                    }
                    Err(err) => {
                        let _ = tx.blocking_send(StreamEvent::Error(err));
                    }
                }
            }
            return;
        }

        enum BatchSeq {
            Cpu(SequenceState),
            #[cfg(feature = "cuda")]
            Cuda(mantle_cuda::DeviceSequenceState),
        }

        struct StreamAcc {
            splitter: Splitter,
            tool_filter: Option<ToolStreamFilter>,
            stop_matcher: StopMatcher,
            framing: Vec<String>,
            reasoning_framing_pending: String,
            content_framing_pending: String,
            raw_answer: String,
            emitted_text: String,
            reasoning: String,
            reasoning_tokens: usize,
            hit_stop_sequence: bool,
            answered: bool,
            has_tools: bool,
        }

        impl StreamAcc {
            fn push_chunk(
                &mut self,
                chunk: &str,
                cancel: &AtomicBool,
                emit: &mut dyn FnMut(StreamEvent),
            ) {
                let deltas: Vec<_> = self.splitter.push(chunk).into_iter().collect();
                for delta in deltas {
                    self.handle_delta(delta.kind, &delta.text, cancel, emit);
                }
            }

            fn handle_delta(
                &mut self,
                kind: DeltaKind,
                text: &str,
                cancel: &AtomicBool,
                emit: &mut dyn FnMut(StreamEvent),
            ) {
                if self.hit_stop_sequence || text.is_empty() {
                    return;
                }
                match kind {
                    DeltaKind::Reasoning => {
                        self.reasoning_tokens += 1;
                        let cleaned =
                            push_framing(&self.framing, &mut self.reasoning_framing_pending, text);
                        if !cleaned.is_empty() {
                            self.reasoning.push_str(&cleaned);
                            emit(StreamEvent::ReasoningDelta(cleaned));
                        }
                    }
                    DeltaKind::Content => {
                        self.raw_answer.push_str(text);
                        let filtered = match self.tool_filter.as_mut() {
                            Some(filter) => filter.push(text),
                            None => text.to_string(),
                        };
                        let cleaned = push_framing(
                            &self.framing,
                            &mut self.content_framing_pending,
                            &filtered,
                        );
                        let (ready, matched) = self.stop_matcher.push(&cleaned);
                        emit_prose(&ready, &mut self.answered, &mut self.emitted_text, emit);
                        if matched {
                            self.hit_stop_sequence = true;
                            cancel.store(true, Ordering::Relaxed);
                        }
                    }
                }
            }

            #[allow(clippy::too_many_arguments)]
            fn finish(
                mut self,
                model_id: &str,
                backend: &str,
                prompt_len: usize,
                generated: usize,
                prompt_dur: Duration,
                gen_dur: Duration,
                stop_reason: &'static str,
                cancel: &AtomicBool,
                emit: &mut dyn FnMut(StreamEvent),
            ) -> GenerateOutcome {
                let flushed: Vec<_> = self.splitter.flush().into_iter().collect();
                for delta in flushed {
                    self.handle_delta(delta.kind, &delta.text, cancel, emit);
                }
                let reasoning_tail =
                    flush_framing(&self.framing, &mut self.reasoning_framing_pending);
                if !reasoning_tail.is_empty() {
                    self.reasoning.push_str(&reasoning_tail);
                    emit(StreamEvent::ReasoningDelta(reasoning_tail));
                }
                if let Some(filter) = self.tool_filter.as_mut() {
                    let tail = filter.flush();
                    let cleaned =
                        push_framing(&self.framing, &mut self.content_framing_pending, &tail);
                    if !self.hit_stop_sequence {
                        let (ready, matched) = self.stop_matcher.push(&cleaned);
                        emit_prose(&ready, &mut self.answered, &mut self.emitted_text, emit);
                        if matched {
                            self.hit_stop_sequence = true;
                        }
                    }
                }
                let framing_tail = flush_framing(&self.framing, &mut self.content_framing_pending);
                if !self.hit_stop_sequence {
                    let (ready, matched) = self.stop_matcher.push(&framing_tail);
                    emit_prose(&ready, &mut self.answered, &mut self.emitted_text, emit);
                    if matched {
                        self.hit_stop_sequence = true;
                    } else {
                        let final_tail = self.stop_matcher.flush();
                        emit_prose(
                            &final_tail,
                            &mut self.answered,
                            &mut self.emitted_text,
                            emit,
                        );
                    }
                }
                let mut tool_calls = Vec::new();
                if self.has_tools {
                    let mut next_call_id = 1usize;
                    let unframed_raw = strip_framing_tokens(&self.framing, &self.raw_answer);
                    let parsed = parse_tool_calls(&unframed_raw, &mut next_call_id);
                    if !parsed.calls.is_empty() {
                        if let Some(filter) = self.tool_filter.as_mut() {
                            filter.clear_suppressed();
                        }
                        tool_calls = parsed.calls;
                        emit(StreamEvent::ToolCalls(tool_calls.clone()));
                        self.emitted_text = parsed.text;
                    } else if let Some(filter) = self.tool_filter.as_mut() {
                        let suppressed = filter.take_suppressed();
                        if !suppressed.is_empty() && !self.hit_stop_sequence {
                            let cleaned = strip_framing_tokens(&self.framing, &suppressed);
                            emit_prose(&cleaned, &mut self.answered, &mut self.emitted_text, emit);
                        }
                    }
                }
                let final_reason = if !tool_calls.is_empty() {
                    "tool_calls"
                } else if self.hit_stop_sequence {
                    "stop"
                } else {
                    stop_reason
                };
                GenerateOutcome {
                    model: model_id.to_string(),
                    backend: backend.to_string(),
                    text: self.emitted_text,
                    reasoning: self.reasoning,
                    tool_calls,
                    stop_reason: final_reason,
                    input_tokens: prompt_len,
                    cached_tokens: 0,
                    output_tokens: generated,
                    reasoning_tokens: self.reasoning_tokens,
                    prompt_tps: rate(prompt_len, prompt_dur.as_secs_f64()),
                    gen_tps: rate(generated, gen_dur.as_secs_f64()),
                }
            }
        }

        struct ActiveSeq {
            req: BatchGenerateRequest,
            seq: BatchSeq,
            sampler: Sampler,
            context: Vec<i32>,
            next_tok: i32,
            limit: usize,
            capped: bool,
            prompt_len: usize,
            prompt_dur: Duration,
            gen_start: Instant,
            generated: usize,
            acc: StreamAcc,
        }

        let stop_ids = self.loaded.stop_tokens.clone();
        let codec = crate::TokenizerDecoder(Arc::clone(&self.loaded.tokenizer));
        let max_batch = match self.loaded.turns.batch_driver_mut() {
            Some(BatchDriver::Cpu(m)) => m.max_batch().min(16),
            #[cfg(feature = "cuda")]
            Some(BatchDriver::Cuda(_)) => 16,
            None => 1,
        };

        let admit_one = |loaded: &mut Loaded,
                         req: BatchGenerateRequest|
         -> Result<ActiveSeq, (tokio_mpsc::Sender<StreamEvent>, ApiError)> {
            let fallback = req
                .job
                .messages
                .iter()
                .rev()
                .find(|m| m.role.eq_ignore_ascii_case("user"))
                .and_then(|m| m.text())
                .unwrap_or("");
            let rendered = match render_messages_prompt(
                &req.job.messages,
                &req.job.tools,
                fallback,
                &loaded.tokenizer,
                &loaded.tok_cfg,
                &loaded.hf_cfg,
                &loaded.arch,
                None,
                req.job.reasoning_effort.as_deref(),
                req.job.disable_thinking,
            ) {
                Ok(r) => r,
                Err(err) => {
                    return Err((req.tx, ApiError::internal(format!("render prompt: {err}"))));
                }
            };
            let ids: Vec<i32> = match loaded.tokenizer.encode(&rendered.text) {
                Ok(v) => v.into_iter().map(|id| id as i32).collect(),
                Err(err) => {
                    return Err((req.tx, ApiError::from_engine_error(err.to_string())));
                }
            };
            let limit_ctx = loaded.turns.context_limit();
            let prompt_len = ids.len();
            if limit_ctx > 0 && prompt_len >= limit_ctx {
                return Err((
                    req.tx,
                    ApiError::from_engine_error(format!(
                        "context full: the conversation is {prompt_len} tokens and the limit is {limit_ctx}"
                    )),
                ));
            }
            let room = if limit_ctx > 0 {
                limit_ctx - prompt_len
            } else {
                1_000_000
            };
            let req_steps = req.job.max_output_tokens.unwrap_or(1_000_000);
            let (limit, capped) = if req_steps > room {
                (room, true)
            } else {
                (req_steps, false)
            };

            let prompt_start = Instant::now();
            let (seq, mut logits) = match loaded.turns.batch_driver_mut() {
                Some(BatchDriver::Cpu(dense)) => {
                    let mut seq = SequenceState::new(dense);
                    match ContinuousBatcher::prefill_on(dense, &mut seq, &ids) {
                        Ok(l) => (BatchSeq::Cpu(seq), l),
                        Err(err) => {
                            return Err((req.tx, ApiError::from_engine_error(err.to_string())));
                        }
                    }
                }
                #[cfg(feature = "cuda")]
                Some(BatchDriver::Cuda(dev)) => {
                    let mut seq = match mantle_cuda::DeviceSequenceState::new(dev) {
                        Ok(s) => s,
                        Err(err) => {
                            return Err((req.tx, ApiError::from_engine_error(err.to_string())));
                        }
                    };
                    let u32_ids: Vec<u32> = ids.iter().map(|&t| t as u32).collect();
                    match dev.prefill_sequence(&mut seq, &u32_ids) {
                        Ok(l) => (BatchSeq::Cuda(seq), l),
                        Err(err) => {
                            return Err((req.tx, ApiError::from_engine_error(err.to_string())));
                        }
                    }
                }
                None => {
                    return Err((req.tx, ApiError::internal("batch driver unavailable")));
                }
            };
            let prompt_dur = prompt_start.elapsed();

            let default_seed = crate::random_seed();
            let mut sampler = Sampler::new(build_sampler_config(
                req.job.sampling,
                &loaded.gen_defaults,
                default_seed,
            ));
            let next_tok = sampler.sample(&mut logits, &ids, &stop_ids) as i32;

            let tags = match (
                &rendered.display.thinking_open,
                &rendered.display.thinking_close,
            ) {
                (Some(open), Some(close)) => ThinkTags::new(open.clone(), close.clone()),
                _ => ThinkTags::for_arch(&loaded.arch),
            };
            let mut splitter = Splitter::with_tags(tags.clone());
            if prompt_starts_inside_thinking(&rendered.text, &tags) {
                splitter.start_inside_thinking();
            }
            if req.job.reasoning_budget >= 0 {
                splitter.set_reasoning_budget(req.job.reasoning_budget);
            }
            let has_tools = !req.job.tools.is_empty();
            let acc = StreamAcc {
                splitter,
                tool_filter: has_tools.then(ToolStreamFilter::new),
                stop_matcher: StopMatcher::new(&req.job.stop),
                framing: rendered.display.framing,
                reasoning_framing_pending: String::new(),
                content_framing_pending: String::new(),
                raw_answer: String::new(),
                emitted_text: String::new(),
                reasoning: String::new(),
                reasoning_tokens: 0,
                hit_stop_sequence: false,
                answered: false,
                has_tools,
            };
            Ok(ActiveSeq {
                req,
                seq,
                sampler,
                context: ids,
                next_tok,
                limit,
                capped,
                prompt_len,
                prompt_dur,
                gen_start: Instant::now(),
                generated: 0,
                acc,
            })
        };

        let mut active: Vec<ActiveSeq> = Vec::with_capacity(initial.len());
        for req in initial {
            if req.cancel.load(Ordering::Relaxed) {
                continue;
            }
            match admit_one(&mut self.loaded, req) {
                Ok(s) => active.push(s),
                Err((tx, err)) => {
                    let _ = tx.blocking_send(StreamEvent::Error(err));
                }
            }
        }

        while !active.is_empty() {
            let mut idx = 0;
            while idx < active.len() {
                let s = &active[idx];
                let reason = if s.req.cancel.load(Ordering::Relaxed) {
                    Some("cancelled")
                } else if s.generated >= s.limit {
                    Some(if s.capped { "context" } else { "length" })
                } else if stop_ids.contains(&s.next_tok) || s.acc.hit_stop_sequence {
                    Some("eos")
                } else {
                    None
                };
                if let Some(reason) = reason {
                    let s = active.swap_remove(idx);
                    let tx = s.req.tx.clone();
                    let mut emit = |event: StreamEvent| {
                        let _ = tx.blocking_send(event);
                    };
                    let outcome = s.acc.finish(
                        &self.model_id,
                        self.loaded.backend,
                        s.prompt_len,
                        s.generated,
                        s.prompt_dur,
                        s.gen_start.elapsed(),
                        reason,
                        &s.req.cancel,
                        &mut emit,
                    );
                    let _ = tx.blocking_send(StreamEvent::Done(outcome));
                } else {
                    idx += 1;
                }
            }
            if active.is_empty() {
                break;
            }

            while active.len() < max_batch {
                let Some(req) = admit(max_batch - active.len()) else {
                    break;
                };
                if req.cancel.load(Ordering::Relaxed) {
                    continue;
                }
                match admit_one(&mut self.loaded, req) {
                    Ok(s) => active.push(s),
                    Err((tx, err)) => {
                        let _ = tx.blocking_send(StreamEvent::Error(err));
                    }
                }
            }

            let mut step_toks = Vec::with_capacity(active.len());
            for s in &mut active {
                let tok = s.next_tok;
                s.context.push(tok);
                s.generated += 1;
                step_toks.push(tok);
                if let Ok(chunk) = codec.decode(&[tok])
                    && !chunk.is_empty()
                {
                    let tx = &s.req.tx;
                    let cancel = &s.req.cancel;
                    let mut emit = |event: StreamEvent| {
                        if tx.blocking_send(event).is_err() {
                            cancel.store(true, Ordering::Relaxed);
                        }
                    };
                    s.acc.push_chunk(&chunk, cancel, &mut emit);
                }
            }

            let logits_res = match self.loaded.turns.batch_driver_mut() {
                Some(BatchDriver::Cpu(dense)) => {
                    let mut seq_refs: Vec<&mut SequenceState> = active
                        .iter_mut()
                        .map(|s| match &mut s.seq {
                            BatchSeq::Cpu(seq) => seq,
                            #[cfg(feature = "cuda")]
                            BatchSeq::Cuda(_) => unreachable!(),
                        })
                        .collect();
                    ContinuousBatcher::step_on(dense, &mut seq_refs, &step_toks)
                        .map_err(|e| e.to_string())
                }
                #[cfg(feature = "cuda")]
                Some(BatchDriver::Cuda(dev)) => {
                    let mut seq_refs: Vec<&mut mantle_cuda::DeviceSequenceState> = active
                        .iter_mut()
                        .map(|s| match &mut s.seq {
                            BatchSeq::Cuda(seq) => seq,
                            BatchSeq::Cpu(_) => unreachable!(),
                        })
                        .collect();
                    let u32_toks: Vec<u32> = step_toks.iter().map(|&t| t as u32).collect();
                    dev.step_batch(&mut seq_refs, &u32_toks)
                        .map_err(|e| e.to_string())
                }
                None => Err("batch driver unavailable".to_string()),
            };

            let mut logits_batch = match logits_res {
                Ok(b) => b,
                Err(err) => {
                    let msg = ApiError::from_engine_error(err);
                    for s in active.drain(..) {
                        let _ = s.req.tx.blocking_send(StreamEvent::Error(msg.clone()));
                    }
                    break;
                }
            };

            for (s, logits) in active.iter_mut().zip(logits_batch.iter_mut()) {
                s.next_tok = s.sampler.sample(logits, &s.context, &stop_ids) as i32;
            }
        }
    }

    fn execute_decide(&mut self, job: &DecideJob) -> Result<DecideOutcome, ApiError> {
        let started = Instant::now();
        let mut results = Vec::with_capacity(job.items.len());
        let mut total_input_tokens = 0usize;
        let mut total_prefilled_tokens = 0usize;

        for item in &job.items {
            let (group_index, candidate_ids) =
                resolve_candidate_tokens(&self.loaded.tokenizer, &item.candidate_groups)?;
            let fallback = item
                .messages
                .iter()
                .rev()
                .find(|m| m.role.eq_ignore_ascii_case("user"))
                .and_then(|m| m.text())
                .unwrap_or("");
            let rendered = render_messages_prompt(
                &item.messages,
                &[],
                fallback,
                &self.loaded.tokenizer,
                &self.loaded.tok_cfg,
                &self.loaded.hf_cfg,
                &self.loaded.arch,
                None,
                None,
                true,
            )
            .map_err(|err| ApiError::internal(format!("render decision prompt: {err}")))?;
            let token_ids: Vec<i32> = self
                .loaded
                .tokenizer
                .encode(&rendered.text)
                .map_err(|err| ApiError::internal(format!("encode decision prompt: {err}")))?
                .into_iter()
                .map(|id| id as i32)
                .collect();
            let input_tokens = token_ids.len();
            let (logits, prefilled_tokens) = self
                .loaded
                .turns
                .prefill_logits(&token_ids)
                .map_err(ApiError::from_engine_error)?;

            let mut candidate_logits = Vec::with_capacity(candidate_ids.len());
            for id in candidate_ids {
                let logit = logits.get(id).copied().ok_or_else(|| {
                    ApiError::internal(format!(
                        "candidate token id {id} exceeds logits length {}",
                        logits.len()
                    ))
                })?;
                candidate_logits.push(logit);
            }

            total_input_tokens += input_tokens;
            total_prefilled_tokens += prefilled_tokens;
            results.push(DecideItemResult {
                group_index,
                candidate_logits,
                input_tokens,
                prefilled_tokens,
            });
        }

        Ok(DecideOutcome {
            model: self.model_id.clone(),
            backend: self.loaded.backend.to_string(),
            slot: "main",
            items: results,
            total_input_tokens,
            cached_tokens: total_input_tokens.saturating_sub(total_prefilled_tokens),
            latency_ms: started.elapsed().as_secs_f64() * 1000.0,
        })
    }
}

fn rate(tokens: usize, secs: f64) -> f64 {
    if secs > 0.0 {
        tokens as f64 / secs
    } else {
        0.0
    }
}

fn emit_prose(
    text: &str,
    answered: &mut bool,
    emitted_text: &mut String,
    emit: &mut dyn FnMut(StreamEvent),
) {
    let slice = if *answered {
        text
    } else {
        text.trim_start_matches(['\n', '\r'])
    };
    if slice.is_empty() {
        return;
    }
    *answered = true;
    emitted_text.push_str(slice);
    emit(StreamEvent::TextDelta(slice.to_string()));
}

/// Validates candidate option labels against the active tokenizer, selecting
/// the first group where every candidate maps to exactly one vocabulary token.
fn resolve_candidate_tokens(
    tokenizer: &mantle_tokenizer::Tokenizer,
    groups: &[Vec<String>],
) -> Result<(usize, Vec<usize>), ApiError> {
    if groups.is_empty() {
        return Err(ApiError::invalid_request(
            "invalid_candidates",
            "decision item has no candidate options",
        ));
    }
    for (group_index, group) in groups.iter().enumerate() {
        if group.is_empty() {
            continue;
        }
        let mut ids = Vec::with_capacity(group.len());
        let mut ok = true;
        for label in group {
            match tokenizer.encode_raw(label) {
                Ok(encoded) if encoded.len() == 1 => ids.push(encoded[0] as usize),
                _ => {
                    ok = false;
                    break;
                }
            }
        }
        if ok {
            return Ok((group_index, ids));
        }
    }
    Err(ApiError::invalid_request(
        "invalid_candidates",
        "no candidate label group encodes to single vocabulary tokens for this model",
    ))
}

/// Rolling buffer that strips user-supplied stop sequences from streamed text.
struct StopMatcher {
    stops: Vec<String>,
    max_len: usize,
    pending: String,
}

impl StopMatcher {
    fn new(stops: &[String]) -> Self {
        let filtered: Vec<String> = stops.iter().filter(|s| !s.is_empty()).cloned().collect();
        let max_len = filtered.iter().map(String::len).max().unwrap_or(0);
        Self {
            stops: filtered,
            max_len,
            pending: String::new(),
        }
    }

    fn push(&mut self, chunk: &str) -> (String, bool) {
        if self.stops.is_empty() {
            return (chunk.to_string(), false);
        }
        if !chunk.is_empty() {
            self.pending.push_str(chunk);
        }
        let earliest = self
            .stops
            .iter()
            .filter_map(|stop| self.pending.find(stop.as_str()))
            .min();
        if let Some(pos) = earliest {
            let out = self.pending[..pos].to_string();
            self.pending.clear();
            return (out, true);
        }
        let hold = self.max_len.saturating_sub(1);
        if self.pending.len() <= hold {
            return (String::new(), false);
        }
        let mut emit_len = self.pending.len() - hold;
        while emit_len > 0 && !self.pending.is_char_boundary(emit_len) {
            emit_len -= 1;
        }
        let out = self.pending[..emit_len].to_string();
        self.pending.drain(..emit_len);
        (out, false)
    }

    fn flush(&mut self) -> String {
        std::mem::take(&mut self.pending)
    }
}

/// Configuration for [`SlotPool::start`].
#[derive(Clone, Debug)]
pub(crate) struct SlotPoolConfig {
    pub main_opts: ServeLoadOpts,
    pub preload_model: Option<ResolvedModel>,
    pub decide_opts: Option<ServeLoadOpts>,
    pub decide_model: Option<ResolvedModel>,
    pub idle_unload: Option<Duration>,
    pub queue_limit: usize,
}

enum WorkerCommand {
    Generate {
        target: ResolvedModel,
        job: GenerateJob,
        cancel: Arc<AtomicBool>,
        tx: tokio_mpsc::Sender<StreamEvent>,
    },
    Decide {
        target: ResolvedModel,
        job: DecideJob,
        reply: oneshot::Sender<Result<DecideOutcome, ApiError>>,
    },
}

/// Coordinates the Main Slot and optional pinned Decide Slot worker threads.
pub(crate) struct SlotPool {
    catalog: Arc<ModelCatalog>,
    status: Arc<RwLock<SlotStatusSnapshot>>,
    main_tx: Mutex<Option<SyncSender<WorkerCommand>>>,
    decide_tx: Mutex<Option<SyncSender<WorkerCommand>>>,
    decide_model: Option<ResolvedModel>,
    workers: Mutex<Vec<JoinHandle<()>>>,
}

impl SlotPool {
    /// Starts the Decide Slot (if configured) first, then the Main Slot,
    /// ensuring pinned Decide VRAM is allocated before any Main Slot preload.
    pub(crate) fn start(
        config: SlotPoolConfig,
        catalog: Arc<ModelCatalog>,
        loader: Arc<dyn SlotLoader>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let queue_limit = config.queue_limit.max(1);
        let status = Arc::new(RwLock::new(SlotStatusSnapshot::default()));
        let mut workers = Vec::new();

        let (decide_tx, decide_model) = match (config.decide_model, config.decide_opts) {
            (Some(target), Some(opts)) => {
                let (tx, rx) = mpsc::sync_channel::<WorkerCommand>(queue_limit);
                let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<(), ApiError>>(1);
                let status_clone = Arc::clone(&status);
                let loader_clone = Arc::clone(&loader);
                let target_clone = target.clone();
                let handle = std::thread::Builder::new()
                    .name("mantle-decide-slot".to_string())
                    .spawn(move || {
                        run_decide_worker(
                            target_clone,
                            opts,
                            loader_clone,
                            status_clone,
                            rx,
                            ready_tx,
                        );
                    })?;
                match ready_rx.recv() {
                    Ok(Ok(())) => {}
                    Ok(Err(err)) => {
                        drop(tx);
                        let _ = handle.join();
                        return Err(Box::new(err));
                    }
                    Err(_) => {
                        let _ = handle.join();
                        return Err("decide slot worker exited during startup".into());
                    }
                }
                workers.push(handle);
                (Some(tx), Some(target))
            }
            _ => (None, None),
        };

        let (main_tx, main_rx) = mpsc::sync_channel::<WorkerCommand>(queue_limit);
        let (main_ready_tx, main_ready_rx) = mpsc::sync_channel::<Result<(), ApiError>>(1);
        let main_status = Arc::clone(&status);
        let main_loader = Arc::clone(&loader);
        let main_opts = config.main_opts;
        let preload = config.preload_model;
        let idle_unload = config.idle_unload;
        let main_handle = std::thread::Builder::new()
            .name("mantle-main-slot".to_string())
            .spawn(move || {
                run_main_worker(
                    main_opts,
                    preload,
                    idle_unload,
                    main_loader,
                    main_status,
                    main_rx,
                    main_ready_tx,
                );
            })?;
        match main_ready_rx.recv() {
            Ok(Ok(())) => {}
            Ok(Err(err)) => {
                drop(main_tx);
                let _ = main_handle.join();
                if let Some(dtx) = decide_tx {
                    drop(dtx);
                }
                for h in workers {
                    let _ = h.join();
                }
                return Err(Box::new(err));
            }
            Err(_) => {
                let _ = main_handle.join();
                return Err("main slot worker exited during startup".into());
            }
        }
        workers.push(main_handle);

        Ok(Self {
            catalog,
            status,
            main_tx: Mutex::new(Some(main_tx)),
            decide_tx: Mutex::new(decide_tx),
            decide_model,
            workers: Mutex::new(workers),
        })
    }

    pub(crate) fn snapshot(&self) -> SlotStatusSnapshot {
        self.status
            .read()
            .map(|guard| guard.clone())
            .unwrap_or_default()
    }

    /// Submits a generation job to the Main Slot and returns a cancellable
    /// event stream. Dropping the stream cancels generation immediately.
    pub(crate) fn generate(&self, job: GenerateJob) -> Result<EventStream, ApiError> {
        let target = self.resolve_main_target(job.model.as_deref())?;
        let model_id = target.id.clone();
        let cancel = Arc::new(AtomicBool::new(false));
        let (event_tx, event_rx) = tokio_mpsc::channel::<StreamEvent>(64);
        let cmd = WorkerCommand::Generate {
            target,
            job,
            cancel: Arc::clone(&cancel),
            tx: event_tx,
        };
        send_bounded(&self.main_tx, cmd, "main")?;
        Ok(EventStream::new(model_id, event_rx, CancelOnDrop(cancel)))
    }

    /// Submits a single-prefill decision job, routing to the pinned Decide
    /// Slot when available and matching, otherwise falling back to the Main
    /// Slot.
    pub(crate) async fn decide(&self, job: DecideJob) -> Result<DecideOutcome, ApiError> {
        let normalized = job
            .model
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let use_decide_slot = match (&self.decide_model, normalized) {
            (Some(_), None) => true,
            (Some(pinned), Some(requested)) => {
                let stripped = requested
                    .len()
                    .checked_sub(4)
                    .filter(|&cut| requested[cut..].eq_ignore_ascii_case(".mcf"))
                    .map(|cut| &requested[..cut])
                    .unwrap_or(requested);
                requested.eq_ignore_ascii_case("default")
                    || stripped.eq_ignore_ascii_case(&pinned.id)
            }
            (None, _) => false,
        };

        let (reply_tx, reply_rx) = oneshot::channel();
        if use_decide_slot {
            let target = self
                .decide_model
                .clone()
                .expect("decide_model present when use_decide_slot is true");
            let cmd = WorkerCommand::Decide {
                target,
                job,
                reply: reply_tx,
            };
            send_bounded(&self.decide_tx, cmd, "decide")?;
        } else {
            let main_req = normalized.filter(|s| !s.eq_ignore_ascii_case("default"));
            let target = self.resolve_main_target(main_req)?;
            let cmd = WorkerCommand::Decide {
                target,
                job,
                reply: reply_tx,
            };
            send_bounded(&self.main_tx, cmd, "main")?;
        }

        reply_rx.await.map_err(|_| {
            ApiError::service_unavailable("slot_unavailable", "worker terminated before replying")
        })?
    }

    /// Closes worker channels and joins all worker threads cleanly.
    pub(crate) fn shutdown(&self) {
        if let Ok(mut guard) = self.main_tx.lock() {
            *guard = None;
        }
        if let Ok(mut guard) = self.decide_tx.lock() {
            *guard = None;
        }
        if let Ok(mut guard) = self.workers.lock() {
            for handle in guard.drain(..) {
                let _ = handle.join();
            }
        }
    }

    fn resolve_main_target(&self, requested: Option<&str>) -> Result<ResolvedModel, ApiError> {
        match requested {
            Some(name) => self.catalog.resolve(name),
            None => {
                let active_id = self.snapshot().main.model.ok_or_else(|| {
                    ApiError::invalid_request(
                        "model_required",
                        "model must be specified when no model is loaded in the main slot",
                    )
                })?;
                self.catalog.resolve(&active_id)
            }
        }
    }
}

impl Drop for SlotPool {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn send_bounded(
    slot_tx: &Mutex<Option<SyncSender<WorkerCommand>>>,
    cmd: WorkerCommand,
    slot_name: &str,
) -> Result<(), ApiError> {
    let guard = slot_tx
        .lock()
        .map_err(|_| ApiError::internal("slot sender lock poisoned"))?;
    let Some(tx) = guard.as_ref() else {
        return Err(ApiError::service_unavailable(
            "slot_unavailable",
            format!("{slot_name} slot is shutting down"),
        ));
    };
    match tx.try_send(cmd) {
        Ok(()) => Ok(()),
        Err(TrySendError::Full(_)) => Err(ApiError::rate_limited(format!(
            "{slot_name} slot queue is full; retry shortly"
        ))),
        Err(TrySendError::Disconnected(_)) => Err(ApiError::service_unavailable(
            "slot_unavailable",
            format!("{slot_name} slot worker is not running"),
        )),
    }
}

fn slot_info_for(session: Option<&dyn SlotSession>) -> SlotInfo {
    match session {
        Some(s) => SlotInfo {
            model: Some(s.model_id().to_string()),
            backend: Some(s.backend_name().to_string()),
            context_limit: Some(s.context_limit()),
        },
        None => SlotInfo::default(),
    }
}

fn set_main_status(status: &RwLock<SlotStatusSnapshot>, session: Option<&dyn SlotSession>) {
    if let Ok(mut guard) = status.write() {
        guard.main = slot_info_for(session);
    }
}

fn set_decide_status(status: &RwLock<SlotStatusSnapshot>, session: Option<&dyn SlotSession>) {
    if let Ok(mut guard) = status.write() {
        guard.decide = session.map(|s| slot_info_for(Some(s)));
    }
}

fn run_decide_worker(
    target: ResolvedModel,
    opts: ServeLoadOpts,
    loader: Arc<dyn SlotLoader>,
    status: Arc<RwLock<SlotStatusSnapshot>>,
    rx: mpsc::Receiver<WorkerCommand>,
    ready_tx: SyncSender<Result<(), ApiError>>,
) {
    let mut session = match loader.load(&target.id, &target.path, &opts) {
        Ok(session) => {
            set_decide_status(&status, Some(session.as_ref()));
            let _ = ready_tx.send(Ok(()));
            session
        }
        Err(err) => {
            let _ = ready_tx.send(Err(err));
            return;
        }
    };

    while let Ok(cmd) = rx.recv() {
        if let WorkerCommand::Decide { job, reply, .. } = cmd {
            let outcome = session.execute_decide(&job).map(|mut out| {
                out.slot = "decide";
                out
            });
            let _ = reply.send(outcome);
        }
    }

    drop(session);
    set_decide_status(&status, None);
}

fn run_main_worker(
    opts: ServeLoadOpts,
    preload: Option<ResolvedModel>,
    idle_unload: Option<Duration>,
    loader: Arc<dyn SlotLoader>,
    status: Arc<RwLock<SlotStatusSnapshot>>,
    rx: mpsc::Receiver<WorkerCommand>,
    ready_tx: SyncSender<Result<(), ApiError>>,
) {
    let mut active: Option<Box<dyn SlotSession>> = None;
    if let Some(target) = preload {
        match loader.load(&target.id, &target.path, &opts) {
            Ok(session) => {
                set_main_status(&status, Some(session.as_ref()));
                active = Some(session);
                let _ = ready_tx.send(Ok(()));
            }
            Err(err) => {
                let _ = ready_tx.send(Err(err));
                return;
            }
        }
    } else {
        let _ = ready_tx.send(Ok(()));
    }

    let mut pending: VecDeque<WorkerCommand> = VecDeque::new();

    loop {
        let cmd = if let Some(cmd) = pending.pop_front() {
            cmd
        } else {
            match (idle_unload, active.is_some()) {
                (Some(timeout), true) => match rx.recv_timeout(timeout) {
                    Ok(cmd) => cmd,
                    Err(RecvTimeoutError::Timeout) => {
                        active = None;
                        set_main_status(&status, None);
                        continue;
                    }
                    Err(RecvTimeoutError::Disconnected) => break,
                },
                _ => match rx.recv() {
                    Ok(cmd) => cmd,
                    Err(_) => break,
                },
            }
        };

        match cmd {
            WorkerCommand::Generate {
                target,
                job,
                cancel,
                tx,
            } => {
                if cancel.load(Ordering::Relaxed) {
                    continue;
                }
                if let Err(err) = ensure_loaded(&mut active, &target, &opts, &loader, &status) {
                    let _ = tx.blocking_send(StreamEvent::Error(err));
                    continue;
                }
                let session = active.as_deref_mut().expect("active session loaded");
                if session.supports_continuous_batch() {
                    let target_id = target.id;
                    let mut initial = vec![BatchGenerateRequest { job, cancel, tx }];
                    while initial.len() < 16 {
                        match rx.try_recv() {
                            Ok(WorkerCommand::Generate {
                                target: next_target,
                                job: next_job,
                                cancel: next_cancel,
                                tx: next_tx,
                            }) if next_target.id == target_id => {
                                initial.push(BatchGenerateRequest {
                                    job: next_job,
                                    cancel: next_cancel,
                                    tx: next_tx,
                                });
                            }
                            Ok(other) => {
                                pending.push_back(other);
                                break;
                            }
                            Err(_) => break,
                        }
                    }
                    let mut admit = |_room: usize| -> Option<BatchGenerateRequest> {
                        if !pending.is_empty() {
                            return None;
                        }
                        match rx.try_recv() {
                            Ok(WorkerCommand::Generate {
                                target: next_target,
                                job: next_job,
                                cancel: next_cancel,
                                tx: next_tx,
                            }) if next_target.id == target_id => Some(BatchGenerateRequest {
                                job: next_job,
                                cancel: next_cancel,
                                tx: next_tx,
                            }),
                            Ok(other) => {
                                pending.push_back(other);
                                None
                            }
                            Err(_) => None,
                        }
                    };
                    session.execute_generate_batch(initial, &mut admit);
                } else {
                    let mut emit = |event: StreamEvent| {
                        if tx.blocking_send(event).is_err() {
                            cancel.store(true, Ordering::Relaxed);
                        }
                    };
                    match session.execute_generate(&job, &cancel, &mut emit) {
                        Ok(outcome) => {
                            let _ = tx.blocking_send(StreamEvent::Done(outcome));
                        }
                        Err(err) => {
                            let _ = tx.blocking_send(StreamEvent::Error(err));
                        }
                    }
                }
            }
            WorkerCommand::Decide { target, job, reply } => {
                if let Err(err) = ensure_loaded(&mut active, &target, &opts, &loader, &status) {
                    let _ = reply.send(Err(err));
                    continue;
                }
                let session = active.as_deref_mut().expect("active session loaded");
                let outcome = session.execute_decide(&job).map(|mut out| {
                    out.slot = "main";
                    out
                });
                let _ = reply.send(outcome);
            }
        }
    }

    active = None;
    let _ = active;
    set_main_status(&status, None);
}

/// Ensures `target` is loaded in `active`, strictly dropping any previous
/// resident model BEFORE loading the replacement so peak VRAM stays bounded.
fn ensure_loaded(
    active: &mut Option<Box<dyn SlotSession>>,
    target: &ResolvedModel,
    opts: &ServeLoadOpts,
    loader: &Arc<dyn SlotLoader>,
    status: &RwLock<SlotStatusSnapshot>,
) -> Result<(), ApiError> {
    let already_loaded = active
        .as_ref()
        .is_some_and(|session| session.model_id().eq_ignore_ascii_case(&target.id));
    if already_loaded {
        return Ok(());
    }
    // Strict unload-before-load: release the old model's GPU/RAM buffers first.
    *active = None;
    set_main_status(status, None);

    let loaded = loader.load(&target.id, &target.path, opts)?;
    set_main_status(status, Some(loaded.as_ref()));
    *active = Some(loaded);
    Ok(())
}

/// Resolves a startup CLI model flag (`--model` or `--decide-model`) to a path
/// without prompting interactively.
pub(crate) fn resolve_startup_path(
    name: &str,
    models_dir: Option<PathBuf>,
) -> Result<PathBuf, Box<dyn std::error::Error>> {
    let lookup = crate::paths::Lookup {
        name: Some(name),
        dir: models_dir,
        default_model: None,
        allow_all: false,
        context: 0,
    };
    let mut paths = crate::paths::resolve_models(&lookup, None)?;
    Ok(paths.remove(0))
}

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::Barrier;

    use axum::http::StatusCode;

    use super::*;

    /// Recorded lifecycle event from [`MockLoader`] / [`MockSession`].
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) enum LifecycleEvent {
        Load(String),
        Drop(String),
    }

    /// Scriptable mock behavior for HTTP endpoint tests.
    #[derive(Clone, Debug)]
    pub(crate) struct MockProfile {
        pub reasoning_chunks: Vec<String>,
        pub text_chunks: Vec<String>,
        pub tool_calls: Vec<ToolCall>,
        pub stop_reason: &'static str,
        pub decide_logits: Vec<Vec<f32>>,
    }

    impl Default for MockProfile {
        fn default() -> Self {
            Self {
                reasoning_chunks: vec!["thinking".to_string()],
                text_chunks: vec!["hello".to_string()],
                tool_calls: Vec::new(),
                stop_reason: "eos",
                decide_logits: Vec::new(),
            }
        }
    }

    struct MockSession {
        id: String,
        events: Arc<Mutex<Vec<LifecycleEvent>>>,
        gate: Option<Arc<Barrier>>,
        saw_cancel: Arc<AtomicBool>,
        profile: Arc<Mutex<MockProfile>>,
        recorded_jobs: Arc<Mutex<Vec<GenerateJob>>>,
        recorded_decides: Arc<Mutex<Vec<DecideJob>>>,
        last_prompt_tokens: Vec<String>,
    }

    impl Drop for MockSession {
        fn drop(&mut self) {
            self.events
                .lock()
                .unwrap()
                .push(LifecycleEvent::Drop(self.id.clone()));
        }
    }

    impl SlotSession for MockSession {
        fn model_id(&self) -> &str {
            &self.id
        }

        fn backend_name(&self) -> &'static str {
            "mock"
        }

        fn context_limit(&self) -> usize {
            2048
        }

        fn execute_generate(
            &mut self,
            job: &GenerateJob,
            cancel: &AtomicBool,
            emit: &mut dyn FnMut(StreamEvent),
        ) -> Result<GenerateOutcome, ApiError> {
            self.recorded_jobs.lock().unwrap().push(job.clone());
            let profile = self.profile.lock().unwrap().clone();

            // Simulate KV prefix matching across turns using per-message signatures.
            let prompt_sig: Vec<String> = job
                .messages
                .iter()
                .map(|m| {
                    format!(
                        "{}:{}:{}:{}",
                        m.role,
                        m.text().unwrap_or(""),
                        m.reasoning_content.as_deref().unwrap_or(""),
                        m.tool_calls.len()
                    )
                })
                .collect();
            let common_msgs = self
                .last_prompt_tokens
                .iter()
                .zip(&prompt_sig)
                .take_while(|(a, b)| a == b)
                .count();
            let input_tokens = (prompt_sig.len().max(1)) * 10;
            let cached_tokens = if prompt_sig.is_empty() {
                4
            } else {
                common_msgs * 10
            };
            self.last_prompt_tokens = prompt_sig;

            let mut reasoning = String::new();
            for chunk in &profile.reasoning_chunks {
                if !chunk.is_empty() {
                    reasoning.push_str(chunk);
                    emit(StreamEvent::ReasoningDelta(chunk.clone()));
                }
            }
            let mut text = String::new();
            for chunk in &profile.text_chunks {
                if !chunk.is_empty() {
                    text.push_str(chunk);
                    emit(StreamEvent::TextDelta(chunk.clone()));
                }
            }
            if !profile.tool_calls.is_empty() {
                emit(StreamEvent::ToolCalls(profile.tool_calls.clone()));
            }
            if let Some(gate) = &self.gate {
                gate.wait();
                // Poll briefly for cancellation after the test drops the stream.
                let deadline = Instant::now() + Duration::from_secs(2);
                while !cancel.load(Ordering::Relaxed) && Instant::now() < deadline {
                    std::thread::sleep(Duration::from_millis(5));
                }
                if cancel.load(Ordering::Relaxed) {
                    self.saw_cancel.store(true, Ordering::Relaxed);
                }
            }
            let reasoning_tokens = profile
                .reasoning_chunks
                .iter()
                .filter(|c| !c.is_empty())
                .count();
            let output_tokens = reasoning_tokens
                + profile.text_chunks.iter().filter(|c| !c.is_empty()).count()
                + profile.tool_calls.len();
            let stop_reason = if cancel.load(Ordering::Relaxed) {
                "cancelled"
            } else if !profile.tool_calls.is_empty() {
                "tool_calls"
            } else {
                profile.stop_reason
            };
            Ok(GenerateOutcome {
                model: self.id.clone(),
                backend: "mock".to_string(),
                text,
                reasoning,
                tool_calls: profile.tool_calls,
                stop_reason,
                input_tokens,
                cached_tokens,
                output_tokens: output_tokens.max(1),
                reasoning_tokens,
                prompt_tps: 100.0,
                gen_tps: 50.0,
            })
        }

        fn execute_decide(&mut self, job: &DecideJob) -> Result<DecideOutcome, ApiError> {
            self.recorded_decides.lock().unwrap().push(job.clone());
            let profile = self.profile.lock().unwrap().clone();
            let items = job
                .items
                .iter()
                .enumerate()
                .map(|(i, item)| {
                    let count = item.candidate_groups.first().map_or(0, Vec::len);
                    let candidate_logits = profile
                        .decide_logits
                        .get(i)
                        .cloned()
                        .filter(|v| v.len() == count)
                        .unwrap_or_else(|| {
                            vec![2.0, 0.5].into_iter().cycle().take(count).collect()
                        });
                    DecideItemResult {
                        group_index: 0,
                        candidate_logits,
                        input_tokens: 16,
                        prefilled_tokens: if i == 0 { 16 } else { 4 },
                    }
                })
                .collect();
            Ok(DecideOutcome {
                model: self.id.clone(),
                backend: "mock".to_string(),
                slot: "main",
                items,
                total_input_tokens: job.items.len() * 16,
                cached_tokens: job.items.len().saturating_sub(1) * 12,
                latency_ms: 1.0,
            })
        }
    }

    pub(crate) struct MockLoader {
        pub events: Arc<Mutex<Vec<LifecycleEvent>>>,
        pub gate: Option<Arc<Barrier>>,
        pub saw_cancel: Arc<AtomicBool>,
        pub profile: Arc<Mutex<MockProfile>>,
        pub recorded_jobs: Arc<Mutex<Vec<GenerateJob>>>,
        pub recorded_decides: Arc<Mutex<Vec<DecideJob>>>,
    }

    impl MockLoader {
        pub(crate) fn new() -> Self {
            Self {
                events: Arc::new(Mutex::new(Vec::new())),
                gate: None,
                saw_cancel: Arc::new(AtomicBool::new(false)),
                profile: Arc::new(Mutex::new(MockProfile::default())),
                recorded_jobs: Arc::new(Mutex::new(Vec::new())),
                recorded_decides: Arc::new(Mutex::new(Vec::new())),
            }
        }
    }

    impl SlotLoader for MockLoader {
        fn load(
            &self,
            model_id: &str,
            _path: &Path,
            _opts: &ServeLoadOpts,
        ) -> Result<Box<dyn SlotSession>, ApiError> {
            self.events
                .lock()
                .unwrap()
                .push(LifecycleEvent::Load(model_id.to_string()));
            Ok(Box::new(MockSession {
                id: model_id.to_string(),
                events: Arc::clone(&self.events),
                gate: self.gate.clone(),
                saw_cancel: Arc::clone(&self.saw_cancel),
                profile: Arc::clone(&self.profile),
                recorded_jobs: Arc::clone(&self.recorded_jobs),
                recorded_decides: Arc::clone(&self.recorded_decides),
                last_prompt_tokens: Vec::new(),
            }))
        }
    }

    fn stub_opts() -> ServeLoadOpts {
        ServeLoadOpts {
            backend: "cpu".to_string(),
            cache_type: "f32".to_string(),
            max_context: Some(2048),
            verify: "off".to_string(),
            verify_key: None,
            lookup: 0,
        }
    }

    fn temp_catalog(tag: &str, names: &[&str]) -> (PathBuf, Arc<ModelCatalog>) {
        let dir =
            std::env::temp_dir().join(format!("mantle-serve-slots-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        for name in names {
            std::fs::write(dir.join(format!("{name}.mcf")), b"stub").expect("write");
        }
        (dir.clone(), Arc::new(ModelCatalog::new(Some(dir))))
    }

    fn block_on<F: std::future::Future>(fut: F) -> F::Output {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .expect("tokio runtime")
            .block_on(fut)
    }

    #[test]
    fn main_slot_strictly_unloads_before_loading_replacement() {
        block_on(async {
            let (dir, catalog) = temp_catalog("switch", &["model-a", "model-b"]);
            let loader = Arc::new(MockLoader::new());
            let events = Arc::clone(&loader.events);
            let pool = SlotPool::start(
                SlotPoolConfig {
                    main_opts: stub_opts(),
                    preload_model: Some(catalog.resolve("model-a").unwrap()),
                    decide_opts: None,
                    decide_model: None,
                    idle_unload: None,
                    queue_limit: 4,
                },
                Arc::clone(&catalog),
                loader,
            )
            .expect("start");

            let mut stream = pool
                .generate(GenerateJob {
                    model: Some("model-b".to_string()),
                    ..GenerateJob::default()
                })
                .expect("enqueue");
            let mut saw_done = false;
            while let Some(ev) = stream.next_event().await {
                if let StreamEvent::Done(out) = ev {
                    assert_eq!(out.model, "model-b");
                    saw_done = true;
                }
            }
            assert!(saw_done);
            assert_eq!(pool.snapshot().main.model.as_deref(), Some("model-b"));

            let log = events.lock().unwrap().clone();
            assert_eq!(
                log,
                vec![
                    LifecycleEvent::Load("model-a".to_string()),
                    LifecycleEvent::Drop("model-a".to_string()),
                    LifecycleEvent::Load("model-b".to_string()),
                ]
            );

            pool.shutdown();
            let _ = std::fs::remove_dir_all(&dir);
        });
    }

    #[test]
    fn decide_slot_loads_before_main_and_routes_decisions_without_evicting_main() {
        block_on(async {
            let (dir, catalog) = temp_catalog("decide", &["small-decide", "big-main"]);
            let loader = Arc::new(MockLoader::new());
            let events = Arc::clone(&loader.events);
            let pool = SlotPool::start(
                SlotPoolConfig {
                    main_opts: stub_opts(),
                    preload_model: Some(catalog.resolve("big-main").unwrap()),
                    decide_opts: Some(stub_opts()),
                    decide_model: Some(catalog.resolve("small-decide").unwrap()),
                    idle_unload: None,
                    queue_limit: 4,
                },
                Arc::clone(&catalog),
                loader,
            )
            .expect("start");

            // Decide Slot must have loaded BEFORE Main Slot preload.
            assert_eq!(
                events.lock().unwrap().clone(),
                vec![
                    LifecycleEvent::Load("small-decide".to_string()),
                    LifecycleEvent::Load("big-main".to_string()),
                ]
            );

            let decision = pool
                .decide(DecideJob {
                    model: None,
                    items: vec![DecideItem {
                        messages: Vec::new(),
                        candidate_groups: vec![vec!["Yes".to_string(), "No".to_string()]],
                    }],
                })
                .await
                .expect("decide");
            assert_eq!(decision.slot, "decide");
            assert_eq!(decision.model, "small-decide");
            // Main slot remained untouched.
            assert_eq!(pool.snapshot().main.model.as_deref(), Some("big-main"));

            // Explicit request for another model routes to Main Slot.
            let main_decision = pool
                .decide(DecideJob {
                    model: Some("big-main".to_string()),
                    items: vec![DecideItem {
                        messages: Vec::new(),
                        candidate_groups: vec![vec!["A".to_string(), "B".to_string()]],
                    }],
                })
                .await
                .expect("main decide");
            assert_eq!(main_decision.slot, "main");
            assert_eq!(main_decision.model, "big-main");

            pool.shutdown();
            let _ = std::fs::remove_dir_all(&dir);
        });
    }

    #[test]
    fn dropping_event_stream_sets_cancel_flag() {
        block_on(async {
            let (dir, catalog) = temp_catalog("cancel", &["model-a"]);
            let gate = Arc::new(Barrier::new(2));
            let loader = Arc::new(MockLoader {
                gate: Some(Arc::clone(&gate)),
                ..MockLoader::new()
            });
            let saw_cancel = Arc::clone(&loader.saw_cancel);
            let pool = SlotPool::start(
                SlotPoolConfig {
                    main_opts: stub_opts(),
                    preload_model: Some(catalog.resolve("model-a").unwrap()),
                    decide_opts: None,
                    decide_model: None,
                    idle_unload: None,
                    queue_limit: 2,
                },
                Arc::clone(&catalog),
                loader,
            )
            .expect("start");

            let mut stream = pool
                .generate(GenerateJob {
                    model: Some("model-a".to_string()),
                    ..GenerateJob::default()
                })
                .expect("enqueue");
            // Wait for first event, synchronize with worker, then drop the stream.
            let first = stream.next_event().await;
            assert!(matches!(first, Some(StreamEvent::ReasoningDelta(_))));
            gate.wait();
            drop(stream);

            pool.shutdown();
            assert!(saw_cancel.load(Ordering::Relaxed));
            let _ = std::fs::remove_dir_all(&dir);
        });
    }

    #[test]
    fn queue_overflow_returns_429_with_retry_after() {
        block_on(async {
            let (dir, catalog) = temp_catalog("overflow", &["model-a"]);
            let gate = Arc::new(Barrier::new(2));
            let loader = Arc::new(MockLoader {
                gate: Some(Arc::clone(&gate)),
                ..MockLoader::new()
            });
            let pool = SlotPool::start(
                SlotPoolConfig {
                    main_opts: stub_opts(),
                    preload_model: Some(catalog.resolve("model-a").unwrap()),
                    decide_opts: None,
                    decide_model: None,
                    idle_unload: None,
                    queue_limit: 1,
                },
                Arc::clone(&catalog),
                loader,
            )
            .expect("start");

            let mut first = pool
                .generate(GenerateJob {
                    model: Some("model-a".to_string()),
                    ..GenerateJob::default()
                })
                .expect("first job");
            // Wait until worker pulls the first job and blocks on the barrier.
            let _ = first.next_event().await;

            // Second job fills the single queue slot.
            let second = pool
                .generate(GenerateJob {
                    model: Some("model-a".to_string()),
                    ..GenerateJob::default()
                })
                .expect("second job fills queue");

            // Third job overflows immediately with 429.
            let err = pool
                .generate(GenerateJob {
                    model: Some("model-a".to_string()),
                    ..GenerateJob::default()
                })
                .err()
                .expect("overflow must return 429");
            assert_eq!(err.status, StatusCode::TOO_MANY_REQUESTS);
            assert_eq!(err.retry_after, Some(1));

            // Cancel second before releasing the first so the worker skips it.
            drop(second);
            gate.wait();
            drop(first);
            pool.shutdown();
            let _ = std::fs::remove_dir_all(&dir);
        });
    }

    #[test]
    fn idle_unload_drops_active_model_after_timeout() {
        block_on(async {
            let (dir, catalog) = temp_catalog("idle", &["model-a"]);
            let loader = Arc::new(MockLoader::new());
            let events = Arc::clone(&loader.events);
            let pool = SlotPool::start(
                SlotPoolConfig {
                    main_opts: stub_opts(),
                    preload_model: Some(catalog.resolve("model-a").unwrap()),
                    decide_opts: None,
                    decide_model: None,
                    idle_unload: Some(Duration::from_millis(40)),
                    queue_limit: 2,
                },
                Arc::clone(&catalog),
                loader,
            )
            .expect("start");

            let deadline = Instant::now() + Duration::from_secs(2);
            while pool.snapshot().main.model.is_some() && Instant::now() < deadline {
                tokio::time::sleep(Duration::from_millis(15)).await;
            }
            assert!(pool.snapshot().main.model.is_none());
            assert_eq!(
                events.lock().unwrap().clone(),
                vec![
                    LifecycleEvent::Load("model-a".to_string()),
                    LifecycleEvent::Drop("model-a".to_string()),
                ]
            );

            pool.shutdown();
            let _ = std::fs::remove_dir_all(&dir);
        });
    }

    #[test]
    fn stop_matcher_trims_match_across_chunk_boundaries() {
        let mut matcher = StopMatcher::new(&["\nUser:".to_string()]);
        let mut out = String::new();
        let mut stopped = false;
        for chunk in ["Hello", " world\nUs", "er: ignored"] {
            let (ready, hit) = matcher.push(chunk);
            out.push_str(&ready);
            if hit {
                stopped = true;
                break;
            }
        }
        assert!(stopped);
        assert_eq!(out, "Hello world");
    }

    #[test]
    fn resolve_candidate_tokens_ignores_automatic_bos_and_eos() {
        let tok_json = r#"{
            "model":{
                "type":"BPE",
                "vocab":{"<bos>":2,"<eos>":1,"Yes":10,"No":11,"A":20,"B":21,"0":30,"1":31},
                "merges":[],
                "ignore_merges":true
            },
            "added_tokens":[
                {"id":2,"content":"<bos>","special":true},
                {"id":1,"content":"<eos>","special":true}
            ]
        }"#;
        let tok_cfg = r#"{"bos_token":"<bos>","eos_token":"<eos>","add_bos_token":true,"add_eos_token":true}"#;
        let tokenizer =
            mantle_tokenizer::Tokenizer::from_slices(tok_json.as_bytes(), tok_cfg.as_bytes())
                .expect("tokenizer");
        assert_eq!(tokenizer.encode("Yes").expect("encode").len(), 3);

        let (group_idx, ids) = resolve_candidate_tokens(
            &tokenizer,
            &[
                vec!["Yes".to_string(), "No".to_string()],
                vec!["1".to_string(), "0".to_string()],
            ],
        )
        .expect("single-token candidates should resolve despite add_bos/add_eos");
        assert_eq!(group_idx, 0);
        assert_eq!(ids, vec![10, 11]);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn slot_pool_batches_concurrent_generate_requests_on_real_fixture() {
        let model_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../oracle/minicpm5_moe/tiny-model/tiny.mcf");

        struct TinyFixtureLoader;
        impl SlotLoader for TinyFixtureLoader {
            fn load(
                &self,
                model_id: &str,
                path: &Path,
                _opts: &ServeLoadOpts,
            ) -> Result<Box<dyn SlotSession>, ApiError> {
                let instance = mantle_engine::loader::load_model(
                    path,
                    128,
                    &mantle_engine::loader::LoadOptions::default(),
                )
                .map_err(|e| ApiError::internal(e.to_string()))?;
                let runner = mantle_engine::runner::Runner::load(instance)
                    .map_err(|e| ApiError::internal(e.to_string()))?;
                let tok_json = br#"{"version":"1.0","model":{"type":"BPE","vocab":{"<unk>":0,"<eos>":1,"a":2,"b":3},"merges":[]},"added_tokens":[{"id":1,"content":"<eos>","special":true}]}"#;
                let tok_cfg =
                    br#"{"eos_token":"<eos>","chat_template":"{{ messages[0].content }}"}"#;
                let tokenizer = Arc::new(
                    mantle_tokenizer::Tokenizer::from_slices(tok_json, tok_cfg).expect("tokenizer"),
                );
                let stop = vec![1i32];
                let loaded = Loaded {
                    turns: Box::new(turn::Live::new_for_test(
                        runner,
                        Sampler::new(mantle_decoding::sampler::SamplerConfig::default()),
                        crate::TokenizerDecoder(Arc::clone(&tokenizer)),
                        stop.clone(),
                        Arc::clone(&tokenizer),
                    )),
                    profile: None,
                    tokenizer,
                    gen_defaults: mantle_decoding::gen_config::GenDefaults::default(),
                    tok_cfg: tok_cfg.to_vec(),
                    hf_cfg: Vec::new(),
                    arch: "minicpm".to_string(),
                    path: path.to_path_buf(),
                    name: "tiny".to_string(),
                    backend: "cpu",
                    stop_tokens: stop,
                };
                Ok(Box::new(LoadedSession {
                    model_id: model_id.to_string(),
                    loaded,
                }))
            }
        }

        let catalog = Arc::new(ModelCatalog::new(
            model_path.parent().map(Path::to_path_buf),
        ));
        let resolved = catalog.resolve("tiny").expect("resolve tiny");
        let mut main_opts = stub_opts();
        main_opts.max_context = Some(128);
        let pool = SlotPool::start(
            SlotPoolConfig {
                main_opts,
                preload_model: Some(resolved),
                decide_opts: None,
                decide_model: None,
                idle_unload: None,
                queue_limit: 8,
            },
            catalog,
            Arc::new(TinyFixtureLoader),
        )
        .expect("slot pool starts");

        let make_job = |text: &str| GenerateJob {
            model: Some("tiny".to_string()),
            messages: vec![Message {
                role: "user".to_string(),
                content: Some(Value::from(serde_json::Value::String(text.to_string()))),
                ..Message::default()
            }],
            tools: Vec::new(),
            sampling: crate::SamplerOverrides {
                temperature: Some(0.0),
                seed: Some(42),
                ..crate::SamplerOverrides::default()
            },
            stop: Vec::new(),
            max_output_tokens: Some(6),
            reasoning_effort: None,
            disable_thinking: false,
            reasoning_budget: -1,
        };

        let s1 = pool.generate(make_job("aa")).expect("submit 1");
        let s2 = pool.generate(make_job("bbb")).expect("submit 2");

        let collect = |mut stream: EventStream| async move {
            let mut done = None;
            while let Some(ev) = stream.next_event().await {
                match ev {
                    StreamEvent::Done(out) => done = Some(out),
                    StreamEvent::Error(err) => panic!("unexpected stream error: {err:?}"),
                    _ => {}
                }
            }
            done.expect("stream ended without Done")
        };

        let (o1, o2) = tokio::join!(collect(s1), collect(s2));
        assert!(o1.output_tokens > 0);
        assert!(o2.output_tokens > 0);
        assert_eq!(o1.backend, "cpu");
        assert_eq!(o2.backend, "cpu");
    }
}
