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

use std::borrow::Cow;
#[cfg(feature = "cuda")]
use std::cell::RefCell;
use std::collections::{BTreeMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::pin::Pin;
#[cfg(feature = "cuda")]
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError, SyncSender, TryRecvError, TrySendError};
use std::sync::{Arc, Mutex, RwLock};
use std::task::{Context, Poll};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use arrayvec::ArrayVec;
use futures_core::Stream;
use mantle_app::template::{Message, ToolCall, Value};
use mantle_app::tools::parse::{ToolStreamFilter, parse_tool_calls};
use mantle_decoding::constraint::{JsonConstraint, JsonSchema, VocabTable};
use mantle_decoding::reasoning::{DeltaKind, Splitter, ThinkTags};
use mantle_decoding::sampler::Sampler;
use mantle_engine::batch_decode::{ContinuousBatcher, PrefixCache, SequenceState};
use mantle_engine::generate::TokenStream;
use mantle_engine::multimodal::MediaInput;
use serde::Serialize;
use tokio::sync::{mpsc as tokio_mpsc, oneshot};

use crate::style::{
    StopMatcher, filter_framing, flush_framing, push_framing, strip_framing_tokens,
};
use crate::turn::{self, BatchDriver, Loaded, ServeLoadOpts, Stop, prompt_starts_inside_thinking};
use crate::{SamplerOverrides, build_sampler_config, render_messages_prompt};

use super::decide::{SYSTEM_FRAMING, choice_labels, score_labels};
use super::error::ApiError;
use super::models::{ModelCatalog, ResolvedModel};
use super::tool_stream::{ToolStreamChunk, ToolStreamParser};

const MAX_BATCH: usize = 16;
#[cfg(feature = "cuda")]
const DEFAULT_MAX_PARKED_BYTES: usize = 1024 * 1024 * 1024;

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
    started: Arc<AtomicBool>,
    _cancel: CancelOnDrop,
}

impl EventStream {
    pub(crate) fn new(
        model_id: String,
        rx: tokio_mpsc::Receiver<StreamEvent>,
        started: Arc<AtomicBool>,
        cancel: CancelOnDrop,
    ) -> Self {
        Self {
            model_id,
            rx,
            started,
            _cancel: cancel,
        }
    }

    pub(crate) fn model_id(&self) -> &str {
        &self.model_id
    }

    /// Returns the shared flag flipped to `true` once the worker dequeues and
    /// starts executing this job.
    pub(crate) fn started_handle(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.started)
    }

    /// Returns the shared cancellation flag checked by the worker and engine.
    pub(crate) fn cancel_handle(&self) -> Arc<AtomicBool> {
        Arc::clone(&self._cancel.0)
    }

    pub(crate) async fn next_event(&mut self) -> Option<StreamEvent> {
        std::future::poll_fn(|cx| Pin::new(&mut *self).poll_next(cx)).await
    }
}

impl Stream for EventStream {
    type Item = StreamEvent;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let event = self.rx.poll_recv(cx);
        if let Poll::Ready(Some(item)) = &event
            && let Some(line) = item.log_summary()
        {
            crate::style::notice(&line);
        }
        event
    }
}

/// Shared generation request executed by the Main Slot for all text/chat/tool
/// endpoints.
#[derive(Clone, Debug, Default)]
pub(crate) struct GenerateJob {
    pub final_only: bool,
    pub model: Option<String>,
    pub messages: Vec<Message>,
    pub media: Arc<MediaInput>,
    pub tools: Vec<Value>,
    pub max_output_tokens: Option<usize>,
    pub sampling: SamplerOverrides,
    pub stop: Vec<String>,
    pub reasoning_effort: Option<String>,
    pub disable_thinking: bool,
    pub reasoning_budget: i32,
    pub lookup_index: Option<Arc<mantle_engine::lookup::LookupIndex>>,
    pub response_format: Option<JsonSchema>,
}

/// Incremental and terminal events produced by one [`GenerateJob`].
#[derive(Clone, Debug)]
pub(crate) enum StreamEvent {
    ReasoningDelta(String),
    TextDelta(String),
    ToolCallStart {
        index: usize,
        call_id: String,
        name: String,
    },
    ToolCallArgsDelta {
        index: usize,
        call_id: String,
        name: String,
        delta: String,
    },
    ToolCallDone {
        index: usize,
        call_id: String,
        name: String,
        arguments: String,
    },
    ToolCalls(Vec<ToolCall>),
    Done(GenerateOutcome),
    Error(ApiError),
}

impl StreamEvent {
    // Error messages can contain request text. Log only the stable code.
    fn log_summary(&self) -> Option<String> {
        match self {
            Self::Done(o) => Some(format!(
                "serve: {:?} {} | prompt {} ({} cached) {:.1} tok/s | gen {} {:.1} tok/s | {}",
                o.model,
                o.backend,
                o.input_tokens,
                o.cached_tokens,
                o.prompt_tps,
                o.output_tokens,
                o.gen_tps,
                o.stop_reason
            )),
            Self::Error(e) => Some(format!("serve: error {} {}", e.status.as_u16(), e.code)),
            _ => None,
        }
    }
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
    pub name: String,
    pub instructions: String,
    pub kind: DecideItemKind,
}

#[derive(Clone, Debug)]
pub(crate) enum DecideItemKind {
    Predicate,
    Choice(Vec<DecideOption>),
    Score(Vec<DecideOption>),
}

#[derive(Clone, Debug)]
pub(crate) struct DecideOption {
    pub label: String,
    pub description: String,
}

impl DecideItem {
    pub(crate) fn option_count(&self) -> usize {
        match &self.kind {
            DecideItemKind::Predicate => 2,
            DecideItemKind::Choice(options) | DecideItemKind::Score(options) => options.len(),
        }
    }

    fn messages(&self, evidence: &str, question: &str) -> [Message; 2] {
        let prompt = format!("Evidence:\n{evidence}\n\nQuestion:\n{question}");
        [
            Message {
                role: "system".to_string(),
                content: Some(Value::String(SYSTEM_FRAMING.to_string())),
                ..Message::default()
            },
            Message {
                role: "user".to_string(),
                content: Some(Value::String(prompt)),
                ..Message::default()
            },
        ]
    }
}

/// Single-prefill multi-question scoring request.
#[derive(Clone, Debug)]
pub(crate) struct DecideJob {
    pub model: Option<String>,
    pub evidence: String,
    pub items: Vec<DecideItem>,
    /// Native D1 representations of each question, used when the target slot
    /// holds a `D1Model` (`d1_attention` + calibration).
    pub d1_questions: Vec<(String, mantle_engine::d1::prompt::D1Question)>,
}

/// Native System One decision request (`POST /v1/systemone`).
#[derive(Clone, Debug)]
pub(crate) struct SystemOneJob {
    pub model: Option<String>,
    pub state: serde_json::Value,
    pub questions: Vec<(String, mantle_engine::d1::prompt::D1Question)>,
    pub options: mantle_engine::d1::prompt::SystemOneOptions,
}

/// Result of one [`SystemOneJob`].
#[derive(Clone, Debug)]
pub(crate) struct SystemOneOutcome {
    pub model: String,
    pub backend: String,
    pub slot: &'static str,
    pub response: mantle_engine::d1::prompt::SystemOneResponse,
    pub latency_ms: f64,
}

/// Raw candidate logits for one [`DecideItem`].
#[derive(Clone, Debug)]
pub(crate) struct DecideItemResult {
    pub candidate_logits: Vec<f32>,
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

struct BatchOutput {
    tx: tokio_mpsc::Sender<StreamEvent>,
    pending: VecDeque<StreamEvent>,
}

impl BatchOutput {
    fn drain(&mut self) -> bool {
        while let Some(event) = self.pending.pop_front() {
            match self.tx.try_send(event) {
                Ok(()) => {}
                Err(tokio_mpsc::error::TrySendError::Full(event)) => {
                    self.pending.push_front(event);
                    return false;
                }
                Err(tokio_mpsc::error::TrySendError::Closed(_)) => {
                    self.pending.clear();
                    break;
                }
            }
        }
        true
    }
}

/// Backend session owned by a worker thread (`!Send` allowed).
pub(crate) trait SlotSession {
    fn model_id(&self) -> &str;
    fn backend_name(&self) -> &'static str;
    fn context_limit(&self) -> usize;
    fn tokenizer(&self) -> Option<&Arc<mantle_tokenizer::Tokenizer>> {
        None
    }
    fn batch_capacity(&mut self) -> usize {
        0
    }
    fn on_idle_wait(&mut self) {}
    #[cfg(test)]
    fn lookup_rounds(&self) -> usize {
        0
    }
    #[cfg(test)]
    fn context_tokens(&self) -> &[i32] {
        &[]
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
        _max_batch: usize,
        _admit: &mut dyn FnMut(usize) -> Option<BatchGenerateRequest>,
    ) {
        for req in initial {
            if req.cancel.load(Ordering::Relaxed) {
                continue;
            }
            let cancel = &req.cancel;
            let tx = &req.tx;
            let mut emit = |event: StreamEvent| {
                if !req.job.final_only && tx.blocking_send(event).is_err() {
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
    fn execute_system_one(&mut self, _job: &SystemOneJob) -> Result<SystemOneOutcome, ApiError> {
        Err(ApiError::invalid_request(
            "decision_model_required",
            "loaded session does not support System One decision models",
        ))
    }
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
        let default_lookup_index = match (opts.lookup_index.as_deref(), opts.lookup) {
            (Some(dir), n) if n > 0 => crate::lookup_index::build(dir, &loaded.tokenizer)
                .ok()
                .map(Arc::new),
            _ => None,
        };
        let vocab_table = turn::build_vocab_table(&loaded.tokenizer, &loaded.stop_tokens);
        Ok(Box::new(LoadedSession {
            model_id: model_id.to_string(),
            loaded,
            vocab_table,
            prefix_cache: PrefixCache::new(opts.prefix_cache_tokens),
            #[cfg(feature = "cuda")]
            cuda_park: CudaParkState::new(opts.max_parked_sequences, DEFAULT_MAX_PARKED_BYTES),
            default_lookup_index,
            has_dynamic_lookup: false,
        }))
    }
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn common_prefix_len(a: &[i32], b: &[i32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
struct ParkedEntry<T> {
    tokens: Vec<i32>,
    bytes: usize,
    payload: T,
}

/// Bounded host-RAM LRU cache of parked sequence states keyed by exact token history.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) struct ParkedSequenceCache<T> {
    max_entries: usize,
    max_bytes: usize,
    total_bytes: usize,
    entries: VecDeque<ParkedEntry<T>>,
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
impl<T> ParkedSequenceCache<T> {
    pub(crate) fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            max_entries,
            max_bytes,
            total_bytes: 0,
            entries: VecDeque::new(),
        }
    }

    pub(crate) fn is_enabled(&self) -> bool {
        self.max_entries > 0 && self.max_bytes > 0
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    #[cfg(test)]
    pub(crate) fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    pub(crate) fn insert(&mut self, tokens: Vec<i32>, bytes: usize, payload: T) {
        if !self.is_enabled() || tokens.is_empty() || bytes > self.max_bytes {
            return;
        }
        if let Some(pos) = self.entries.iter().position(|e| e.tokens == tokens)
            && let Some(old) = self.entries.remove(pos)
        {
            self.total_bytes = self.total_bytes.saturating_sub(old.bytes);
        }
        self.total_bytes = self.total_bytes.saturating_add(bytes);
        self.entries.push_back(ParkedEntry {
            tokens,
            bytes,
            payload,
        });
        while self.entries.len() > self.max_entries || self.total_bytes > self.max_bytes {
            let Some(evicted) = self.entries.pop_front() else {
                break;
            };
            self.total_bytes = self.total_bytes.saturating_sub(evicted.bytes);
        }
    }

    fn find_best_prefix_idx(&self, prompt: &[i32], allow_partial: bool) -> Option<(usize, usize)> {
        let max_keep = prompt.len().saturating_sub(1);
        if max_keep == 0 {
            return None;
        }
        let mut best: Option<(usize, usize)> = None;
        for (idx, entry) in self.entries.iter().enumerate() {
            let matched = if allow_partial {
                common_prefix_len(&entry.tokens, prompt).min(max_keep)
            } else if !entry.tokens.is_empty()
                && entry.tokens.len() <= max_keep
                && prompt.starts_with(&entry.tokens)
            {
                entry.tokens.len()
            } else {
                0
            };
            if matched > 0 && best.is_none_or(|(_, best_len)| matched > best_len) {
                best = Some((idx, matched));
            }
        }
        best
    }

    pub(crate) fn has_prefix(&self, prompt: &[i32]) -> bool {
        self.find_best_prefix_idx(prompt, false).is_some()
    }

    pub(crate) fn longest_prefix_len(&self, prompt: &[i32], allow_partial: bool) -> usize {
        self.find_best_prefix_idx(prompt, allow_partial)
            .map_or(0, |(_, len)| len)
    }

    /// Finds the longest parked entry matching a strict prefix of `prompt`
    /// (leaving at least one suffix token to prefill for logits) and promotes
    /// it to most-recently-used.
    pub(crate) fn match_longest_prefix(&mut self, prompt: &[i32]) -> Option<(&T, usize)> {
        let (idx, len) = self.find_best_prefix_idx(prompt, false)?;
        let entry = self.entries.remove(idx)?;
        self.entries.push_back(entry);
        self.entries.back().map(|e| (&e.payload, len))
    }

    /// Like [`Self::match_longest_prefix`], optionally allowing partial common
    /// prefix matches when the caller can rewind after restore, and returning
    /// the matched prefix tokens along with the entry's full stored length.
    pub(crate) fn match_longest_prefix_with_tokens(
        &mut self,
        prompt: &[i32],
        allow_partial: bool,
    ) -> Option<(&T, Vec<i32>, usize)> {
        let (idx, matched) = self.find_best_prefix_idx(prompt, allow_partial)?;
        let entry = self.entries.remove(idx)?;
        self.entries.push_back(entry);
        self.entries
            .back()
            .map(|e| (&e.payload, e.tokens[..matched].to_vec(), e.tokens.len()))
    }

    pub(crate) fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    pub(crate) fn evict_oldest(&mut self) -> bool {
        let Some(evicted) = self.entries.pop_front() else {
            return false;
        };
        self.total_bytes = self.total_bytes.saturating_sub(evicted.bytes);
        true
    }
}

/// Bounded host-RAM parked-sequence cache paired with a recycled VRAM slot pool.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) struct SequenceParkPool<P, V> {
    cache: ParkedSequenceCache<P>,
    recycled_vram: Vec<V>,
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
impl<P, V> SequenceParkPool<P, V> {
    pub(crate) fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            cache: ParkedSequenceCache::new(max_entries, max_bytes),
            recycled_vram: Vec::new(),
        }
    }

    pub(crate) fn has_prefix(&self, prompt: &[i32]) -> bool {
        self.cache.has_prefix(prompt)
    }

    pub(crate) fn max_bytes(&self) -> usize {
        self.cache.max_bytes()
    }

    pub(crate) fn release_vram(&mut self) {
        self.recycled_vram.clear();
    }

    pub(crate) fn recycle_vram(&mut self, vram_slot: V, max_recycled: usize) {
        if self.recycled_vram.len() < max_recycled {
            self.recycled_vram.push(vram_slot);
        }
    }

    #[cfg(test)]
    pub(crate) fn recycled_len(&self) -> usize {
        self.recycled_vram.len()
    }

    #[cfg(test)]
    pub(crate) fn parked_len(&self) -> usize {
        self.cache.len()
    }

    pub(crate) fn park_snapshot(
        &mut self,
        tokens: Vec<i32>,
        bytes: usize,
        parked: P,
        vram_slot: V,
        max_recycled: usize,
    ) {
        if !self.cache.is_enabled() || tokens.is_empty() {
            return;
        }
        self.cache.insert(tokens, bytes, parked);
        self.recycle_vram(vram_slot, max_recycled);
    }

    pub(crate) fn restore_prefix<E>(
        &mut self,
        ids: &[i32],
        alloc_slot: impl FnOnce() -> Result<V, E>,
        restore: impl FnOnce(&P, V) -> Result<V, E>,
    ) -> Result<Option<(V, usize)>, E> {
        let Some((parked, reused)) = self.cache.match_longest_prefix(ids) else {
            return Ok(None);
        };
        let slot = match self.recycled_vram.pop() {
            Some(recycled) => recycled,
            None => alloc_slot()?,
        };
        let slot = restore(parked, slot)?;
        Ok(Some((slot, reused)))
    }
}

#[cfg(feature = "cuda")]
struct CudaParkState {
    pool: SequenceParkPool<mantle_cuda::ParkedDeviceSequence, mantle_cuda::DeviceSequenceState>,
    pinned: Option<Rc<RefCell<mantle_cuda::PinnedChunkPool>>>,
    pinned_budget: usize,
}

#[cfg(feature = "cuda")]
impl CudaParkState {
    fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            pool: SequenceParkPool::new(max_entries, max_bytes),
            pinned: None,
            pinned_budget: max_bytes,
        }
    }

    fn has_prefix(&self, prompt: &[i32]) -> bool {
        self.pool.has_prefix(prompt)
    }

    fn longest_prefix_len(&self, prompt: &[i32], allow_partial: bool) -> usize {
        self.pool.cache.longest_prefix_len(prompt, allow_partial)
    }

    fn release_vram(&mut self) {
        self.pool.release_vram();
    }

    fn pinned_pool(&mut self) -> Rc<RefCell<mantle_cuda::PinnedChunkPool>> {
        let budget = self.pinned_budget;
        let pool = self.pinned.get_or_insert_with(|| {
            mantle_cuda::PinnedChunkPool::new(budget, mantle_cuda::DEFAULT_PINNED_CHUNK_BYTES)
        });
        Rc::clone(pool)
    }

    fn park(
        &mut self,
        dev: &mantle_cuda::DeviceModel,
        tokens: Vec<i32>,
        mut seq: Box<mantle_cuda::DeviceSequenceState>,
        max_recycled: usize,
    ) {
        if tokens.is_empty() {
            return;
        }
        let pinned = self.pinned_pool();
        let chunk_bytes = pinned.borrow().chunk_bytes();
        let footprint = match dev.estimate_parked_footprint(&seq, chunk_bytes) {
            Ok(footprint) => footprint,
            Err(_) => {
                self.pool.recycle_vram(*seq, max_recycled);
                return;
            }
        };
        if footprint.host_bytes > self.pool.max_bytes() {
            self.pool.recycle_vram(*seq, max_recycled);
            return;
        }
        let cache = &mut self.pool.cache;
        let mut evict = |needed: usize| {
            while pinned.borrow().free_chunks() < needed {
                if !cache.evict_oldest() {
                    break;
                }
            }
        };
        match dev.park_sequence_async(&pinned, &mut seq, &mut evict) {
            Ok(parked) => {
                let bytes = parked.host_bytes();
                self.pool
                    .park_snapshot(tokens, bytes, parked, *seq, max_recycled);
            }
            Err(_) => {
                self.pool.recycle_vram(*seq, max_recycled);
            }
        }
    }

    fn observe(
        &mut self,
        dev: &mantle_cuda::DeviceModel,
        tokens: &[i32],
        seq: &mut mantle_cuda::DeviceSequenceState,
        reused: usize,
    ) {
        if !self.pool.cache.is_enabled() || tokens.len() < 8 || reused >= tokens.len() {
            return;
        }
        let pinned = self.pinned_pool();
        let chunk_bytes = pinned.borrow().chunk_bytes();
        let Ok(footprint) = dev.estimate_parked_footprint(seq, chunk_bytes) else {
            return;
        };
        if footprint.host_bytes > self.pool.max_bytes() {
            return;
        }
        let cache = &mut self.pool.cache;
        let mut evict = |needed: usize| {
            while pinned.borrow().free_chunks() < needed {
                if !cache.evict_oldest() {
                    break;
                }
            }
        };
        if let Ok(parked) = dev.snapshot_active_sequence_async(&pinned, seq, &mut evict) {
            let bytes = parked.host_bytes();
            self.pool.cache.insert(tokens.to_vec(), bytes, parked);
        }
    }

    fn park_live(&mut self, dev: &mut mantle_cuda::DeviceModel, tokens: Vec<i32>) -> bool {
        if !self.pool.cache.is_enabled() || tokens.is_empty() {
            return false;
        }
        let pinned = self.pinned_pool();
        let chunk_bytes = pinned.borrow().chunk_bytes();
        let Ok(footprint) = dev.estimate_live_parked_footprint(chunk_bytes) else {
            return false;
        };
        if footprint.host_bytes > self.pool.max_bytes() {
            return false;
        }
        let cache = &mut self.pool.cache;
        let mut evict = |needed: usize| {
            while pinned.borrow().free_chunks() < needed {
                if !cache.evict_oldest() {
                    break;
                }
            }
        };
        match dev.park_live_sequence_async(&pinned, &mut evict) {
            Ok(parked) => {
                let bytes = parked.host_bytes();
                self.pool.cache.insert(tokens, bytes, parked);
                true
            }
            Err(_) => false,
        }
    }

    /// Parks the live sequence and, when `dev` holds a saved pre-thinking
    /// checkpoint above `min_ckpt_pos`, rewinds to that checkpoint and parks
    /// it too so thinking-stripped continuations hit after a side request.
    /// Returns the rewound position when `dev` was moved back to a checkpoint.
    fn park_live_with_checkpoint(
        &mut self,
        dev: &mut mantle_cuda::DeviceModel,
        tokens: Vec<i32>,
        min_ckpt_pos: usize,
    ) -> Option<usize> {
        if tokens.len() >= 8 {
            let _ = self.park_live(dev, tokens.clone());
        }
        if let Some(ckpt_pos) = dev.latest_checkpoint_pos()
            && ckpt_pos >= 8
            && ckpt_pos > min_ckpt_pos
            && ckpt_pos < tokens.len()
            && dev.rewind_to(ckpt_pos) == Some(ckpt_pos)
        {
            let _ = self.park_live(dev, tokens[..ckpt_pos].to_vec());
            return Some(ckpt_pos);
        }
        None
    }

    fn try_restore_live(
        &mut self,
        dev: &mut mantle_cuda::DeviceModel,
        ids: &[i32],
    ) -> Result<Option<Vec<i32>>, ApiError> {
        let allow_partial = dev.can_arbitrary_rewind_any();
        let pinned = self.pinned_pool();
        let Some((parked, matched_tokens, entry_len)) = self
            .pool
            .cache
            .match_longest_prefix_with_tokens(ids, allow_partial)
        else {
            return Ok(None);
        };
        dev.restore_live_sequence(&pinned, parked)
            .map_err(|err| ApiError::from_engine_error(err.to_string()))?;
        if matched_tokens.len() < entry_len {
            let target = matched_tokens.len();
            if dev.rewind_to(target) != Some(target) {
                let _ = dev.reset();
                return Ok(None);
            }
        }
        Ok(Some(matched_tokens))
    }

    fn try_restore(
        &mut self,
        dev: &mut mantle_cuda::DeviceModel,
        ids: &[i32],
    ) -> Result<Option<(mantle_cuda::DeviceSequenceState, usize)>, ApiError> {
        let pinned = self.pinned_pool();
        self.pool.restore_prefix(
            ids,
            || {
                mantle_cuda::DeviceSequenceState::new(dev)
                    .map_err(|err| ApiError::from_engine_error(err.to_string()))
            },
            |parked, slot| {
                let pending = dev
                    .restore_parked_sequence_async(&pinned, parked, slot)
                    .map_err(|err| ApiError::from_engine_error(err.to_string()))?;
                pending
                    .attach_to_primary(dev)
                    .map_err(|err| ApiError::from_engine_error(err.to_string()))
            },
        )
    }
}

/// Reuses a longer parked CUDA prefix or auto-parks the live session (plus
/// any pre-thinking checkpoint) before an unrelated request overwrites VRAM.
/// Returns `true` when the caller should fall back to an isolated batch slot.
#[cfg(feature = "cuda")]
fn prepare_live_cuda_prefix(
    loaded: &mut Loaded,
    cuda_park: &mut CudaParkState,
    ids: &[i32],
    allow_isolated_fallback: bool,
) -> bool {
    let live_ctx = loaded.turns.context_tokens().to_vec();
    let live_common = common_prefix_len(&live_ctx, ids).min(ids.len().saturating_sub(1));
    let mut synced_tokens: Option<Vec<i32>> = None;
    let mut fallback_isolated = false;
    if let Some(BatchDriver::Cuda(dev)) = loaded.turns.batch_driver_mut() {
        let effective_live = if live_common < live_ctx.len() {
            dev.live_rewind_target(live_common)
        } else {
            live_common
        };
        let allow_partial = dev.can_arbitrary_rewind_any();
        let parked_best = cuda_park.longest_prefix_len(ids, allow_partial);
        if parked_best > effective_live {
            if live_ctx.len() >= 8 {
                let _ = cuda_park.park_live_with_checkpoint(dev, live_ctx.clone(), 0);
            }
            match cuda_park.try_restore_live(dev, ids) {
                Ok(Some(tokens)) => {
                    synced_tokens = Some(tokens);
                }
                Ok(None) => {
                    fallback_isolated = allow_isolated_fallback && cuda_park.has_prefix(ids);
                }
                Err(_) => {
                    fallback_isolated =
                        allow_isolated_fallback && live_ctx.is_empty() && cuda_park.has_prefix(ids);
                }
            }
        } else if live_ctx.len() >= 8
            && live_common < live_ctx.len()
            && (effective_live < 16 || effective_live.saturating_mul(2) < live_ctx.len())
        {
            // A side call or unrelated conversation is about to discard most
            // of live_ctx; snapshot live_ctx (and any pre-thinking checkpoint)
            // into host RAM before prefill overwrites live VRAM.
            if let Some(ckpt_pos) =
                cuda_park.park_live_with_checkpoint(dev, live_ctx.clone(), effective_live)
            {
                synced_tokens = Some(live_ctx[..ckpt_pos].to_vec());
            }
        }
    }
    if let Some(tokens) = synced_tokens {
        loaded.turns.set_context_tokens(tokens);
        false
    } else {
        fallback_isolated
    }
}

struct LoadedSession {
    model_id: String,
    #[cfg(feature = "cuda")]
    cuda_park: CudaParkState,
    loaded: Loaded,
    vocab_table: Arc<VocabTable>,
    /// Shared prefix KV for concurrent CPU batch sequences.
    prefix_cache: PrefixCache,
    default_lookup_index: Option<Arc<mantle_engine::lookup::LookupIndex>>,
    has_dynamic_lookup: bool,
}

impl Drop for LoadedSession {
    fn drop(&mut self) {
        #[cfg(feature = "cuda")]
        if let Some(BatchDriver::Cuda(dev)) = self.loaded.turns.batch_driver_mut() {
            let _ = dev.drain_copy_streams();
        }
    }
}

fn render_job(loaded: &Loaded, job: &GenerateJob) -> Result<crate::RenderedPrompt, ApiError> {
    let fallback = job
        .messages
        .iter()
        .rev()
        .find(|m| m.role.eq_ignore_ascii_case("user"))
        .and_then(|m| m.text())
        .unwrap_or("");
    render_messages_prompt(
        &job.messages,
        &job.tools,
        fallback,
        &loaded.tokenizer,
        &loaded.tok_cfg,
        &loaded.hf_cfg,
        &loaded.arch,
        None,
        job.reasoning_effort.as_deref(),
        job.disable_thinking,
    )
    .map_err(|err| ApiError::internal(format!("render prompt: {err}")))
}

fn map_tool_stream_chunk(chunk: ToolStreamChunk) -> StreamEvent {
    match chunk {
        ToolStreamChunk::Start {
            index,
            call_id,
            name,
        } => StreamEvent::ToolCallStart {
            index,
            call_id,
            name,
        },
        ToolStreamChunk::ArgsDelta {
            index,
            call_id,
            name,
            delta,
        } => StreamEvent::ToolCallArgsDelta {
            index,
            call_id,
            name,
            delta,
        },
        ToolStreamChunk::Done {
            index,
            call_id,
            name,
            arguments,
        } => StreamEvent::ToolCallDone {
            index,
            call_id,
            name,
            arguments,
        },
    }
}

struct StreamAcc {
    splitter: Splitter,
    tool_filter: Option<ToolStreamFilter>,
    tool_stream: Option<ToolStreamParser>,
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
    final_only: bool,
}

impl StreamAcc {
    fn new(job: &GenerateJob, rendered: &mut crate::RenderedPrompt, loaded: &Loaded) -> Self {
        let tags = match (
            &rendered.display.thinking_open,
            &rendered.display.thinking_close,
        ) {
            (Some(open), Some(close)) => ThinkTags::new(open, close),
            _ => ThinkTags::for_arch(&loaded.arch),
        };
        let thinking = prompt_starts_inside_thinking(&rendered.text, &tags);
        let mut splitter = Splitter::with_tags(tags);
        if thinking {
            splitter.start_inside_thinking();
        }
        if job.reasoning_budget >= 0 {
            splitter.set_reasoning_budget(job.reasoning_budget);
        }
        let has_tools = !job.tools.is_empty();
        Self {
            splitter,
            tool_filter: has_tools.then(ToolStreamFilter::new),
            tool_stream: has_tools.then(ToolStreamParser::new),
            stop_matcher: StopMatcher::new(&job.stop),
            framing: std::mem::take(&mut rendered.display.framing),
            reasoning_framing_pending: String::new(),
            content_framing_pending: String::new(),
            raw_answer: String::new(),
            emitted_text: String::new(),
            reasoning: String::new(),
            reasoning_tokens: 0,
            hit_stop_sequence: false,
            answered: false,
            final_only: job.final_only,
        }
    }

    fn push_chunk(&mut self, chunk: &str, cancel: &AtomicBool, emit: &mut dyn FnMut(StreamEvent)) {
        for delta in self.splitter.push(chunk) {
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
                    if !self.final_only {
                        emit(StreamEvent::ReasoningDelta(cleaned));
                    }
                }
            }
            DeltaKind::Content => {
                let filtered = match self.tool_filter.as_mut() {
                    Some(filter) => {
                        self.raw_answer.push_str(text);
                        if let Some(parser) = self.tool_stream.as_mut()
                            && !self.final_only
                        {
                            for chunk in parser.push(text) {
                                emit(map_tool_stream_chunk(chunk));
                            }
                        }
                        Cow::Owned(filter.push(text))
                    }
                    None => Cow::Borrowed(text),
                };
                let cleaned =
                    filter_framing(&self.framing, &mut self.content_framing_pending, &filtered);
                let (ready, matched) = self.stop_matcher.push(&cleaned);
                self.emit_prose(&ready, emit);
                if matched {
                    self.hit_stop_sequence = true;
                    cancel.store(true, Ordering::Relaxed);
                }
            }
        }
    }

    fn emit_prose(&mut self, text: &str, emit: &mut dyn FnMut(StreamEvent)) {
        let slice = if self.answered {
            text
        } else {
            text.trim_start_matches(['\n', '\r'])
        };
        if !slice.is_empty() {
            self.answered = true;
            self.emitted_text.push_str(slice);
            if !self.final_only {
                emit(StreamEvent::TextDelta(slice.to_string()));
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn finish(
        mut self,
        model_id: &str,
        backend: &str,
        prompt_len: usize,
        prefilled: usize,
        generated: usize,
        prompt_dur: Duration,
        gen_dur: Duration,
        stop_reason: &'static str,
        cancel: &AtomicBool,
        emit: &mut dyn FnMut(StreamEvent),
    ) -> GenerateOutcome {
        for delta in self.splitter.flush() {
            self.handle_delta(delta.kind, &delta.text, cancel, emit);
        }
        let reasoning_tail = flush_framing(&self.framing, &mut self.reasoning_framing_pending);
        if !reasoning_tail.is_empty() {
            self.reasoning.push_str(&reasoning_tail);
            if !self.final_only {
                emit(StreamEvent::ReasoningDelta(reasoning_tail));
            }
        }
        if let Some(filter) = self.tool_filter.as_mut() {
            let tail = filter.flush();
            let cleaned = push_framing(&self.framing, &mut self.content_framing_pending, &tail);
            if !self.hit_stop_sequence {
                let (ready, matched) = self.stop_matcher.push(&cleaned);
                self.emit_prose(&ready, emit);
                if matched {
                    self.hit_stop_sequence = true;
                }
            }
        }
        let framing_tail = flush_framing(&self.framing, &mut self.content_framing_pending);
        if !self.hit_stop_sequence {
            let (ready, matched) = self.stop_matcher.push(&framing_tail);
            self.emit_prose(&ready, emit);
            if matched {
                self.hit_stop_sequence = true;
            } else {
                let final_tail = self.stop_matcher.flush();
                self.emit_prose(&final_tail, emit);
            }
        }
        let mut tool_calls = Vec::new();
        let truncated = matches!(stop_reason, "length" | "context")
            || (stop_reason == "cancelled" && !self.hit_stop_sequence);
        if self.tool_filter.is_some() {
            if truncated {
                // Generation stopped before EOS (token limit, context limit, or
                // client cancel): never promote truncated/unclosed tool calls
                // or emit a bogus ToolCallDone with partial arguments.
                if let Some(filter) = self.tool_filter.as_mut() {
                    filter.clear_suppressed();
                }
            } else {
                let mut next_call_id = 1usize;
                let unframed_raw = strip_framing_tokens(&self.framing, &self.raw_answer);
                let parsed = parse_tool_calls(&unframed_raw, &mut next_call_id);
                if let Some(parser) = self.tool_stream.as_mut()
                    && !self.final_only
                    && let Some((index, call_id, name, collected)) = parser.take_open()
                {
                    let arguments = parsed.calls.get(index).map_or(collected, |c| {
                        super::wire::tool_call_arguments_json(c.function.arguments.as_ref())
                    });
                    emit(StreamEvent::ToolCallDone {
                        index,
                        call_id,
                        name,
                        arguments,
                    });
                }
                let streamed_count = self
                    .tool_stream
                    .as_ref()
                    .map_or(0, ToolStreamParser::completed_count);
                if !parsed.calls.is_empty() {
                    if let Some(filter) = self.tool_filter.as_mut() {
                        filter.clear_suppressed();
                    }
                    tool_calls = parsed.calls;
                    if !self.final_only && tool_calls.len() > streamed_count {
                        emit(StreamEvent::ToolCalls(
                            tool_calls[streamed_count..].to_vec(),
                        ));
                    }
                    self.emitted_text = parsed.text;
                } else if let Some(filter) = self.tool_filter.as_mut() {
                    let suppressed = filter.take_suppressed();
                    if !suppressed.is_empty() && !self.hit_stop_sequence {
                        let cleaned = strip_framing_tokens(&self.framing, &suppressed);
                        self.emit_prose(&cleaned, emit);
                    }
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
            cached_tokens: prompt_len.saturating_sub(prefilled),
            output_tokens: generated,
            reasoning_tokens: self.reasoning_tokens,
            prompt_tps: rate(prefilled, prompt_dur.as_secs_f64()),
            gen_tps: rate(generated, gen_dur.as_secs_f64()),
        }
    }
}

fn generation_request_steps(max_output_tokens: Option<usize>) -> i64 {
    max_output_tokens.map_or(-1, |n| i64::try_from(n).unwrap_or(i64::MAX))
}

fn batch_output_limit(
    max_output_tokens: Option<usize>,
    prompt_len: usize,
    context_limit: usize,
) -> Result<(usize, bool), String> {
    let (steps, capped) = turn::cap_steps(
        generation_request_steps(max_output_tokens),
        prompt_len,
        context_limit,
    )?;
    let limit = if steps < 0 {
        mantle_engine::generate::UNBOUNDED_STEP_LIMIT
    } else {
        steps as usize
    };
    Ok((limit, capped))
}

impl LoadedSession {
    fn apply_lookup_index(&mut self, index: Option<&Arc<mantle_engine::lookup::LookupIndex>>) {
        if let Some(idx) = index {
            self.loaded.turns.set_lookup_index(Some(Arc::clone(idx)));
            self.has_dynamic_lookup = true;
        } else if self.has_dynamic_lookup {
            self.loaded
                .turns
                .set_lookup_index(self.default_lookup_index.clone());
            self.has_dynamic_lookup = false;
        }
    }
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

    fn tokenizer(&self) -> Option<&Arc<mantle_tokenizer::Tokenizer>> {
        Some(&self.loaded.tokenizer)
    }

    fn batch_capacity(&mut self) -> usize {
        match self.loaded.turns.batch_driver_mut() {
            Some(BatchDriver::Cpu(m)) if ContinuousBatcher::supports(m) => {
                m.max_batch().min(MAX_BATCH)
            }
            #[cfg(feature = "cuda")]
            Some(BatchDriver::Cuda(dev)) if dev.supports_continuous_batch() => MAX_BATCH,
            _ => 0,
        }
    }

    fn on_idle_wait(&mut self) {
        #[cfg(feature = "cuda")]
        {
            // Keep the live single-request KV cache hot in VRAM so follow-up
            // turns avoid H2D restores and keep CUDA graphs active; side calls
            // auto-park it on demand before overwriting VRAM.
            if let Some(BatchDriver::Cuda(dev)) = self.loaded.turns.batch_driver_mut() {
                let _ = dev.drain_copy_streams();
            }
            self.cuda_park.release_vram();
        }
    }

    #[cfg(test)]
    fn lookup_rounds(&self) -> usize {
        self.loaded.turns.cascade_stats().lookup_rounds
    }

    #[cfg(test)]
    fn context_tokens(&self) -> &[i32] {
        self.loaded.turns.context_tokens()
    }

    fn execute_generate(
        &mut self,
        job: &GenerateJob,
        cancel: &AtomicBool,
        emit: &mut dyn FnMut(StreamEvent),
    ) -> Result<GenerateOutcome, ApiError> {
        self.apply_lookup_index(job.lookup_index.as_ref());
        let mut rendered = render_job(&self.loaded, job)?;
        #[cfg(feature = "cuda")]
        if job.media.is_empty()
            && let Ok(ids) = self.loaded.turns.encode_prompt(&rendered.text)
        {
            let _ = prepare_live_cuda_prefix(&mut self.loaded, &mut self.cuda_park, &ids, false);
        }
        let default_seed = crate::random_seed();
        let mut sampler = Sampler::new(build_sampler_config(
            job.sampling,
            &self.loaded.gen_defaults,
            default_seed,
        ));
        if let Some(schema) = &job.response_format {
            sampler.set_constraint(Some(Box::new(JsonConstraint::new(
                (*self.vocab_table).clone(),
                schema.clone(),
            ))));
        }
        self.loaded.turns.set_sampler(sampler);

        let mut acc = StreamAcc::new(job, &mut rendered, &self.loaded);
        let steps = generation_request_steps(job.max_output_tokens);
        let ran = self
            .loaded
            .turns
            .turn(&rendered.text, &job.media, steps, cancel, &mut |chunk| {
                acc.push_chunk(chunk, cancel, emit)
            })
            .inspect_err(|_| self.loaded.turns.reset())
            .map_err(ApiError::from_engine_error)?;
        let stats = ran.result.stats;
        // A caller stop sequence flips `cancel` only to halt decoding; the
        // model state stays aligned with the session context and remains reusable.
        // Placeholder IDs alone cannot identify the audio behind a cached prefix.
        if (stats.cancelled && !acc.hit_stop_sequence) || !job.media.is_empty() {
            self.loaded.turns.reset();
        }
        let reason = Stop::of(&stats, ran.steps, ran.capped).label();
        Ok(acc.finish(
            &self.model_id,
            self.loaded.backend,
            ran.prompt_len,
            stats.prompt_tokens,
            stats.tokens_generated,
            stats.prompt_duration,
            stats.generation_duration,
            reason,
            cancel,
            emit,
        ))
    }

    fn execute_generate_batch(
        &mut self,
        initial: Vec<BatchGenerateRequest>,
        max_batch: usize,
        admit: &mut dyn FnMut(usize) -> Option<BatchGenerateRequest>,
    ) {
        enum BatchSeq {
            Session,
            Cpu(Box<SequenceState>),
            #[cfg(feature = "cuda")]
            Cuda(Box<mantle_cuda::DeviceSequenceState>),
        }

        struct ActiveSeq {
            output: BatchOutput,
            cancel: Arc<AtomicBool>,
            text: TokenStream,
            seq: BatchSeq,
            sampler: Sampler,
            context: Vec<i32>,
            next_tok: i32,
            limit: usize,
            capped: bool,
            prompt_len: usize,
            prefilled: usize,
            prompt_dur: Duration,
            gen_start: Instant,
            generated: usize,
            acc: StreamAcc,
        }

        let stop_ids = self.loaded.stop_tokens.clone();
        let codec = crate::TokenizerDecoder(Arc::clone(&self.loaded.tokenizer));
        let mut isolated = initial.len() != 1;
        if isolated {
            self.loaded.turns.reset();
        } else if !initial[0].cancel.load(Ordering::Relaxed) {
            self.apply_lookup_index(initial[0].job.lookup_index.as_ref());
        }

        let admit_one = |loaded: &mut Loaded,
                         vocab_table: &VocabTable,
                         prefix_cache: &mut PrefixCache,
                         #[cfg(feature = "cuda")] cuda_park: &mut CudaParkState,
                         req: BatchGenerateRequest,
                         isolated: &mut bool|
         -> Result<ActiveSeq, (tokio_mpsc::Sender<StreamEvent>, ApiError)> {
            let mut rendered = match render_job(loaded, &req.job) {
                Ok(r) => r,
                Err(err) => return Err((req.tx, err)),
            };
            let ids: Vec<i32> = match loaded.tokenizer.encode(&rendered.text) {
                Ok(v) => v.into_iter().map(|id| id as i32).collect(),
                Err(err) => {
                    return Err((req.tx, ApiError::from_engine_error(err.to_string())));
                }
            };
            let limit_ctx = loaded.turns.context_limit();
            let prompt_len = ids.len();
            let (limit, capped) =
                match batch_output_limit(req.job.max_output_tokens, prompt_len, limit_ctx) {
                    Ok(limit) => limit,
                    Err(err) => return Err((req.tx, ApiError::from_engine_error(err))),
                };

            #[cfg(feature = "cuda")]
            if !*isolated && prepare_live_cuda_prefix(loaded, cuda_park, &ids, true) {
                *isolated = true;
            }

            let prompt_start = Instant::now();
            let (seq, mut logits, prefilled) = if !*isolated {
                match loaded.turns.prefill_logits(&ids) {
                    Ok((logits, n)) => {
                        if let Some(BatchDriver::Cpu(dense)) = loaded.turns.batch_driver_mut() {
                            prefix_cache.observe_live(dense, &ids, prompt_len - n);
                        }
                        (BatchSeq::Session, logits, n)
                    }
                    Err(err) => {
                        loaded.turns.reset();
                        return Err((req.tx, ApiError::from_engine_error(err)));
                    }
                }
            } else {
                match loaded.turns.batch_driver_mut() {
                    Some(BatchDriver::Cpu(dense)) => {
                        let (mut seq, reused) = match prefix_cache.seed(dense, &ids) {
                            Some((seq, reused)) => (seq, reused),
                            None => (SequenceState::new(dense), 0),
                        };
                        match ContinuousBatcher::prefill_on(dense, &mut seq, &ids[reused..]) {
                            Ok(l) => {
                                prefix_cache.observe(dense, &seq, &ids, reused);
                                (BatchSeq::Cpu(Box::new(seq)), l, prompt_len - reused)
                            }
                            Err(err) => {
                                return Err((req.tx, ApiError::from_engine_error(err.to_string())));
                            }
                        }
                    }
                    #[cfg(feature = "cuda")]
                    Some(BatchDriver::Cuda(dev)) => {
                        let restored = match cuda_park.try_restore(dev, &ids) {
                            Ok(r) => r,
                            Err(err) => return Err((req.tx, err)),
                        };
                        let (mut seq, reused) = match restored {
                            Some((seq, reused)) => (seq, reused),
                            None => match mantle_cuda::DeviceSequenceState::new(dev) {
                                Ok(s) => (s, 0),
                                Err(err) => {
                                    return Err((
                                        req.tx,
                                        ApiError::from_engine_error(err.to_string()),
                                    ));
                                }
                            },
                        };
                        let u32_ids: Vec<u32> = ids[reused..].iter().map(|&t| t as u32).collect();
                        match dev.prefill_sequence(&mut seq, &u32_ids) {
                            Ok(l) => {
                                cuda_park.observe(dev, &ids, &mut seq, reused);
                                (BatchSeq::Cuda(Box::new(seq)), l, prompt_len - reused)
                            }
                            Err(err) => {
                                return Err((req.tx, ApiError::from_engine_error(err.to_string())));
                            }
                        }
                    }
                    None => {
                        return Err((req.tx, ApiError::internal("batch driver unavailable")));
                    }
                }
            };
            let prompt_dur = prompt_start.elapsed();

            let default_seed = crate::random_seed();
            let mut sampler = Sampler::new(build_sampler_config(
                req.job.sampling,
                &loaded.gen_defaults,
                default_seed,
            ));
            if let Some(schema) = &req.job.response_format {
                sampler.set_constraint(Some(Box::new(JsonConstraint::new(
                    vocab_table.clone(),
                    schema.clone(),
                ))));
            }
            let next_tok = sampler.sample(&mut logits, &ids, &stop_ids) as i32;

            let acc = StreamAcc::new(&req.job, &mut rendered, loaded);
            Ok(ActiveSeq {
                output: BatchOutput {
                    tx: req.tx,
                    pending: VecDeque::new(),
                },
                cancel: req.cancel,
                text: TokenStream::default(),
                seq,
                sampler,
                context: ids,
                next_tok,
                limit,
                capped,
                prompt_len,
                prefilled,
                prompt_dur,
                gen_start: Instant::now(),
                generated: 0,
                acc,
            })
        };

        let mut active: Vec<ActiveSeq> = Vec::with_capacity(max_batch);
        for req in initial {
            if req.cancel.load(Ordering::Relaxed) {
                continue;
            }
            match admit_one(
                &mut self.loaded,
                &self.vocab_table,
                &mut self.prefix_cache,
                #[cfg(feature = "cuda")]
                &mut self.cuda_park,
                req,
                &mut isolated,
            ) {
                Ok(s) => active.push(s),
                Err((tx, err)) => {
                    let _ = tx.blocking_send(StreamEvent::Error(err));
                }
            }
        }

        let mut finishing = Vec::<BatchOutput>::new();
        let mut step_toks = Vec::with_capacity(max_batch);
        while !active.is_empty() || !finishing.is_empty() {
            finishing.retain_mut(|output| !output.drain());
            while active.len() + finishing.len() < max_batch {
                let Some(req) = admit(max_batch - active.len() - finishing.len()) else {
                    break;
                };
                if req.cancel.load(Ordering::Relaxed) {
                    continue;
                }
                if !isolated && !active.is_empty() {
                    // Another request joined mid-generation. Transfer the live
                    // sequence before prefill touches any shared scratch/state.
                    let transfer = match self.loaded.turns.batch_driver_mut() {
                        Some(BatchDriver::Cpu(dense)) => {
                            active[0].seq =
                                BatchSeq::Cpu(Box::new(SequenceState::take_from(dense)));
                            Ok(())
                        }
                        #[cfg(feature = "cuda")]
                        Some(BatchDriver::Cuda(dev)) => {
                            mantle_cuda::DeviceSequenceState::take_from(dev)
                                .map(|seq| active[0].seq = BatchSeq::Cuda(Box::new(seq)))
                                .map_err(|err| ApiError::from_engine_error(err.to_string()))
                        }
                        None => Err(ApiError::internal("batch driver unavailable")),
                    };
                    match transfer {
                        Ok(()) => {
                            self.loaded.turns.reset();
                            isolated = true;
                        }
                        Err(err) => {
                            let _ = req.tx.try_send(StreamEvent::Error(err));
                            continue;
                        }
                    }
                }
                match admit_one(
                    &mut self.loaded,
                    &self.vocab_table,
                    &mut self.prefix_cache,
                    #[cfg(feature = "cuda")]
                    &mut self.cuda_park,
                    req,
                    &mut isolated,
                ) {
                    Ok(s) => active.push(s),
                    Err((tx, err)) => {
                        let _ = tx.try_send(StreamEvent::Error(err));
                    }
                }
            }

            step_toks.clear();
            let mut idx = 0;
            let mut ready = 0;
            while idx < active.len() {
                let s = &mut active[idx];
                if s.output.tx.is_closed() {
                    let s = active.swap_remove(idx);
                    #[cfg(feature = "cuda")]
                    if let BatchSeq::Cuda(seq) = s.seq
                        && let Some(BatchDriver::Cuda(dev)) = self.loaded.turns.batch_driver_mut()
                    {
                        self.cuda_park.park(dev, s.context, seq, max_batch);
                    }
                    #[cfg(not(feature = "cuda"))]
                    drop(s);
                    continue;
                }
                if !s.output.drain() || s.output.tx.capacity() == 0 {
                    idx += 1;
                    continue;
                }
                let reason = if s.cancel.load(Ordering::Relaxed) {
                    Some("cancelled")
                } else if s.generated >= s.limit {
                    Some(if s.capped { "context" } else { "length" })
                } else if stop_ids.contains(&s.next_tok) || s.acc.hit_stop_sequence {
                    Some("eos")
                } else {
                    None
                };
                if let Some(reason) = reason {
                    let mut s = active.swap_remove(idx);
                    let mut emit = |event| s.output.pending.push_back(event);
                    s.text
                        .finish(&mut |chunk| s.acc.push_chunk(chunk, &s.cancel, &mut emit));
                    let outcome = s.acc.finish(
                        &self.model_id,
                        self.loaded.backend,
                        s.prompt_len,
                        s.prefilled,
                        s.generated,
                        s.prompt_dur,
                        s.gen_start.elapsed(),
                        reason,
                        &s.cancel,
                        &mut emit,
                    );
                    #[cfg(feature = "cuda")]
                    let is_tool_calls = outcome.stop_reason == "tool_calls";
                    emit(StreamEvent::Done(outcome));
                    if !s.output.drain() {
                        finishing.push(s.output);
                    }
                    #[cfg(feature = "cuda")]
                    match s.seq {
                        BatchSeq::Cuda(seq) => {
                            if let Some(BatchDriver::Cuda(dev)) =
                                self.loaded.turns.batch_driver_mut()
                            {
                                // Release the VRAM slot immediately on tool-wait
                                // so external tool execution does not pin VRAM.
                                let max_recycled = if is_tool_calls { 0 } else { max_batch };
                                self.cuda_park.park(dev, s.context, seq, max_recycled);
                            }
                        }
                        BatchSeq::Session if is_tool_calls => {
                            if s.context.len() >= 8
                                && let Some(BatchDriver::Cuda(dev)) =
                                    self.loaded.turns.batch_driver_mut()
                            {
                                let _ = self.cuda_park.park_live(dev, s.context);
                            }
                        }
                        BatchSeq::Session | BatchSeq::Cpu(_) => {}
                    }
                    continue;
                }
                let tok = s.next_tok;
                if let Err(err) = s.text.push(&codec, tok, &mut |chunk| {
                    s.acc.push_chunk(chunk, &s.cancel, &mut |event| {
                        s.output.pending.push_back(event)
                    });
                }) {
                    let _ = s
                        .output
                        .tx
                        .try_send(StreamEvent::Error(ApiError::from_engine_error(err)));
                    active.swap_remove(idx);
                    continue;
                }
                s.context.push(tok);
                s.generated += 1;
                step_toks.push(tok);
                s.output.drain();
                active.swap(ready, idx);
                ready += 1;
                idx += 1;
            }
            if ready == 0 {
                if !active.is_empty() || !finishing.is_empty() {
                    // All consumers are behind. Recheck both capacity and new
                    // arrivals without busy-spinning or waiting on one peer.
                    std::thread::park_timeout(Duration::from_millis(2));
                }
                continue;
            }

            let running = &mut active[..ready];
            let logits_res = if !isolated {
                let s = &mut running[0];
                let max_draft = if s.acc.hit_stop_sequence {
                    0
                } else {
                    s.limit.saturating_sub(s.generated)
                };
                match self
                    .loaded
                    .turns
                    .advance_lookup(step_toks[0], max_draft, &mut s.sampler)
                {
                    Ok(Some(step)) => {
                        let mut push_err = None;
                        for tok in step.accepted {
                            if let Err(err) = s.text.push(&codec, tok, &mut |chunk| {
                                s.acc.push_chunk(chunk, &s.cancel, &mut |event| {
                                    s.output.pending.push_back(event)
                                });
                            }) {
                                push_err = Some(err);
                                break;
                            }
                            s.context.push(tok);
                            s.generated += 1;
                            s.output.drain();
                        }
                        if let Some(err) = push_err {
                            let _ = s
                                .output
                                .tx
                                .try_send(StreamEvent::Error(ApiError::from_engine_error(err)));
                            active.swap_remove(0);
                        } else {
                            running[0].next_tok = step.next;
                        }
                        continue;
                    }
                    Ok(None) => {
                        match self.loaded.turns.advance_sampled(
                            step_toks[0],
                            &mut s.sampler,
                            &s.context,
                            &stop_ids,
                        ) {
                            Ok(next_tok) => {
                                s.next_tok = next_tok;
                                continue;
                            }
                            Err(err) => Err(err),
                        }
                    }
                    Err(err) => Err(err),
                }
            } else {
                match self.loaded.turns.batch_driver_mut() {
                    Some(BatchDriver::Cpu(dense)) => {
                        let mut seq_refs: ArrayVec<&mut SequenceState, MAX_BATCH> = running
                            .iter_mut()
                            .map(|s| match &mut s.seq {
                                BatchSeq::Cpu(seq) => seq.as_mut(),
                                BatchSeq::Session => unreachable!(),
                                #[cfg(feature = "cuda")]
                                BatchSeq::Cuda(_) => unreachable!(),
                            })
                            .collect();
                        ContinuousBatcher::step_on(dense, &mut seq_refs, &step_toks)
                            .map_err(|e| e.to_string())
                    }
                    #[cfg(feature = "cuda")]
                    Some(BatchDriver::Cuda(dev)) => {
                        let mut seq_refs: ArrayVec<
                            &mut mantle_cuda::DeviceSequenceState,
                            MAX_BATCH,
                        > = running
                            .iter_mut()
                            .map(|s| match &mut s.seq {
                                BatchSeq::Cuda(seq) => seq.as_mut(),
                                BatchSeq::Cpu(_) | BatchSeq::Session => unreachable!(),
                            })
                            .collect();
                        let u32_toks: ArrayVec<u32, MAX_BATCH> =
                            step_toks.iter().map(|&t| t as u32).collect();
                        dev.step_batch(&mut seq_refs, &u32_toks)
                            .map_err(|e| e.to_string())
                    }
                    None => Err("batch driver unavailable".to_string()),
                }
            };

            let mut logits_batch = match logits_res {
                Ok(b) => b,
                Err(err) => {
                    let msg = ApiError::from_engine_error(err);
                    self.loaded.turns.reset();
                    for mut s in active.drain(..) {
                        s.output.pending.push_back(StreamEvent::Error(msg.clone()));
                        if !s.output.drain() {
                            finishing.push(s.output);
                        }
                    }
                    continue;
                }
            };

            for (s, logits) in running.iter_mut().zip(logits_batch.iter_mut()) {
                s.next_tok = s.sampler.sample(logits, &s.context, &stop_ids) as i32;
            }
        }
        if isolated {
            self.loaded.turns.reset();
        }
    }

    fn execute_decide(&mut self, job: &DecideJob) -> Result<DecideOutcome, ApiError> {
        let started = Instant::now();
        if let Some(d1_cfg) = self.loaded.d1.as_ref()
            && job.d1_questions.len() == job.items.len()
            && !job.d1_questions.is_empty()
        {
            let tok = turn::AppDecisionTokenizer::new(&self.loaded.tokenizer);
            let state = serde_json::Value::String(job.evidence.clone());
            let resp = mantle_engine::d1::prompt::run_system_one(
                &tok,
                d1_cfg,
                &state,
                &job.d1_questions,
                mantle_engine::d1::prompt::SystemOneOptions::default(),
                |ids, mask, cs, ps, sw| self.loaded.turns.forward_slots(ids, mask, cs, ps, sw),
            )
            .map_err(ApiError::from_engine_error)?;

            let mut results = Vec::with_capacity(job.d1_questions.len());
            for (name, q) in &job.d1_questions {
                let ans = resp.answers.get(name).ok_or_else(|| {
                    ApiError::internal(format!("missing D1 answer for question `{name}`"))
                })?;
                let probs: Vec<f64> = match q {
                    mantle_engine::d1::prompt::D1Question::Noul { .. } => {
                        let p_yes = ans["noul"].as_f64().unwrap_or(0.5).clamp(0.0, 1.0);
                        vec![p_yes, (1.0 - p_yes).max(0.0)]
                    }
                    mantle_engine::d1::prompt::D1Question::Choice { criteria, .. } => criteria
                        .iter()
                        .map(|(k, _)| {
                            ans["probabilities"][k]
                                .as_f64()
                                .unwrap_or(0.0)
                                .clamp(0.0, 1.0)
                        })
                        .collect(),
                    mantle_engine::d1::prompt::D1Question::Score { criteria, .. } => (0..criteria
                        .len())
                        .map(|i| {
                            ans["probabilities"][i.to_string()]
                                .as_f64()
                                .unwrap_or(0.0)
                                .clamp(0.0, 1.0)
                        })
                        .collect(),
                    _ => {
                        return Err(ApiError::invalid_request(
                            "invalid_question",
                            format!("unsupported /v1/decisions question `{name}`"),
                        ));
                    }
                };
                // Encode calibrated probabilities as log-probs so `score_question`'s
                // `log_softmax_f64` recovers the exact calibrated distribution.
                let candidate_logits = probs
                    .into_iter()
                    .map(|p| p.max(1e-30).ln() as f32)
                    .collect();
                results.push(DecideItemResult { candidate_logits });
            }

            return Ok(DecideOutcome {
                model: self.model_id.clone(),
                backend: self.loaded.backend.to_string(),
                slot: "main",
                items: results,
                total_input_tokens: resp.input_tokens,
                cached_tokens: 0,
                latency_ms: started.elapsed().as_secs_f64() * 1000.0,
            });
        }

        let mut results = Vec::with_capacity(job.items.len());
        let mut total_input_tokens = 0usize;
        let mut total_prefilled_tokens = 0usize;

        for item in &job.items {
            let (question, candidate_ids) = render_decide_item(&self.loaded.tokenizer, item)?;
            let messages = item.messages(&job.evidence, &question);
            let fallback = messages[1].text().expect("decision prompt is text");
            let rendered = render_messages_prompt(
                &messages,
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
            results.push(DecideItemResult { candidate_logits });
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

    fn execute_system_one(&mut self, job: &SystemOneJob) -> Result<SystemOneOutcome, ApiError> {
        let started = Instant::now();
        let Some(d1_cfg) = self.loaded.d1.as_ref() else {
            return Err(ApiError::invalid_request(
                "decision_model_required",
                format!(
                    "model `{}` is not a decision model (missing D1/System One config); load a decision model such as LiquidAI/d1-2B",
                    self.model_id
                ),
            ));
        };
        let tok = turn::AppDecisionTokenizer::new(&self.loaded.tokenizer);
        let response = mantle_engine::d1::prompt::run_system_one(
            &tok,
            d1_cfg,
            &job.state,
            &job.questions,
            job.options,
            |ids, mask, cs, ps, sw| self.loaded.turns.forward_slots(ids, mask, cs, ps, sw),
        )
        .map_err(ApiError::from_engine_error)?;

        Ok(SystemOneOutcome {
            model: self.model_id.clone(),
            backend: self.loaded.backend.to_string(),
            slot: "main",
            response,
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

fn push_decide_options(prompt: &mut String, labels: &[String], options: &[DecideOption]) {
    for (label, option) in labels.iter().zip(options) {
        if option.description.trim().is_empty() {
            prompt.push_str(&format!("{label}: {}\n", option.label));
        } else {
            prompt.push_str(&format!(
                "{label}: {} - {}\n",
                option.label, option.description
            ));
        }
    }
}

fn render_decide_item(
    tokenizer: &mantle_tokenizer::Tokenizer,
    item: &DecideItem,
) -> Result<(String, Vec<usize>), ApiError> {
    let count = item.option_count();
    if count > tokenizer.decoder_len() {
        return Err(ApiError::invalid_request(
            "invalid_candidates",
            format!(
                "question `{}` requires {count} distinct single-token labels, but the tokenizer has {} vocabulary entries",
                item.name,
                tokenizer.decoder_len()
            ),
        ));
    }

    let mut prompt = format!("{}\n", item.instructions);
    match &item.kind {
        DecideItemKind::Predicate => {
            let groups = vec![
                vec!["Yes".to_string(), "No".to_string()],
                vec!["1".to_string(), "0".to_string()],
            ];
            let (group, ids) = resolve_candidate_tokens(tokenizer, &groups)?;
            prompt.push_str(if group == 0 {
                "Respond with Yes or No."
            } else {
                "Respond with 1 or 0."
            });
            Ok((prompt, ids))
        }
        DecideItemKind::Choice(options) => {
            let mut groups = vec![choice_labels(count)];
            if count <= 10 {
                groups.push((0..count).map(|i| i.to_string()).collect());
            }
            let (group, ids) = resolve_candidate_tokens(tokenizer, &groups)?;
            push_decide_options(&mut prompt, &groups[group], options);
            prompt.push_str("Respond with the single option label.");
            Ok((prompt, ids))
        }
        DecideItemKind::Score(options) => {
            let groups = vec![score_labels(count)];
            let (group, ids) = resolve_candidate_tokens(tokenizer, &groups)?;
            let labels = &groups[group];
            push_decide_options(&mut prompt, labels, options);
            if labels
                .iter()
                .all(|label| label.len() == 1 && label.as_bytes()[0].is_ascii_digit())
            {
                prompt.push_str("Respond with the single score digit.");
            } else if labels
                .iter()
                .all(|label| label.len() == 1 && label.as_bytes()[0].is_ascii_alphabetic())
            {
                prompt.push_str("Respond with the single score letter.");
            } else {
                prompt.push_str("Respond with the single score label.");
            }
            Ok((prompt, ids))
        }
    }
}

/// Validates candidate option labels against the active tokenizer, selecting
/// the first group where every candidate maps to a distinct vocabulary token.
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
        let mut seen = HashSet::new();
        let mut ok = true;
        for label in group {
            match tokenizer.encode_raw(label) {
                Ok(encoded) if encoded.len() == 1 && seen.insert(encoded[0]) => {
                    ids.push(encoded[0] as usize);
                }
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
        "no candidate label group encodes to distinct single vocabulary tokens for this model",
    ))
}

/// Configuration for [`SlotPool::start`].
#[derive(Clone, Debug)]
pub(crate) struct SlotPoolConfig {
    pub main_opts: ServeLoadOpts,
    pub model_opts: BTreeMap<String, ServeLoadOpts>,
    pub model_sampling: BTreeMap<String, SamplerOverrides>,
    pub default_sampling: SamplerOverrides,
    pub preload_model: Option<ResolvedModel>,
    pub decide_opts: Option<ServeLoadOpts>,
    pub decide_model: Option<ResolvedModel>,
    pub idle_unload: Option<Duration>,
    pub queue_limit: usize,
}

fn resolve_for_model<'a, T>(target: &ResolvedModel, map: &'a BTreeMap<String, T>) -> Option<&'a T> {
    let id = target.id.to_ascii_lowercase();
    let leaf = id.rsplit('/').next().unwrap_or(&id);
    map.get(&id).or_else(|| map.get(leaf)).or_else(|| {
        let stem = crate::catalog::model_name(&target.path).to_ascii_lowercase();
        map.get(&stem)
    })
}

fn opts_for_model<'a>(
    target: &ResolvedModel,
    default_opts: &'a ServeLoadOpts,
    model_opts: &'a BTreeMap<String, ServeLoadOpts>,
) -> &'a ServeLoadOpts {
    resolve_for_model(target, model_opts).unwrap_or(default_opts)
}

pub(crate) type ResolvedLookupIndex = (Arc<mantle_engine::lookup::LookupIndex>, String, bool);

enum WorkerCommand {
    Generate {
        target: ResolvedModel,
        job: GenerateJob,
        started: Arc<AtomicBool>,
        cancel: Arc<AtomicBool>,
        tx: tokio_mpsc::Sender<StreamEvent>,
    },
    Decide {
        target: ResolvedModel,
        job: DecideJob,
        reply: oneshot::Sender<Result<DecideOutcome, ApiError>>,
    },
    SystemOne {
        target: ResolvedModel,
        job: SystemOneJob,
        reply: oneshot::Sender<Result<SystemOneOutcome, ApiError>>,
    },
    LookupIndex {
        target: ResolvedModel,
        root: PathBuf,
        refresh: bool,
        cache: Arc<super::lookup_cache::LookupIndexCache>,
        reply: oneshot::Sender<Result<ResolvedLookupIndex, ApiError>>,
    },
}

/// Coordinates the Main Slot and optional pinned Decide Slot worker threads.
pub(crate) struct SlotPool {
    catalog: Arc<ModelCatalog>,
    status: Arc<RwLock<SlotStatusSnapshot>>,
    main_tx: Mutex<Option<SyncSender<WorkerCommand>>>,
    decide_tx: Mutex<Option<SyncSender<WorkerCommand>>>,
    decide_model: Option<ResolvedModel>,
    default_opts: ServeLoadOpts,
    model_opts: BTreeMap<String, ServeLoadOpts>,
    model_sampling: BTreeMap<String, SamplerOverrides>,
    default_sampling: SamplerOverrides,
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
        let main_opts = config.main_opts.clone();
        let worker_model_opts = config.model_opts.clone();
        let preload = config.preload_model;
        let idle_unload = config.idle_unload;
        let main_handle = std::thread::Builder::new()
            .name("mantle-main-slot".to_string())
            .spawn(move || {
                run_main_worker(
                    main_opts,
                    worker_model_opts,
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
            default_opts: config.main_opts,
            model_opts: config.model_opts,
            model_sampling: config.model_sampling,
            default_sampling: config.default_sampling,
            workers: Mutex::new(workers),
        })
    }

    pub(crate) fn draft_model_for(&self, model_id: &str) -> Option<String> {
        let key = super::models::model_stem(model_id.trim()).to_ascii_lowercase();
        let leaf = key.rsplit('/').next().unwrap_or(&key);
        let opts = self
            .model_opts
            .get(&key)
            .or_else(|| self.model_opts.get(leaf))
            .or_else(|| {
                let resolved = self.catalog.resolve(&key).ok()?;
                let name = crate::catalog::model_name(&resolved.path).to_ascii_lowercase();
                self.model_opts.get(&name)
            })
            .unwrap_or(&self.default_opts);
        opts.draft_model.as_deref().map(crate::catalog::model_name)
    }

    pub(crate) fn snapshot(&self) -> SlotStatusSnapshot {
        self.status
            .read()
            .map(|guard| guard.clone())
            .unwrap_or_default()
    }

    /// Submits a generation job to the Main Slot and returns a cancellable
    /// event stream. Dropping the stream cancels generation immediately.
    pub(crate) fn generate(&self, mut job: GenerateJob) -> Result<EventStream, ApiError> {
        let target = self.resolve_main_target(job.model.as_deref())?;
        let sampling_defaults = resolve_for_model(&target, &self.model_sampling)
            .copied()
            .unwrap_or(self.default_sampling);
        job.sampling = job.sampling.or(sampling_defaults);
        let model_id = target.id.clone();
        let started = Arc::new(AtomicBool::new(false));
        let cancel = Arc::new(AtomicBool::new(false));
        let (event_tx, event_rx) =
            tokio_mpsc::channel::<StreamEvent>(if job.final_only { 1 } else { 64 });
        let cmd = WorkerCommand::Generate {
            target,
            job,
            started: Arc::clone(&started),
            cancel: Arc::clone(&cancel),
            tx: event_tx,
        };
        send_bounded(&self.main_tx, cmd, "main")?;
        Ok(EventStream::new(
            model_id,
            event_rx,
            started,
            CancelOnDrop(cancel),
        ))
    }

    fn resolve_decision_target(
        &self,
        model: Option<&str>,
    ) -> Result<(bool, ResolvedModel), ApiError> {
        let normalized = model.map(str::trim).filter(|s| !s.is_empty());
        let use_decide_slot = match (&self.decide_model, normalized) {
            (Some(_), None) => true,
            (Some(pinned), Some(requested)) => {
                let stripped = super::models::model_stem(requested);
                requested.eq_ignore_ascii_case("default")
                    || stripped.eq_ignore_ascii_case(&pinned.id)
            }
            (None, _) => false,
        };
        if use_decide_slot {
            let target = self
                .decide_model
                .clone()
                .expect("decide_model present when use_decide_slot is true");
            Ok((true, target))
        } else {
            let main_req = normalized.filter(|s| !s.eq_ignore_ascii_case("default"));
            Ok((false, self.resolve_main_target(main_req)?))
        }
    }

    /// Resolves the canonical model ID that a decision request will run on.
    pub(crate) fn resolve_decision_model_id(
        &self,
        model: Option<&str>,
    ) -> Result<String, ApiError> {
        self.resolve_decision_target(model)
            .map(|(_, target)| target.id)
    }

    /// Builds a decision command around the reply channel, sends it to the
    /// pinned Decide Slot when selected else the Main Slot, and awaits the
    /// worker reply.
    async fn dispatch_decision<O>(
        &self,
        use_decide_slot: bool,
        build: impl FnOnce(oneshot::Sender<Result<O, ApiError>>) -> WorkerCommand,
    ) -> Result<O, ApiError> {
        let (reply_tx, reply_rx) = oneshot::channel();
        let cmd = build(reply_tx);
        if use_decide_slot {
            send_bounded(&self.decide_tx, cmd, "decide")?;
        } else {
            send_bounded(&self.main_tx, cmd, "main")?;
        }

        reply_rx.await.map_err(|_| {
            ApiError::service_unavailable("slot_unavailable", "worker terminated before replying")
        })?
    }

    /// Submits a single-prefill decision job, routing to the pinned Decide
    /// Slot when available and matching, otherwise falling back to the Main
    /// Slot.
    pub(crate) async fn decide(&self, job: DecideJob) -> Result<DecideOutcome, ApiError> {
        let (use_decide_slot, target) = self.resolve_decision_target(job.model.as_deref())?;
        self.dispatch_decision(use_decide_slot, |reply| WorkerCommand::Decide {
            target,
            job,
            reply,
        })
        .await
    }

    /// Submits a native System One decision job (`POST /v1/systemone`), routing
    /// to the pinned Decide Slot when available and matching, else Main Slot.
    pub(crate) async fn system_one(&self, job: SystemOneJob) -> Result<SystemOneOutcome, ApiError> {
        let (use_decide_slot, target) = self.resolve_decision_target(job.model.as_deref())?;
        self.dispatch_decision(use_decide_slot, |reply| WorkerCommand::SystemOne {
            target,
            job,
            reply,
        })
        .await
    }

    /// Resolves (or builds/refreshes) a per-repo [`LookupIndex`] using the
    /// Main Slot's loaded model tokenizer.
    pub(crate) async fn resolve_lookup_index(
        &self,
        model: Option<&str>,
        root: PathBuf,
        refresh: bool,
        cache: &Arc<super::lookup_cache::LookupIndexCache>,
    ) -> Result<ResolvedLookupIndex, ApiError> {
        let normalized = model.map(str::trim).filter(|s| !s.is_empty());
        let target = self.resolve_main_target(normalized)?;
        let (reply_tx, reply_rx) = oneshot::channel();
        let cmd = WorkerCommand::LookupIndex {
            target,
            root,
            refresh,
            cache: Arc::clone(cache),
            reply: reply_tx,
        };
        send_bounded(&self.main_tx, cmd, "main")?;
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

    pub(super) fn resolve_main_target(
        &self,
        requested: Option<&str>,
    ) -> Result<ResolvedModel, ApiError> {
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
        match cmd {
            WorkerCommand::Decide { job, reply, .. } => {
                let outcome = session.execute_decide(&job).map(|mut out| {
                    out.slot = "decide";
                    out
                });
                let _ = reply.send(outcome);
            }
            WorkerCommand::SystemOne { job, reply, .. } => {
                let outcome = session.execute_system_one(&job).map(|mut out| {
                    out.slot = "decide";
                    out
                });
                let _ = reply.send(outcome);
            }
            WorkerCommand::Generate { .. } | WorkerCommand::LookupIndex { .. } => {}
        }
    }

    drop(session);
    set_decide_status(&status, None);
}

#[allow(clippy::too_many_arguments)]
fn run_main_worker(
    opts: ServeLoadOpts,
    model_opts: BTreeMap<String, ServeLoadOpts>,
    preload: Option<ResolvedModel>,
    idle_unload: Option<Duration>,
    loader: Arc<dyn SlotLoader>,
    status: Arc<RwLock<SlotStatusSnapshot>>,
    rx: mpsc::Receiver<WorkerCommand>,
    ready_tx: SyncSender<Result<(), ApiError>>,
) {
    let mut active: Option<Box<dyn SlotSession>> = None;
    if let Some(target) = preload {
        let effective = opts_for_model(&target, &opts, &model_opts);
        match loader.load(&target.id, &target.path, effective) {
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
            match rx.try_recv() {
                Ok(cmd) => cmd,
                Err(TryRecvError::Disconnected) => break,
                Err(TryRecvError::Empty) => {
                    if let Some(session) = active.as_deref_mut() {
                        session.on_idle_wait();
                    }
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
                }
            }
        };

        match cmd {
            WorkerCommand::Generate {
                target,
                job,
                started,
                cancel,
                tx,
            } => {
                if cancel.load(Ordering::Relaxed) {
                    continue;
                }
                started.store(true, Ordering::Release);
                if let Err(err) = ensure_loaded(
                    &mut active,
                    &target,
                    opts_for_model(&target, &opts, &model_opts),
                    &loader,
                    &status,
                ) {
                    let _ = tx.blocking_send(StreamEvent::Error(err));
                    continue;
                }
                let session = active.as_deref_mut().expect("active session loaded");
                // Solitary requests use prompt lookup when enabled and switch
                // to batched single-token steps once another request joins.
                // Media rows have no batch path.
                let capacity = if job.media.is_empty() {
                    session.batch_capacity()
                } else {
                    0
                };
                if capacity > 0 {
                    let target_id = target.id;
                    let mut initial = vec![BatchGenerateRequest { job, cancel, tx }];
                    let mut admit = |_room: usize| -> Option<BatchGenerateRequest> {
                        if !pending.is_empty() {
                            return None;
                        }
                        match rx.try_recv() {
                            Ok(WorkerCommand::Generate {
                                target: next_target,
                                job: next_job,
                                started: next_started,
                                cancel: next_cancel,
                                tx: next_tx,
                            }) if next_target.id == target_id && next_job.media.is_empty() => {
                                if !next_cancel.load(Ordering::Relaxed) {
                                    next_started.store(true, Ordering::Release);
                                }
                                Some(BatchGenerateRequest {
                                    job: next_job,
                                    cancel: next_cancel,
                                    tx: next_tx,
                                })
                            }
                            Ok(other) => {
                                pending.push_back(other);
                                None
                            }
                            Err(_) => None,
                        }
                    };
                    while initial.len() < capacity {
                        let Some(next) = admit(capacity - initial.len()) else {
                            break;
                        };
                        initial.push(next);
                    }
                    session.execute_generate_batch(initial, capacity, &mut admit);
                } else {
                    let mut emit = |event: StreamEvent| {
                        if !job.final_only && tx.blocking_send(event).is_err() {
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
                if let Err(err) = ensure_loaded(
                    &mut active,
                    &target,
                    opts_for_model(&target, &opts, &model_opts),
                    &loader,
                    &status,
                ) {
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
            WorkerCommand::SystemOne { target, job, reply } => {
                if let Err(err) = ensure_loaded(
                    &mut active,
                    &target,
                    opts_for_model(&target, &opts, &model_opts),
                    &loader,
                    &status,
                ) {
                    let _ = reply.send(Err(err));
                    continue;
                }
                let session = active.as_deref_mut().expect("active session loaded");
                let outcome = session.execute_system_one(&job).map(|mut out| {
                    out.slot = "main";
                    out
                });
                let _ = reply.send(outcome);
            }
            WorkerCommand::LookupIndex {
                target,
                root,
                refresh,
                cache,
                reply,
            } => {
                if let Err(err) = ensure_loaded(
                    &mut active,
                    &target,
                    opts_for_model(&target, &opts, &model_opts),
                    &loader,
                    &status,
                ) {
                    let _ = reply.send(Err(err));
                    continue;
                }
                let session = active.as_deref().expect("active session loaded");
                let res = match session.tokenizer() {
                    Some(tok) => {
                        let model_id = session.model_id().to_string();
                        cache
                            .get_or_build(&root, &model_id, tok, refresh)
                            .map(|(idx, rebuilt)| (idx, model_id, rebuilt))
                    }
                    None => Err(ApiError::internal(
                        "loaded session does not expose a tokenizer",
                    )),
                };
                let _ = reply.send(res);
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
        exclude_drafters: false,
        allow_drafter: false,
        initial_drafter: None,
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
        pub tool_stream_chunks: Vec<ToolStreamChunk>,
        pub stop_reason: &'static str,
        pub decide_logits: Vec<Vec<f32>>,
        pub system_one_answers: Option<serde_json::Map<String, serde_json::Value>>,
        pub generate_error: Option<ApiError>,
    }

    impl Default for MockProfile {
        fn default() -> Self {
            Self {
                reasoning_chunks: vec!["thinking".to_string()],
                text_chunks: vec!["hello".to_string()],
                tool_calls: Vec::new(),
                tool_stream_chunks: Vec::new(),
                stop_reason: "eos",
                decide_logits: Vec::new(),
                system_one_answers: None,
                generate_error: None,
            }
        }
    }

    struct MockSession {
        id: String,
        events: Arc<Mutex<Vec<LifecycleEvent>>>,
        gate: Option<Arc<Barrier>>,
        pause_gate: Option<Arc<Barrier>>,
        saw_cancel: Arc<AtomicBool>,
        profile: Arc<Mutex<MockProfile>>,
        recorded_jobs: Arc<Mutex<Vec<GenerateJob>>>,
        recorded_decides: Arc<Mutex<Vec<DecideJob>>>,
        recorded_system_one: Arc<Mutex<Vec<SystemOneJob>>>,
        last_prompt_tokens: Vec<String>,
        tokenizer: Arc<mantle_tokenizer::Tokenizer>,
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

        fn tokenizer(&self) -> Option<&Arc<mantle_tokenizer::Tokenizer>> {
            Some(&self.tokenizer)
        }

        fn execute_generate(
            &mut self,
            job: &GenerateJob,
            cancel: &AtomicBool,
            emit: &mut dyn FnMut(StreamEvent),
        ) -> Result<GenerateOutcome, ApiError> {
            self.recorded_jobs.lock().unwrap().push(job.clone());
            let profile = self.profile.lock().unwrap().clone();
            if let Some(err) = profile.generate_error {
                return Err(err);
            }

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
            if !profile.tool_stream_chunks.is_empty() {
                for chunk in profile.tool_stream_chunks.clone() {
                    emit(map_tool_stream_chunk(chunk));
                }
            } else if !profile.tool_calls.is_empty() {
                emit(StreamEvent::ToolCalls(profile.tool_calls.clone()));
            }
            if let Some(pause_gate) = &self.pause_gate {
                pause_gate.wait();
                if cancel.load(Ordering::Relaxed) {
                    self.saw_cancel.store(true, Ordering::Relaxed);
                }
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
                    let count = item.option_count();
                    let candidate_logits = profile
                        .decide_logits
                        .get(i)
                        .cloned()
                        .filter(|v| v.len() == count)
                        .unwrap_or_else(|| {
                            vec![2.0, 0.5].into_iter().cycle().take(count).collect()
                        });
                    DecideItemResult { candidate_logits }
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

        fn execute_system_one(&mut self, job: &SystemOneJob) -> Result<SystemOneOutcome, ApiError> {
            self.recorded_system_one.lock().unwrap().push(job.clone());
            let profile = self.profile.lock().unwrap().clone();
            let Some(answers) = profile.system_one_answers else {
                return Err(ApiError::invalid_request(
                    "decision_model_required",
                    format!("model `{}` is not a decision model", self.id),
                ));
            };
            Ok(SystemOneOutcome {
                model: self.id.clone(),
                backend: "mock".to_string(),
                slot: "main",
                response: mantle_engine::d1::prompt::SystemOneResponse {
                    answers,
                    input_tokens: job.questions.len() * 32,
                },
                latency_ms: 1.5,
            })
        }
    }

    pub(crate) struct MockLoader {
        pub events: Arc<Mutex<Vec<LifecycleEvent>>>,
        pub gate: Option<Arc<Barrier>>,
        pub pause_gate: Option<Arc<Barrier>>,
        pub saw_cancel: Arc<AtomicBool>,
        pub profile: Arc<Mutex<MockProfile>>,
        pub recorded_jobs: Arc<Mutex<Vec<GenerateJob>>>,
        pub recorded_decides: Arc<Mutex<Vec<DecideJob>>>,
        pub recorded_system_one: Arc<Mutex<Vec<SystemOneJob>>>,
        pub recorded_loads: Arc<Mutex<Vec<(String, ServeLoadOpts)>>>,
    }

    impl MockLoader {
        pub(crate) fn new() -> Self {
            Self {
                events: Arc::new(Mutex::new(Vec::new())),
                gate: None,
                pause_gate: None,
                saw_cancel: Arc::new(AtomicBool::new(false)),
                profile: Arc::new(Mutex::new(MockProfile::default())),
                recorded_jobs: Arc::new(Mutex::new(Vec::new())),
                recorded_decides: Arc::new(Mutex::new(Vec::new())),
                recorded_system_one: Arc::new(Mutex::new(Vec::new())),
                recorded_loads: Arc::new(Mutex::new(Vec::new())),
            }
        }
    }

    impl SlotLoader for MockLoader {
        fn load(
            &self,
            model_id: &str,
            _path: &Path,
            opts: &ServeLoadOpts,
        ) -> Result<Box<dyn SlotSession>, ApiError> {
            self.events
                .lock()
                .unwrap()
                .push(LifecycleEvent::Load(model_id.to_string()));
            self.recorded_loads
                .lock()
                .unwrap()
                .push((model_id.to_string(), opts.clone()));
            Ok(Box::new(MockSession {
                id: model_id.to_string(),
                events: Arc::clone(&self.events),
                gate: self.gate.clone(),
                pause_gate: self.pause_gate.clone(),
                saw_cancel: Arc::clone(&self.saw_cancel),
                profile: Arc::clone(&self.profile),
                recorded_jobs: Arc::clone(&self.recorded_jobs),
                recorded_decides: Arc::clone(&self.recorded_decides),
                recorded_system_one: Arc::clone(&self.recorded_system_one),
                last_prompt_tokens: Vec::new(),
                tokenizer: Arc::new(
                    mantle_tokenizer::Tokenizer::from_slices(
                        br#"{"version":"1.0","model":{"type":"BPE","vocab":{"a":0,"b":1,"c":2,"d":3,"e":4,"f":5},"merges":[]}}"#,
                        b"",
                    )
                    .expect("mock tokenizer"),
                ),
            }))
        }
    }

    fn stub_opts() -> ServeLoadOpts {
        ServeLoadOpts {
            backend: "cpu".to_string(),
            cache_type: "q8".to_string(),
            max_context: Some(2048),
            loops: None,
            verify: "off".to_string(),
            verify_key: None,
            mtp: false,
            mtp_steps: None,
            draft_verify_rollback: crate::DraftVerifyRollbackArg::Auto,
            draft_model: None,
            draft_tokens: 0,
            draft_confidence: 0.0,
            draft_codebook_placement: crate::DraftCodebookPlacementArg::Auto,
            lookup: 0,
            lookup_index: None,
            prefix_cache_tokens: 1024,
            max_parked_sequences: 16,
            specache: None,
            sigma: crate::sigma::Request {
                show_progress: false,
                ..crate::sigma::Request::default()
            },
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
                    model_opts: BTreeMap::new(),
                    model_sampling: BTreeMap::new(),
                    default_sampling: SamplerOverrides::default(),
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
                    model_opts: BTreeMap::new(),
                    model_sampling: BTreeMap::new(),
                    default_sampling: SamplerOverrides::default(),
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
                    evidence: String::new(),
                    items: vec![DecideItem {
                        name: "predicate".to_string(),
                        instructions: String::new(),
                        kind: DecideItemKind::Predicate,
                    }],
                    d1_questions: Vec::new(),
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
                    evidence: String::new(),
                    items: vec![DecideItem {
                        name: "choice".to_string(),
                        instructions: String::new(),
                        kind: DecideItemKind::Choice(vec![
                            DecideOption {
                                label: "first".to_string(),
                                description: String::new(),
                            },
                            DecideOption {
                                label: "second".to_string(),
                                description: String::new(),
                            },
                        ]),
                    }],
                    d1_questions: Vec::new(),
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
    fn generation_logs_only_terminal_metadata() {
        let delta = StreamEvent::TextDelta("private output".into());
        assert!(delta.log_summary().is_none());
        let error = StreamEvent::Error(ApiError::invalid_request("bad_input", "private prompt"));
        assert_eq!(
            error.log_summary().as_deref(),
            Some("serve: error 400 bad_input")
        );
        let done = StreamEvent::Done(GenerateOutcome {
            model: "model-a".into(),
            backend: "cuda".into(),
            text: "private output".into(),
            reasoning: "private reasoning".into(),
            tool_calls: vec![],
            stop_reason: "stop",
            input_tokens: 120,
            cached_tokens: 100,
            output_tokens: 8,
            reasoning_tokens: 3,
            prompt_tps: 3200.0,
            gen_tps: 140.5,
        });
        assert_eq!(
            done.log_summary().as_deref(),
            Some(
                "serve: \"model-a\" cuda | prompt 120 (100 cached) 3200.0 tok/s | gen 8 140.5 tok/s | stop"
            )
        );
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
                    model_opts: BTreeMap::new(),
                    model_sampling: BTreeMap::new(),
                    default_sampling: SamplerOverrides::default(),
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
                    model_opts: BTreeMap::new(),
                    model_sampling: BTreeMap::new(),
                    default_sampling: SamplerOverrides::default(),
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
                    model_opts: BTreeMap::new(),
                    model_sampling: BTreeMap::new(),
                    default_sampling: SamplerOverrides::default(),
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
    fn batch_output_limit_matches_the_non_batch_request_semantics() {
        assert_eq!(batch_output_limit(None, 10, 100), Ok((90, true)));
        assert_eq!(batch_output_limit(Some(500), 10, 100), Ok((90, true)));
        assert_eq!(batch_output_limit(Some(20), 10, 100), Ok((20, false)));
        assert_eq!(
            batch_output_limit(None, 10, 0),
            Ok((mantle_engine::generate::UNBOUNDED_STEP_LIMIT, false))
        );
        let full = batch_output_limit(Some(5), 100, 100).expect_err("no room at all");
        assert!(full.starts_with("context full"), "{full}");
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

    fn tokenizer_with_labels(labels: &[String]) -> mantle_tokenizer::Tokenizer {
        let vocab = labels
            .iter()
            .enumerate()
            .map(|(id, label)| (label.clone(), serde_json::json!(id)))
            .collect::<serde_json::Map<String, serde_json::Value>>();
        let json = serde_json::json!({
            "model": {
                "type": "BPE",
                "vocab": vocab,
                "merges": [],
                "ignore_merges": true
            }
        });
        let bytes = serde_json::to_vec(&json).expect("tokenizer json");
        mantle_tokenizer::Tokenizer::from_slices(&bytes, b"{}").expect("tokenizer")
    }

    fn decide_options(count: usize) -> Vec<DecideOption> {
        (0..count)
            .map(|i| DecideOption {
                label: format!("option {i}"),
                description: String::new(),
            })
            .collect()
    }

    #[test]
    fn decision_prompt_uses_the_winning_fallback_labels() {
        let tokenizer = tokenizer_with_labels(&["0".to_string(), "1".to_string()]);
        let item = DecideItem {
            name: "choice".to_string(),
            instructions: "Pick one".to_string(),
            kind: DecideItemKind::Choice(decide_options(2)),
        };
        let (prompt, ids) = render_decide_item(&tokenizer, &item).expect("digit fallback");
        assert_eq!(ids, vec![0, 1]);
        assert!(prompt.contains("0: option 0\n1: option 1\n"), "{prompt}");
        assert!(!prompt.contains("A: option 0"), "{prompt}");
    }

    #[test]
    fn decision_limits_come_from_the_tokenizer() {
        let choices = choice_labels(63);
        let tokenizer = tokenizer_with_labels(&choices);
        let choice = DecideItem {
            name: "choice".to_string(),
            instructions: "Pick one".to_string(),
            kind: DecideItemKind::Choice(decide_options(63)),
        };
        let (prompt, ids) = render_decide_item(&tokenizer, &choice).expect("63 choices");
        assert_eq!(ids, (0..63).collect::<Vec<_>>());
        assert!(prompt.contains("AA: option 62\n"), "{prompt}");

        let scores = score_labels(27);
        let tokenizer = tokenizer_with_labels(&scores);
        let score = DecideItem {
            name: "score".to_string(),
            instructions: "Rate it".to_string(),
            kind: DecideItemKind::Score(decide_options(27)),
        };
        let (prompt, ids) = render_decide_item(&tokenizer, &score).expect("27 levels");
        assert_eq!(ids, (0..27).collect::<Vec<_>>());
        assert!(prompt.contains("AA: option 26\n"), "{prompt}");
        assert!(
            prompt.ends_with("Respond with the single score label."),
            "{prompt}"
        );

        let mut missing_aa = choice_labels(62);
        missing_aa.push("ZZ".to_string());
        let tokenizer = tokenizer_with_labels(&missing_aa);
        let err = render_decide_item(&tokenizer, &choice).expect_err("AA is unavailable");
        assert_eq!(err.code, "invalid_candidates");
    }

    fn tiny_path() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../oracle/minicpm5_moe/tiny-model/tiny.mcf")
    }

    fn load_tiny_fixture(
        model_id: &str,
        path: &Path,
        opts: &ServeLoadOpts,
        lookup_index: Option<Arc<mantle_engine::lookup::LookupIndex>>,
    ) -> Result<LoadedSession, ApiError> {
        load_tiny_fixture_with_vocab(model_id, path, opts, lookup_index, &["a", "b"])
    }

    fn load_tiny_fixture_with_vocab(
        model_id: &str,
        path: &Path,
        opts: &ServeLoadOpts,
        lookup_index: Option<Arc<mantle_engine::lookup::LookupIndex>>,
        extra_tokens: &[&str],
    ) -> Result<LoadedSession, ApiError> {
        let instance = mantle_engine::loader::load_model(
            path,
            128,
            &mantle_engine::loader::LoadOptions::default(),
        )
        .map_err(|e| ApiError::internal(e.to_string()))?;
        let mut config = mantle_engine::forward::ForwardConfig::from_instance(&instance);
        config.prefill_max_batch = 2;
        let model = mantle_engine::forward::Model::with_config(instance, config)
            .map_err(|e| ApiError::internal(e.to_string()))?;
        let runner = mantle_engine::runner::Runner::Dense(Box::new(model));
        let vocab_size = runner.instance().config.vocab_size;
        let mut vocab = serde_json::json!({"<unk>":0,"<eos>":1});
        let mut next_id = 2usize;
        for tok in extra_tokens {
            if next_id >= vocab_size {
                break;
            }
            vocab[*tok] = next_id.into();
            next_id += 1;
        }
        for id in next_id..vocab_size {
            vocab[format!("t{id}")] = id.into();
        }
        let tok_json = serde_json::to_vec(&serde_json::json!({
            "version":"1.0","model":{"type":"BPE","vocab":vocab,"merges":[]},
            "added_tokens":[{"id":1,"content":"<eos>","special":true}]
        }))
        .unwrap();
        let tok_cfg = br#"{"eos_token":"<eos>","chat_template":"{{ messages[0].content }}"}"#;
        let tokenizer = Arc::new(
            mantle_tokenizer::Tokenizer::from_slices(&tok_json, tok_cfg).expect("tokenizer"),
        );
        let stop = vec![1i32];
        let mut live = turn::Live::new_for_test(
            runner,
            Sampler::new(mantle_decoding::sampler::SamplerConfig::default()),
            crate::TokenizerDecoder(Arc::clone(&tokenizer)),
            stop.clone(),
            Arc::clone(&tokenizer),
        );
        if opts.lookup > 0 {
            live.set_lookup(Some(mantle_engine::lookup::PromptLookup::new(opts.lookup)));
            turn::Turns::set_lookup_index(&mut live, lookup_index);
        }
        let loaded = Loaded {
            turns: Box::new(live),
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
            draft_model: None,
            specache: None,
            residency: None,
            d1: None,
        };
        let vocab_table = turn::build_vocab_table(&loaded.tokenizer, &loaded.stop_tokens);
        Ok(LoadedSession {
            model_id: model_id.to_string(),
            loaded,
            vocab_table,
            prefix_cache: PrefixCache::new(opts.prefix_cache_tokens),
            #[cfg(feature = "cuda")]
            cuda_park: CudaParkState::new(opts.max_parked_sequences, DEFAULT_MAX_PARKED_BYTES),
            default_lookup_index: None,
            has_dynamic_lookup: false,
        })
    }

    pub(crate) struct JsonTinyFixtureLoader;
    impl SlotLoader for JsonTinyFixtureLoader {
        fn load(
            &self,
            model_id: &str,
            path: &Path,
            opts: &ServeLoadOpts,
        ) -> Result<Box<dyn SlotSession>, ApiError> {
            let json_tokens = [
                "{", "}", "\"", ":", ",", "[", "]", "0", "1", "true", "false", "null", "ok",
                "status", "name", "alice",
            ];
            let effective_path =
                if path.exists() && std::fs::metadata(path).is_ok_and(|m| m.len() > 16) {
                    path.to_path_buf()
                } else {
                    tiny_path()
                };
            load_tiny_fixture_with_vocab(model_id, &effective_path, opts, None, &json_tokens)
                .map(|s| Box::new(s) as Box<dyn SlotSession>)
        }
    }

    struct TinyFixtureLoader;
    impl SlotLoader for TinyFixtureLoader {
        fn load(
            &self,
            model_id: &str,
            path: &Path,
            opts: &ServeLoadOpts,
        ) -> Result<Box<dyn SlotSession>, ApiError> {
            load_tiny_fixture(model_id, path, opts, None)
                .map(|s| Box::new(s) as Box<dyn SlotSession>)
        }
    }

    fn make_job(text: &str) -> GenerateJob {
        GenerateJob {
            final_only: false,
            model: Some("tiny".to_string()),
            media: Arc::default(),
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
            lookup_index: None,
            response_format: None,
        }
    }

    #[test]
    fn a_caller_stop_sequence_keeps_the_kv_cache_for_the_next_turn() {
        let mut session = TinyFixtureLoader
            .load("tiny", &tiny_path(), &stub_opts())
            .expect("load tiny");
        let job = make_job("aa");
        let cold = session
            .execute_generate(&job, &AtomicBool::new(false), &mut |_| {})
            .expect("cold turn");
        assert!(!cold.text.is_empty());

        let mut stopped_job = job.clone();
        stopped_job.stop = vec![cold.text.chars().take(1).collect()];
        let stopped = session
            .execute_generate(&stopped_job, &AtomicBool::new(false), &mut |_| {})
            .expect("stopped turn");
        assert_eq!(stopped.stop_reason, "stop");

        let warm = session
            .execute_generate(&job, &AtomicBool::new(false), &mut |_| {})
            .expect("warm turn");
        assert!(
            warm.cached_tokens > 0,
            "stop sequence reset the KV cache: warmed {} of {} tokens",
            warm.cached_tokens,
            warm.input_tokens
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn slot_pool_batches_concurrent_generate_requests_on_real_fixture() {
        let model_path = tiny_path();
        let catalog = Arc::new(ModelCatalog::new(
            model_path.parent().map(Path::to_path_buf),
        ));
        let model_id = crate::catalog::model_name(&model_path);
        let resolved = catalog.resolve(&model_id).expect("resolve tiny");
        let mut main_opts = stub_opts();
        main_opts.max_context = Some(128);
        let pool = SlotPool::start(
            SlotPoolConfig {
                main_opts,
                model_opts: BTreeMap::new(),
                model_sampling: BTreeMap::new(),
                default_sampling: SamplerOverrides::default(),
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

        let mut job1 = make_job("aa");
        job1.model = Some(model_id.clone());
        let mut job2 = make_job("bbb");
        job2.model = Some(model_id.clone());
        let s1 = pool.generate(job1).expect("submit 1");
        let s2 = pool.generate(job2).expect("submit 2");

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
        let mut single = make_job("aaaa");
        single.model = Some(model_id.clone());
        single.final_only = true;
        let mut first = pool.generate(single.clone()).unwrap();
        let Some(StreamEvent::Done(cold)) = first.next_event().await else {
            panic!("a non-streaming request must return only its final outcome");
        };
        let warm = collect(pool.generate(single).unwrap()).await;
        assert_eq!(cold.text, warm.text);
        assert_eq!(warm.cached_tokens, warm.input_tokens - 1);
    }

    #[test]
    fn queued_requests_over_the_driver_limit_are_admitted_in_waves() {
        let (tx, rx) = mpsc::sync_channel(3);
        let (ready_tx, ready_rx) = mpsc::sync_channel(1);
        let mut replies = Vec::new();
        for text in ["aa", "bbb", "aab"] {
            let (events, reply) = tokio_mpsc::channel(1);
            let mut job = make_job(text);
            job.final_only = true;
            tx.send(WorkerCommand::Generate {
                target: ResolvedModel {
                    id: "tiny".into(),
                    path: tiny_path(),
                },
                job,
                started: Arc::new(AtomicBool::new(false)),
                cancel: Arc::new(AtomicBool::new(false)),
                tx: events,
            })
            .unwrap();
            replies.push(reply);
        }
        drop(tx);
        run_main_worker(
            stub_opts(),
            BTreeMap::new(),
            None,
            None,
            Arc::new(TinyFixtureLoader),
            Arc::default(),
            rx,
            ready_tx,
        );
        ready_rx.recv().unwrap().unwrap();
        for mut reply in replies {
            assert!(matches!(reply.try_recv(), Ok(StreamEvent::Done(_))));
        }
    }

    #[tokio::test]
    async fn a_full_stream_pauses_only_its_sequence_and_delivers_every_delta() {
        if std::env::var_os("MANTLE_CPU_BATCHED_PREFILL").is_some() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", std::thread::current().name().unwrap()])
                .env_remove("MANTLE_CPU_BATCHED_PREFILL")
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        let request = |text, capacity| {
            let (tx, rx) = tokio_mpsc::channel(capacity);
            let req = BatchGenerateRequest {
                job: make_job(text),
                cancel: Arc::new(AtomicBool::new(false)),
                tx,
            };
            (req, rx)
        };
        let (slow, mut slow_rx) = request("aa", 1);
        let (fast, mut fast_rx) = request("bbb", 16);
        let worker = std::thread::spawn(move || {
            let mut session = TinyFixtureLoader
                .load("tiny", &tiny_path(), &stub_opts())
                .unwrap();
            let capacity = session.batch_capacity();
            assert_eq!(capacity, 2);
            let mut next = Some(fast);
            let slow_tx = slow.tx.clone();
            session.execute_generate_batch(vec![slow], capacity, &mut |_| {
                if slow_tx.capacity() == 0 {
                    next.take()
                } else {
                    None
                }
            });
            session
                .execute_generate(&make_job("aa"), &AtomicBool::new(false), &mut |_| {})
                .unwrap()
        });
        async fn collect(rx: &mut tokio_mpsc::Receiver<StreamEvent>) -> String {
            let mut text = String::new();
            while let Some(event) = rx.recv().await {
                match event {
                    StreamEvent::TextDelta(chunk) => text.push_str(&chunk),
                    StreamEvent::Done(out) => {
                        assert_eq!(text, out.text);
                        return text;
                    }
                    other => panic!("unexpected event: {other:?}"),
                }
            }
            panic!("stream closed before Done");
        }
        let timeout = Duration::from_secs(20);
        let fast_text = tokio::time::timeout(timeout, collect(&mut fast_rx))
            .await
            .unwrap();
        assert!(!fast_text.is_empty());
        let slow_text = tokio::time::timeout(timeout, collect(&mut slow_rx))
            .await
            .unwrap();
        assert_eq!(slow_text, worker.join().unwrap().text);
    }

    /// Re-runs this test in a child with the batch env scrubbed when the
    /// caller's shell disables CPU batched prefill.
    fn reexec_without_batch_env() -> bool {
        if std::env::var_os("MANTLE_CPU_BATCHED_PREFILL").is_none()
            && std::env::var_os("MANTLE_CPU_MAX_BATCH").is_none()
        {
            return false;
        }
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", std::thread::current().name().unwrap()])
            .env_remove("MANTLE_CPU_BATCHED_PREFILL")
            .env_remove("MANTLE_CPU_MAX_BATCH")
            .status()
            .unwrap();
        assert!(status.success());
        true
    }

    fn run_batch_jobs(opts: ServeLoadOpts, jobs: Vec<GenerateJob>) -> Vec<GenerateOutcome> {
        let mut session = TinyFixtureLoader
            .load("tiny", &tiny_path(), &opts)
            .expect("load tiny");
        let capacity = session.batch_capacity();
        assert!(capacity >= jobs.len());
        let mut reqs = Vec::new();
        let mut rxs = Vec::new();
        for job in jobs {
            let (tx, rx) = tokio_mpsc::channel(1024);
            reqs.push(BatchGenerateRequest {
                job,
                cancel: Arc::new(AtomicBool::new(false)),
                tx,
            });
            rxs.push(rx);
        }
        session.execute_generate_batch(reqs, capacity, &mut |_| None);
        rxs.into_iter()
            .map(|mut rx| {
                let mut done = None;
                while let Ok(event) = rx.try_recv() {
                    match event {
                        StreamEvent::Done(out) => done = Some(out),
                        StreamEvent::Error(err) => panic!("stream error: {err:?}"),
                        _ => {}
                    }
                }
                done.expect("batch finished without Done")
            })
            .collect()
    }

    #[test]
    fn concurrent_requests_reuse_the_shared_prefix() {
        if reexec_without_batch_env() {
            return;
        }
        let shared = "a".repeat(20);
        let mut jobs = vec![make_job(&shared), make_job(&format!("{shared}b"))];

        let mut off_opts = stub_opts();
        off_opts.prefix_cache_tokens = 0;
        let cold = run_batch_jobs(off_opts, jobs.clone());

        let mut on_opts = stub_opts();
        on_opts.prefix_cache_tokens = 1024;
        let warm = run_batch_jobs(on_opts, std::mem::take(&mut jobs));

        assert_eq!(cold[0].cached_tokens, 0);
        assert_eq!(cold[1].cached_tokens, 0);
        assert!(
            warm[1].cached_tokens >= 16,
            "second request should reuse the shared prefix, cached {}",
            warm[1].cached_tokens
        );
        for i in 0..2 {
            assert_eq!(warm[i].text, cold[i].text, "job {i} text differs");
            assert_eq!(warm[i].output_tokens, cold[i].output_tokens);
        }
    }

    fn run_join_round(opts: ServeLoadOpts) -> (GenerateOutcome, GenerateOutcome) {
        let shared = "a".repeat(20);
        let (slow_tx, mut slow_rx) = tokio_mpsc::channel(1024);
        let (fast_tx, mut fast_rx) = tokio_mpsc::channel(1024);
        let slow = BatchGenerateRequest {
            job: make_job(&shared),
            cancel: Arc::new(AtomicBool::new(false)),
            tx: slow_tx,
        };
        let fast = BatchGenerateRequest {
            job: make_job(&format!("{shared}b")),
            cancel: Arc::new(AtomicBool::new(false)),
            tx: fast_tx,
        };
        let mut session = TinyFixtureLoader
            .load("tiny", &tiny_path(), &opts)
            .expect("load tiny");
        let capacity = session.batch_capacity();
        assert_eq!(capacity, 2);
        let mut next = Some(fast);
        session.execute_generate_batch(vec![slow], capacity, &mut |_| next.take());
        let done = |rx: &mut tokio_mpsc::Receiver<StreamEvent>| {
            let mut out = None;
            while let Ok(event) = rx.try_recv() {
                match event {
                    StreamEvent::Done(o) => out = Some(o),
                    StreamEvent::Error(err) => panic!("stream error: {err:?}"),
                    _ => {}
                }
            }
            out.expect("missing Done")
        };
        (done(&mut slow_rx), done(&mut fast_rx))
    }

    #[test]
    fn a_joining_request_reuses_the_solo_requests_prefix() {
        if reexec_without_batch_env() {
            return;
        }
        let mut off_opts = stub_opts();
        off_opts.prefix_cache_tokens = 0;
        let (cold_slow, cold_fast) = run_join_round(off_opts);

        let mut on_opts = stub_opts();
        on_opts.prefix_cache_tokens = 1024;
        let (slow_out, fast_out) = run_join_round(on_opts);

        assert!(slow_out.output_tokens > 0);
        assert_eq!(cold_fast.cached_tokens, 0);
        assert!(
            fast_out.cached_tokens >= 16,
            "joiner should reuse the solo prompt prefix, cached {}",
            fast_out.cached_tokens
        );
        assert_eq!(slow_out.text, cold_slow.text, "slow text differs");
        assert_eq!(fast_out.text, cold_fast.text, "joiner text differs");
        assert_eq!(fast_out.output_tokens, cold_fast.output_tokens);
    }

    #[test]
    fn solitary_request_uses_lookup_drafting_when_enabled() {
        if reexec_without_batch_env() {
            return;
        }
        let mut job = make_job("aaaa");
        job.max_output_tokens = Some(16);

        let mut plain_session = TinyFixtureLoader
            .load("tiny", &tiny_path(), &stub_opts())
            .expect("load plain");
        let capacity = plain_session.batch_capacity();
        assert_eq!(capacity, 2);
        let (ptx, mut prx) = tokio_mpsc::channel(1024);
        plain_session.execute_generate_batch(
            vec![BatchGenerateRequest {
                job: job.clone(),
                cancel: Arc::new(AtomicBool::new(false)),
                tx: ptx,
            }],
            capacity,
            &mut |_| None,
        );
        let mut plain = None;
        while let Ok(event) = prx.try_recv() {
            if let StreamEvent::Done(out) = event {
                plain = Some(out);
            }
        }
        let plain = plain.expect("missing plain Done");
        // Seed a lookup index with the model's exact trajectory so prompt
        // lookup drafts and verifies blocks on the solitary batch path.
        let mut index = mantle_engine::lookup::LookupIndex::new();
        index.add_tokens(plain_session.context_tokens());

        let mut lookup_opts = stub_opts();
        lookup_opts.lookup = 4;
        let mut session =
            load_tiny_fixture("tiny", &tiny_path(), &lookup_opts, Some(Arc::new(index)))
                .expect("load lookup");
        let (tx, mut rx) = tokio_mpsc::channel(1024);
        session.execute_generate_batch(
            vec![BatchGenerateRequest {
                job,
                cancel: Arc::new(AtomicBool::new(false)),
                tx,
            }],
            capacity,
            &mut |_| None,
        );
        let mut looked = None;
        while let Ok(event) = rx.try_recv() {
            if let StreamEvent::Done(out) = event {
                looked = Some(out);
            }
        }
        let looked = looked.expect("missing Done");
        assert!(
            session.lookup_rounds() > 0,
            "solitary request through batch driver must still run prompt lookup"
        );
        assert_eq!(looked.text, plain.text);
        assert_eq!(looked.output_tokens, plain.output_tokens);
    }

    #[test]
    fn execute_generate_batch_applies_and_resets_per_request_lookup_index() {
        if reexec_without_batch_env() {
            return;
        }
        let run_one = |session: &mut LoadedSession, job: GenerateJob| {
            let capacity = session.batch_capacity();
            let (tx, mut rx) = tokio_mpsc::channel(1024);
            session.execute_generate_batch(
                vec![BatchGenerateRequest {
                    job,
                    cancel: Arc::new(AtomicBool::new(false)),
                    tx,
                }],
                capacity,
                &mut |_| None,
            );
            let mut out = None;
            while let Ok(event) = rx.try_recv() {
                match event {
                    StreamEvent::Done(o) => out = Some(o),
                    StreamEvent::Error(err) => panic!("stream error: {err:?}"),
                    _ => {}
                }
            }
            out.expect("missing Done")
        };

        let mut base_job = make_job("aaaa");
        base_job.max_output_tokens = Some(16);

        let mut plain_session =
            load_tiny_fixture("tiny", &tiny_path(), &stub_opts(), None).expect("load plain");
        let plain = run_one(&mut plain_session, base_job.clone());
        let mut seeded = mantle_engine::lookup::LookupIndex::new();
        seeded.add_tokens(plain_session.context_tokens());
        let seeded = Arc::new(seeded);

        let mut lookup_opts = stub_opts();
        lookup_opts.lookup = 4;

        // Measure prompt self-lookup rounds with no workspace index so the
        // assertions separate workspace-index drafting from prompt self-lookup.
        let mut baseline_session =
            load_tiny_fixture("tiny", &tiny_path(), &lookup_opts, None).expect("load baseline");
        let _ = run_one(&mut baseline_session, base_job.clone());
        let baseline_no_index_rounds = baseline_session.lookup_rounds();

        let mut session =
            load_tiny_fixture("tiny", &tiny_path(), &lookup_opts, None).expect("load lookup");

        // Applying a per-request index on a solitary batch request activates lookup drafting.
        let mut with_idx = base_job.clone();
        with_idx.lookup_index = Some(Arc::clone(&seeded));
        let out_with = run_one(&mut session, with_idx);
        let rounds_after_dynamic = session.lookup_rounds();
        assert!(
            rounds_after_dynamic > baseline_no_index_rounds,
            "expected per-request lookup_index to trigger drafting beyond prompt self-lookup ({rounds_after_dynamic} <= {baseline_no_index_rounds})"
        );
        assert!(session.has_dynamic_lookup);
        assert_eq!(out_with.text, plain.text);
        assert_eq!(out_with.output_tokens, plain.output_tokens);

        // Multi-request batches do not mutate dynamic lookup state.
        let mut batch_job = base_job.clone();
        batch_job.lookup_index = Some(Arc::new(mantle_engine::lookup::LookupIndex::new()));
        let capacity = session.batch_capacity();
        let (tx1, mut rx1) = tokio_mpsc::channel(1024);
        let (tx2, mut rx2) = tokio_mpsc::channel(1024);
        session.execute_generate_batch(
            vec![
                BatchGenerateRequest {
                    job: batch_job,
                    cancel: Arc::new(AtomicBool::new(false)),
                    tx: tx1,
                },
                BatchGenerateRequest {
                    job: make_job("bbbb"),
                    cancel: Arc::new(AtomicBool::new(false)),
                    tx: tx2,
                },
            ],
            capacity,
            &mut |_| None,
        );
        while let Ok(ev) = rx1.try_recv() {
            assert!(!matches!(ev, StreamEvent::Error(_)));
        }
        while let Ok(ev) = rx2.try_recv() {
            assert!(!matches!(ev, StreamEvent::Error(_)));
        }
        assert!(
            session.has_dynamic_lookup,
            "multi-request batch must not clear lookup state"
        );

        // A subsequent solitary request without lookup_index resets back to the default (None).
        let out_reset = run_one(&mut session, base_job.clone());
        let reset_delta = session.lookup_rounds() - rounds_after_dynamic;
        assert!(!session.has_dynamic_lookup);
        assert_eq!(
            reset_delta, baseline_no_index_rounds,
            "stale dynamic lookup_index must not leak into subsequent solitary requests"
        );
        assert_eq!(out_reset.text, plain.text);
        assert_eq!(out_reset.output_tokens, plain.output_tokens);

        // When a default_lookup_index is configured, a per-request empty index overrides it
        // and a subsequent request with None restores the default index. Use a fresh session
        // so adaptive prompt-lookup floor state from the checks above cannot skew the delta.
        let mut override_session = load_tiny_fixture(
            "tiny",
            &tiny_path(),
            &lookup_opts,
            Some(Arc::clone(&seeded)),
        )
        .expect("load override session");
        override_session.default_lookup_index = Some(Arc::clone(&seeded));
        let mut with_empty = base_job.clone();
        with_empty.lookup_index = Some(Arc::new(mantle_engine::lookup::LookupIndex::new()));
        let _ = run_one(&mut override_session, with_empty);
        let override_rounds = override_session.lookup_rounds();
        assert!(override_session.has_dynamic_lookup);
        assert_eq!(
            override_rounds, baseline_no_index_rounds,
            "empty per-request lookup_index should override the default index"
        );
        let _ = run_one(&mut override_session, base_job);
        let restore_delta = override_session.lookup_rounds() - override_rounds;
        assert!(!override_session.has_dynamic_lookup);
        assert!(
            restore_delta > baseline_no_index_rounds,
            "solitary request without lookup_index should restore default_lookup_index ({restore_delta} <= {baseline_no_index_rounds})"
        );
    }

    #[test]
    fn concurrent_requests_batch_while_lookup_is_enabled() {
        if reexec_without_batch_env() {
            return;
        }
        let jobs = vec![
            make_job(&"a".repeat(20)),
            make_job(&format!("{}b", "a".repeat(20))),
        ];
        let plain = run_batch_jobs(stub_opts(), jobs.clone());

        let mut lookup_opts = stub_opts();
        lookup_opts.lookup = 4;
        let batched = run_batch_jobs(lookup_opts.clone(), jobs);
        for i in 0..2 {
            assert_eq!(
                batched[i].text, plain[i].text,
                "batched job {i} text differs"
            );
            assert_eq!(batched[i].output_tokens, plain[i].output_tokens);
        }

        let (plain_slow, plain_fast) = run_join_round(stub_opts());
        let (lookup_slow, lookup_fast) = run_join_round(lookup_opts);
        assert_eq!(
            lookup_slow.text, plain_slow.text,
            "joined slow text differs"
        );
        assert_eq!(
            lookup_fast.text, plain_fast.text,
            "joined fast text differs"
        );
        assert_eq!(lookup_slow.output_tokens, plain_slow.output_tokens);
        assert_eq!(lookup_fast.output_tokens, plain_fast.output_tokens);
    }

    #[test]
    fn serve_load_opts_draft_model_rejects_explicit_vulkan_backend() {
        unsafe {
            std::env::remove_var("MANTLE_BACKEND");
            std::env::remove_var("MANTLE_DRAFT_MODEL");
        }
        let dir = std::env::temp_dir().join(format!("mantle-slots-draft-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("mkdir");
        let draft = dir.join("dspark.mcf");
        let mut w = mcf::Writer::new(std::io::Cursor::new(Vec::new())).expect("writer");
        w.write_section(
            mcf::SectionType::HF_CONFIG_JSON,
            1,
            br#"{"architectures":["Qwen3DSparkModel"]}"#,
        )
        .expect("cfg");
        w.finalise().expect("finalise");
        std::fs::write(&draft, w.into_inner().into_inner()).expect("write");

        let mut opts = stub_opts();
        opts.backend = "vulkan".to_string();
        opts.draft_model = Some(draft);
        let err = match turn::load_for_serve(&tiny_path(), &opts) {
            Ok(_) => panic!("DSpark draft-model with vulkan backend must fail"),
            Err(err) => err,
        };
        assert!(err.to_string().contains("cpu or cuda only"), "{err}");
    }

    #[test]
    fn stream_acc_streams_json_and_xml_tool_calls_and_falls_back_for_gemma() {
        let session = load_tiny_fixture("tiny", &tiny_path(), &stub_opts(), None).expect("load");
        let loaded = &session.loaded;
        let tool_def: Vec<Value> = vec![
            serde_json::from_value(serde_json::json!({
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {"type": "object"}
                }
            }))
            .expect("tool value"),
        ];
        let mut job = make_job("weather");
        job.tools = tool_def;
        let mut rendered = render_job(loaded, &job).expect("render");
        let mut acc = StreamAcc::new(&job, &mut rendered, loaded);
        let cancel = AtomicBool::new(false);
        let mut events = Vec::new();
        for chunk in [
            "Checking.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {",
            "\"city\": ",
            "\"Sydney\", ",
            "\"unit\": \"celsius\"",
            "}}\n</tool_call>",
        ] {
            acc.push_chunk(chunk, &cancel, &mut |ev| events.push(ev));
        }
        let outcome = acc.finish(
            "tiny",
            "cpu",
            4,
            4,
            10,
            Duration::from_millis(10),
            Duration::from_millis(20),
            "eos",
            &cancel,
            &mut |ev| events.push(ev),
        );
        assert_eq!(outcome.stop_reason, "tool_calls");
        assert_eq!(outcome.tool_calls.len(), 1);
        assert_eq!(outcome.tool_calls[0].function.name, "get_weather");
        let delta_count = events
            .iter()
            .filter(|ev| matches!(ev, StreamEvent::ToolCallArgsDelta { .. }))
            .count();
        assert!(
            delta_count >= 4,
            "expected >= 4 incremental ToolCallArgsDelta events, got {delta_count}"
        );
        assert!(
            events
                .iter()
                .any(|ev| matches!(ev, StreamEvent::ToolCallStart { .. }))
        );
        assert!(
            events
                .iter()
                .any(|ev| matches!(ev, StreamEvent::ToolCallDone { .. }))
        );
        assert!(
            !events
                .iter()
                .any(|ev| matches!(ev, StreamEvent::ToolCalls(_))),
            "streamed tool calls must not emit duplicate ToolCalls"
        );

        // XML <function=...> format streams incrementally without duplicate ToolCalls.
        let mut rendered_xml = render_job(loaded, &job).expect("render");
        let mut acc_xml = StreamAcc::new(&job, &mut rendered_xml, loaded);
        let mut xml_events = Vec::new();
        for chunk in [
            "<tool_call><function=get_weather>",
            "<parameter=city>Syd",
            "ney</parameter>",
            "</function></tool_call>",
        ] {
            acc_xml.push_chunk(chunk, &cancel, &mut |ev| xml_events.push(ev));
        }
        let xml_outcome = acc_xml.finish(
            "tiny",
            "cpu",
            4,
            4,
            10,
            Duration::from_millis(10),
            Duration::from_millis(20),
            "eos",
            &cancel,
            &mut |ev| xml_events.push(ev),
        );
        assert_eq!(xml_outcome.stop_reason, "tool_calls");
        assert_eq!(xml_outcome.tool_calls.len(), 1);
        assert!(xml_events.iter().any(
            |ev| matches!(ev, StreamEvent::ToolCallStart { name, .. } if name == "get_weather")
        ));
        assert!(xml_events.iter().any(
            |ev| matches!(ev, StreamEvent::ToolCallDone { name, .. } if name == "get_weather")
        ));
        let xml_deltas: String = xml_events
            .iter()
            .filter_map(|ev| match ev {
                StreamEvent::ToolCallArgsDelta { delta, .. } => Some(delta.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&xml_deltas).expect("valid xml json"),
            serde_json::json!({"city": "Sydney"})
        );
        assert!(
            !xml_events
                .iter()
                .any(|ev| matches!(ev, StreamEvent::ToolCalls(_))),
            "streamed XML tool calls must not emit duplicate ToolCalls"
        );

        // Non-streamed Gemma format falls back to end-of-turn ToolCalls.
        let mut rendered_gemma = render_job(loaded, &job).expect("render");
        let mut acc_gemma = StreamAcc::new(&job, &mut rendered_gemma, loaded);
        let mut gemma_events = Vec::new();
        acc_gemma.push_chunk(
            "<|tool_call>call:get_weather{city:<|\"|>Sydney<|\"|>}<tool_call|>",
            &cancel,
            &mut |ev| gemma_events.push(ev),
        );
        let gemma_outcome = acc_gemma.finish(
            "tiny",
            "cpu",
            4,
            4,
            10,
            Duration::from_millis(10),
            Duration::from_millis(20),
            "eos",
            &cancel,
            &mut |ev| gemma_events.push(ev),
        );
        assert_eq!(gemma_outcome.stop_reason, "tool_calls");
        assert_eq!(gemma_outcome.tool_calls.len(), 1);
        assert!(
            gemma_events
                .iter()
                .any(|ev| matches!(ev, StreamEvent::ToolCalls(calls) if calls.len() == 1))
        );
        assert!(
            !gemma_events
                .iter()
                .any(|ev| matches!(ev, StreamEvent::ToolCallStart { .. }))
        );
    }

    #[test]
    fn stream_acc_does_not_emit_truncated_unclosed_xml_tool_call_on_length_stop() {
        let session = load_tiny_fixture("tiny", &tiny_path(), &stub_opts(), None).expect("load");
        let loaded = &session.loaded;
        let tool_def: Vec<Value> = vec![
            serde_json::from_value(serde_json::json!({
                "type": "function",
                "function": {
                    "name": "write",
                    "parameters": {"type": "object"}
                }
            }))
            .expect("tool value"),
        ];

        for final_only in [false, true] {
            for stop_reason in ["length", "context"] {
                let mut job = make_job("write a file");
                job.tools = tool_def.clone();
                job.final_only = final_only;
                let mut rendered = render_job(loaded, &job).expect("render");
                let mut acc = StreamAcc::new(&job, &mut rendered, loaded);
                let cancel = AtomicBool::new(false);
                let mut events = Vec::new();
                for chunk in [
                    "<tool_call><function=write>",
                    "<parameter=path>app.js</parameter>",
                    "<parameter=content>partial...",
                ] {
                    acc.push_chunk(chunk, &cancel, &mut |ev| events.push(ev));
                }
                let outcome = acc.finish(
                    "tiny",
                    "cpu",
                    4,
                    4,
                    10,
                    Duration::from_millis(10),
                    Duration::from_millis(20),
                    stop_reason,
                    &cancel,
                    &mut |ev| events.push(ev),
                );
                assert_eq!(
                    outcome.stop_reason, stop_reason,
                    "truncated stop must not become tool_calls (final_only={final_only})"
                );
                assert!(
                    outcome.tool_calls.is_empty(),
                    "truncated unclosed XML call must not be promoted into tool_calls (final_only={final_only})"
                );
                assert!(
                    !events
                        .iter()
                        .any(|ev| matches!(ev, StreamEvent::ToolCallDone { .. })),
                    "truncated open call must not emit ToolCallDone (final_only={final_only})"
                );
                assert!(
                    !events
                        .iter()
                        .any(|ev| matches!(ev, StreamEvent::ToolCalls(_))),
                    "truncated turn must not emit ToolCalls (final_only={final_only})"
                );
            }
        }
    }

    #[test]
    fn parked_sequence_cache_matches_longest_strict_prefix_and_evicts_lru() {
        #[derive(Debug, PartialEq, Eq)]
        struct MockParked(&'static str);

        // Capacity: 2 entries, 100 bytes.
        let mut cache = ParkedSequenceCache::new(2, 100);
        assert!(cache.is_enabled());

        cache.insert(vec![1, 2, 3], 40, MockParked("short"));
        cache.insert(vec![1, 2, 3, 4, 5], 40, MockParked("long"));
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.total_bytes(), 80);

        // Exact length match is not returned (need >= 1 suffix token for logits).
        assert!(cache.match_longest_prefix(&[1, 2, 3]).is_none());

        // Strict prefix match picks the longest matching prefix and promotes it to MRU.
        let (hit, len) = cache
            .match_longest_prefix(&[1, 2, 3, 4, 5, 6])
            .expect("should match long prefix");
        assert_eq!(*hit, MockParked("long"));
        assert_eq!(len, 5);

        // Adding a third entry evicts the LRU ("short", since "long" was just touched).
        cache.insert(vec![9, 8], 40, MockParked("other"));
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.total_bytes(), 80);
        assert!(cache.match_longest_prefix(&[1, 2, 3, 99]).is_none());
        assert_eq!(
            cache.match_longest_prefix(&[1, 2, 3, 4, 5, 99]),
            Some((&MockParked("long"), 5))
        );

        // Byte cap eviction: inserting 70 bytes evicts LRU ("other", 40B) so total <= 100B.
        cache.insert(vec![7, 7], 70, MockParked("heavy"));
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.total_bytes(), 70);
        assert_eq!(
            cache.match_longest_prefix(&[7, 7, 1]),
            Some((&MockParked("heavy"), 2))
        );

        // Disabled cache (0 entries) never stores anything.
        let mut disabled = ParkedSequenceCache::<MockParked>::new(0, 100);
        assert!(!disabled.is_enabled());
        disabled.insert(vec![1, 2], 10, MockParked("nope"));
        assert_eq!(disabled.len(), 0);
    }

    #[test]
    fn parked_sequence_cache_supports_checkpoint_and_partial_prefix_matching() {
        #[derive(Debug, PartialEq, Eq)]
        struct MockParked(&'static str);

        let mut cache = ParkedSequenceCache::new(4, 1000);
        // Simulate a thinking turn: pre-thinking checkpoint [1..=5] + full turn [1..=5, 90, 91, 92].
        cache.insert(vec![1, 2, 3, 4, 5, 90, 91, 92], 100, MockParked("full"));
        cache.insert(vec![1, 2, 3, 4, 5], 80, MockParked("pre_think"));

        // Thinking-stripped follow-up diverges at index 5:
        let followup = [1, 2, 3, 4, 5, 10, 11, 12];
        // Recurrent models (allow_partial=false) match the exact pre-thinking checkpoint.
        assert_eq!(cache.longest_prefix_len(&followup, false), 5);
        let (hit, matched, stored_len) = cache
            .match_longest_prefix_with_tokens(&followup, false)
            .expect("must hit pre-thinking checkpoint");
        assert_eq!(*hit, MockParked("pre_think"));
        assert_eq!(matched, vec![1, 2, 3, 4, 5]);
        assert_eq!(stored_len, 5);

        // Append-only follow-up matches the longer full turn snapshot.
        let append_followup = [1, 2, 3, 4, 5, 90, 91, 92, 93];
        assert_eq!(cache.longest_prefix_len(&append_followup, false), 8);
        let (hit, matched, stored_len) = cache
            .match_longest_prefix_with_tokens(&append_followup, false)
            .expect("must hit full turn");
        assert_eq!(*hit, MockParked("full"));
        assert_eq!(matched.len(), 8);
        assert_eq!(stored_len, 8);

        // Pure-attention models (allow_partial=true) can reuse a longer common prefix
        // from a parked branch without needing a separate checkpoint entry.
        let mut attn_cache = ParkedSequenceCache::new(4, 1000);
        attn_cache.insert(vec![1, 2, 3, 4, 5, 6, 7, 99], 100, MockParked("branch_a"));
        let branch_b = [1, 2, 3, 4, 5, 6, 7, 42, 43];
        assert_eq!(attn_cache.longest_prefix_len(&branch_b, false), 0);
        assert_eq!(attn_cache.longest_prefix_len(&branch_b, true), 7);
        let (hit, matched, stored_len) = attn_cache
            .match_longest_prefix_with_tokens(&branch_b, true)
            .expect("must hit partial prefix");
        assert_eq!(*hit, MockParked("branch_a"));
        assert_eq!(matched, vec![1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(stored_len, 8);
    }

    #[test]
    fn sequence_park_pool_releases_vram_on_tool_wait_and_idle_and_restores_followup() {
        use std::sync::atomic::AtomicUsize;
        #[derive(Debug, PartialEq, Eq)]
        struct MockParked {
            id: &'static str,
        }

        struct MockVramSlot {
            live: Arc<AtomicUsize>,
            restored_from: Option<&'static str>,
        }

        impl MockVramSlot {
            fn alloc(live: &Arc<AtomicUsize>) -> Self {
                live.fetch_add(1, Ordering::SeqCst);
                Self {
                    live: Arc::clone(live),
                    restored_from: None,
                }
            }
        }

        impl Drop for MockVramSlot {
            fn drop(&mut self) {
                self.live.fetch_sub(1, Ordering::SeqCst);
            }
        }

        let live_vram = Arc::new(AtomicUsize::new(0));
        let mut pool = SequenceParkPool::<MockParked, MockVramSlot>::new(4, 1024);

        // Normal turn parks into host RAM and recycles its VRAM slot.
        let slot1 = MockVramSlot::alloc(&live_vram);
        assert_eq!(live_vram.load(Ordering::SeqCst), 1);
        pool.park_snapshot(vec![1, 2], 32, MockParked { id: "normal" }, slot1, 2);
        assert_eq!(pool.parked_len(), 1);
        assert_eq!(pool.recycled_len(), 1);
        assert_eq!(live_vram.load(Ordering::SeqCst), 1);

        // Entering idle wait releases recycled VRAM slots while keeping host RAM cache.
        pool.release_vram();
        assert_eq!(pool.recycled_len(), 0);
        assert_eq!(live_vram.load(Ordering::SeqCst), 0);
        assert_eq!(pool.parked_len(), 1);

        // Tool-wait turn (max_recycled = 0) parks to host RAM and drops VRAM immediately.
        let slot2 = MockVramSlot::alloc(&live_vram);
        assert_eq!(live_vram.load(Ordering::SeqCst), 1);
        pool.park_snapshot(
            vec![10, 20, 30],
            64,
            MockParked { id: "tool_wait" },
            slot2,
            0,
        );
        assert_eq!(pool.parked_len(), 2);
        assert_eq!(pool.recycled_len(), 0);
        assert_eq!(live_vram.load(Ordering::SeqCst), 0);

        // Follow-up turn restores the parked tool-wait prefix into a fresh slot.
        let (restored, reused) = pool
            .restore_prefix(
                &[10, 20, 30, 40],
                || Ok::<_, ()>(MockVramSlot::alloc(&live_vram)),
                |parked, mut slot: MockVramSlot| {
                    slot.restored_from = Some(parked.id);
                    Ok(slot)
                },
            )
            .expect("restore ok")
            .expect("prefix hit");
        assert_eq!(reused, 3);
        assert_eq!(restored.restored_from, Some("tool_wait"));
        assert_eq!(live_vram.load(Ordering::SeqCst), 1);
        drop(restored);
        assert_eq!(live_vram.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn run_main_worker_triggers_idle_wait_after_tool_calls_before_followup() {
        use std::sync::atomic::AtomicUsize;
        struct IdleTrackingSession {
            idle_waits: Arc<AtomicUsize>,
            turns: usize,
        }

        impl SlotSession for IdleTrackingSession {
            fn model_id(&self) -> &str {
                "mock-cuda"
            }

            fn backend_name(&self) -> &'static str {
                "mock"
            }

            fn context_limit(&self) -> usize {
                2048
            }

            fn on_idle_wait(&mut self) {
                self.idle_waits.fetch_add(1, Ordering::SeqCst);
            }

            fn execute_generate(
                &mut self,
                _job: &GenerateJob,
                _cancel: &AtomicBool,
                _emit: &mut dyn FnMut(StreamEvent),
            ) -> Result<GenerateOutcome, ApiError> {
                self.turns += 1;
                let stop_reason = if self.turns == 1 { "tool_calls" } else { "eos" };
                Ok(GenerateOutcome {
                    model: "mock-cuda".to_string(),
                    backend: "mock".to_string(),
                    text: "ok".to_string(),
                    reasoning: String::new(),
                    tool_calls: Vec::new(),
                    stop_reason,
                    input_tokens: 10,
                    cached_tokens: if self.turns > 1 { 8 } else { 0 },
                    output_tokens: 1,
                    reasoning_tokens: 0,
                    prompt_tps: 100.0,
                    gen_tps: 50.0,
                })
            }

            fn execute_decide(&mut self, _job: &DecideJob) -> Result<DecideOutcome, ApiError> {
                unreachable!()
            }
        }

        struct IdleTrackingLoader(Arc<AtomicUsize>);
        impl SlotLoader for IdleTrackingLoader {
            fn load(
                &self,
                _model_id: &str,
                _path: &Path,
                _opts: &ServeLoadOpts,
            ) -> Result<Box<dyn SlotSession>, ApiError> {
                Ok(Box::new(IdleTrackingSession {
                    idle_waits: Arc::clone(&self.0),
                    turns: 0,
                }))
            }
        }

        let idle_waits = Arc::new(AtomicUsize::new(0));
        let loader: Arc<dyn SlotLoader> = Arc::new(IdleTrackingLoader(Arc::clone(&idle_waits)));
        let status = Arc::new(RwLock::new(SlotStatusSnapshot::default()));
        let (tx, rx) = mpsc::sync_channel::<WorkerCommand>(4);
        let (ready_tx, ready_rx) = mpsc::sync_channel(1);

        let handle = std::thread::spawn(move || {
            run_main_worker(
                stub_opts(),
                BTreeMap::new(),
                None,
                None,
                loader,
                status,
                rx,
                ready_tx,
            );
        });
        ready_rx.recv().expect("ready").expect("init ok");

        let target = ResolvedModel {
            id: "mock-cuda".to_string(),
            path: PathBuf::from("mock.mcf"),
        };
        let make_turn_job = || {
            let mut job = make_job("hi");
            job.model = Some("mock-cuda".to_string());
            job.final_only = true;
            job
        };

        let (ev_tx1, mut ev_rx1) = tokio_mpsc::channel(4);
        tx.send(WorkerCommand::Generate {
            target: target.clone(),
            job: make_turn_job(),
            started: Arc::new(AtomicBool::new(false)),
            cancel: Arc::new(AtomicBool::new(false)),
            tx: ev_tx1,
        })
        .expect("send turn 1");
        let Some(StreamEvent::Done(out1)) = ev_rx1.blocking_recv() else {
            panic!("expected Done on turn 1");
        };
        assert_eq!(out1.stop_reason, "tool_calls");

        let deadline = Instant::now() + Duration::from_secs(1);
        while idle_waits.load(Ordering::SeqCst) == 0 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        let waits_after_tool = idle_waits.load(Ordering::SeqCst);
        assert!(
            waits_after_tool >= 1,
            "expected on_idle_wait after tool_calls turn"
        );

        let (ev_tx2, mut ev_rx2) = tokio_mpsc::channel(4);
        tx.send(WorkerCommand::Generate {
            target,
            job: make_turn_job(),
            started: Arc::new(AtomicBool::new(false)),
            cancel: Arc::new(AtomicBool::new(false)),
            tx: ev_tx2,
        })
        .expect("send turn 2");
        let Some(StreamEvent::Done(out2)) = ev_rx2.blocking_recv() else {
            panic!("expected Done on turn 2");
        };
        assert_eq!(out2.stop_reason, "eos");
        assert_eq!(out2.cached_tokens, 8);

        drop(tx);
        handle.join().expect("join worker");
    }

    #[test]
    fn slot_pool_applies_per_model_opts_aliases_and_sampling_defaults() {
        block_on(async {
            let dir =
                std::env::temp_dir().join(format!("mantle-serve-profiles-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("mkdir");
            let base_path = dir.join("base.mcf");
            let draft_path = dir.join("draft.mcf");
            std::fs::write(&base_path, b"stub").expect("write");
            std::fs::write(&draft_path, b"stub").expect("write");

            let mut catalog = ModelCatalog::new(Some(dir.clone()));
            catalog
                .register_alias("base-draft".to_string(), base_path.clone())
                .expect("alias");
            let catalog = Arc::new(catalog);

            let mut draft_opts = stub_opts();
            draft_opts.draft_model = Some(draft_path);
            let mut model_opts = BTreeMap::new();
            model_opts.insert("base-draft".to_string(), draft_opts);

            let mut model_sampling = BTreeMap::new();
            model_sampling.insert(
                "base-draft".to_string(),
                SamplerOverrides {
                    temperature: Some(0.6),
                    top_k: Some(20),
                    min_p: Some(0.05),
                    ..SamplerOverrides::default()
                },
            );

            let loader = Arc::new(MockLoader::new());
            let pool = SlotPool::start(
                SlotPoolConfig {
                    main_opts: stub_opts(),
                    model_opts,
                    model_sampling,
                    default_sampling: SamplerOverrides {
                        temperature: Some(0.9),
                        ..SamplerOverrides::default()
                    },
                    preload_model: None,
                    decide_opts: None,
                    decide_model: None,
                    idle_unload: None,
                    queue_limit: 4,
                },
                Arc::clone(&catalog),
                Arc::clone(&loader) as Arc<dyn SlotLoader>,
            )
            .expect("start");

            let mut s1 = pool
                .generate(GenerateJob {
                    model: Some("base".to_string()),
                    ..GenerateJob::default()
                })
                .expect("gen base");
            while s1.next_event().await.is_some() {}

            let mut s2 = pool
                .generate(GenerateJob {
                    model: Some("base-draft".to_string()),
                    sampling: SamplerOverrides {
                        temperature: Some(0.2),
                        ..SamplerOverrides::default()
                    },
                    ..GenerateJob::default()
                })
                .expect("gen alias");
            while s2.next_event().await.is_some() {}

            let loads = loader.recorded_loads.lock().unwrap().clone();
            assert_eq!(loads.len(), 2);
            assert_eq!(loads[0].0, "base");
            assert!(loads[0].1.draft_model.is_none());
            assert_eq!(loads[1].0, "base-draft");
            assert!(loads[1].1.draft_model.is_some());

            let jobs = loader.recorded_jobs.lock().unwrap().clone();
            assert_eq!(jobs.len(), 2);
            assert_eq!(jobs[0].sampling.temperature, Some(0.9));
            assert_eq!(jobs[1].sampling.temperature, Some(0.2));
            assert_eq!(jobs[1].sampling.top_k, Some(20));
            assert_eq!(jobs[1].sampling.min_p, Some(0.05));
            assert_eq!(pool.draft_model_for("base-draft").as_deref(), Some("draft"));

            pool.shutdown();
            let _ = std::fs::remove_dir_all(&dir);
        });
    }
}
