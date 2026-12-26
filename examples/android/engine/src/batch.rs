use std::collections::{HashMap, VecDeque};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender, SyncSender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use jni::objects::{GlobalRef, JObject, JString, JValue};
use jni::sys::{jint, jlong, jstring};
use jni::{JNIEnv, JavaVM};
use mantle_app::stops::stop_tokens_for_resolved;
use mantle_app::template::resolve::prompt_template;
use mantle_app::template::{Engine as TemplateEngine, Message, RenderOptions};
use mantle_decoding::gen_config::{GenDefaults, parse_hf_generation_defaults};
use mantle_decoding::sampler::Sampler;
use mantle_engine::batch_decode::{ContinuousBatcher, PrefixCache, SequenceState};
use mantle_engine::forward::Model as DenseModel;
use mantle_engine::generate::TokenStream;
use mantle_engine::kv::KvDtype;
use mantle_engine::loader::{LoadOptions, load_model_from_set, open_container_set};
use mantle_tokenizer::Tokenizer;
use mantle_tokenizer::from_mcf::{TokenizerPaths, TokenizerSource, load_tokenizer_source};
use mcf::SectionType;
use serde_json::{Value, json};

use super::{NoThinkingStream, TokenizerCodec, flush_answer, push_answer, sampler_config};

pub enum Command {
    GenerateBatch {
        requests: Vec<BatchRequest>,
        reply: SyncSender<Result<String, String>>,
    },
    Shutdown,
}

pub struct BatchRequest {
    pub index: usize,
    pub messages: Vec<Message>,
    pub max_tokens: i64,
    pub temperature: f32,
    pub cancel: Arc<AtomicBool>,
    pub listener: GlobalRef,
}

pub struct BatchHandle {
    tx: Sender<Command>,
    active: Mutex<HashMap<usize, Arc<AtomicBool>>>,
    call_lock: Mutex<()>,
    join: Mutex<Option<JoinHandle<()>>>,
    context_limit: usize,
}

struct BatchEngine {
    batcher: ContinuousBatcher,
    tokenizer: Arc<Tokenizer>,
    template: String,
    arch: String,
    gen_defaults: GenDefaults,
    stop_tokens: Vec<i32>,
    prefix_cache: PrefixCache,
    context_limit: usize,
    max_batch: usize,
}

struct ActiveSeq {
    request: BatchRequest,
    seq: SequenceState,
    sampler: Sampler,
    context: Vec<i32>,
    next_tok: i32,
    limit: usize,
    generated: usize,
    prompt_len: usize,
    prefilled: usize,
    prompt_duration: Duration,
    gen_start: Instant,
    stream: TokenStream,
    output: String,
    filter: NoThinkingStream,
}

impl BatchEngine {
    fn load(path: &str, max_context: usize, requested_batch: usize) -> Result<Self, String> {
        let label = path.to_string();
        let set = mcf::ContainerSet::map(path).map_err(|err| format!("open {path}: {err}"))?;
        let primary = set.primary();
        let opened =
            open_container_set(&set, &label).map_err(|err| format!("open {path}: {err}"))?;
        let arch = opened.spec.name.clone();
        let (tokenizer, tok_cfg) = match load_tokenizer_source(primary, &TokenizerPaths::default())
            .map_err(|err| err.to_string())?
        {
            TokenizerSource::Hf {
                tokenizer_json,
                tokenizer_config,
            } => (
                Tokenizer::from_slices(&tokenizer_json, &tokenizer_config)
                    .map_err(|err| err.to_string())?,
                tokenizer_config,
            ),
            TokenizerSource::Tiktoken {
                tiktoken_model,
                tokenizer_config,
            } => (
                Tokenizer::from_tiktoken(&tiktoken_model, &tokenizer_config)
                    .map_err(|err| err.to_string())?,
                tokenizer_config,
            ),
        };
        let tokenizer = Arc::new(tokenizer);
        let gen_bytes = primary
            .read_metadata_section(SectionType::HF_GENERATION_CONFIG_JSON)
            .map_err(|err| err.to_string())?
            .unwrap_or_default();
        let gen_defaults = parse_hf_generation_defaults(&gen_bytes);
        let hf_cfg = primary
            .read_metadata_section(SectionType::HF_CONFIG_JSON)
            .map_err(|err| err.to_string())?
            .unwrap_or_default();
        let template = prompt_template(None, &tok_cfg, &hf_cfg, &arch)
            .template
            .clone();
        let load_opts = LoadOptions {
            build_quant_cache: true,
            cache_q8: false,
            cache_type: KvDtype::F16,
            disable_swa: false,
            load_mtp: false,
        };
        let instance = load_model_from_set(&set, &label, max_context, &load_opts)
            .map_err(|err| format!("load {path}: {err}"))?;
        let context_limit = instance.max_context;
        let model = DenseModel::new(instance).map_err(|err| err.to_string())?;
        let batcher = ContinuousBatcher::new(model).map_err(|err| err.to_string())?;
        let available = batcher.max_batch();
        if available == 0 {
            return Err("continuous batching is unavailable for this model".to_string());
        }
        let max_batch = available.min(requested_batch.clamp(1, 4));
        let stop_tokens =
            stop_tokens_for_resolved(&tokenizer, &gen_defaults, &tok_cfg, &hf_cfg, &arch, None);
        let prefix_cache = PrefixCache::new(context_limit.min(1024));
        Ok(Self {
            batcher,
            tokenizer,
            template,
            arch,
            gen_defaults,
            stop_tokens,
            prefix_cache,
            context_limit,
            max_batch,
        })
    }

    fn render(&self, messages: &[Message]) -> Result<String, String> {
        let bos = self
            .tokenizer
            .bos_id()
            .map(|id| self.tokenizer.token_string(id))
            .unwrap_or_default();
        let eos = self
            .tokenizer
            .eos_id()
            .map(|id| self.tokenizer.token_string(id))
            .unwrap_or_default();
        let rendered = mantle_app::template::render(&RenderOptions {
            template: &self.template,
            arch: &self.arch,
            bos_token: bos,
            eos_token: eos,
            add_bos: self.tokenizer.add_bos(),
            add_generation_prompt: true,
            disable_thinking: true,
            messages,
            tools: &[],
            today: None,
            reasoning_effort: None,
            engine: TemplateEngine::Auto,
        })
        .map_err(|err| err.to_string())?;
        if !rendered.matched {
            return Err("no chat template matched this model".to_string());
        }
        Ok(rendered.output)
    }

    fn admit(&mut self, request: BatchRequest) -> Result<ActiveSeq, String> {
        let rendered = self.render(&request.messages)?;
        let ids = self
            .tokenizer
            .encode(&rendered)
            .map_err(|err| err.to_string())?
            .into_iter()
            .map(|id| id as i32)
            .collect::<Vec<_>>();
        let prompt_len = ids.len();
        if prompt_len >= self.context_limit {
            return Err(format!(
                "prompt is {prompt_len} tokens; the loaded context limit is {}",
                self.context_limit
            ));
        }
        let room = self.context_limit - prompt_len;
        let limit = (request.max_tokens.max(0) as usize).min(room);
        let prompt_start = Instant::now();
        let (mut seq, reused) = match self.prefix_cache.seed(self.batcher.model(), &ids) {
            Some((seq, reused)) => (seq, reused),
            None => (SequenceState::new(self.batcher.model()), 0),
        };
        let mut logits =
            ContinuousBatcher::prefill_on(self.batcher.model_mut(), &mut seq, &ids[reused..])
                .map_err(|err| err.to_string())?;
        self.prefix_cache
            .observe(self.batcher.model(), &seq, &ids, reused);
        let prompt_duration = prompt_start.elapsed();
        let prefilled = prompt_len - reused;
        let mut sampler = Sampler::new(sampler_config(
            &self.gen_defaults,
            Some(request.temperature),
        ));
        let mut filter = NoThinkingStream::new(&self.tokenizer, &self.arch, &rendered)?;
        filter.process_logits(&mut logits, &ids);
        let next_tok = sampler.sample(&mut logits, &ids, &self.stop_tokens) as i32;
        filter.observe_token(next_tok);
        Ok(ActiveSeq {
            request,
            seq,
            sampler,
            context: ids,
            next_tok,
            limit,
            generated: 0,
            prompt_len,
            prefilled,
            prompt_duration,
            gen_start: Instant::now(),
            stream: TokenStream::default(),
            output: String::new(),
            filter,
        })
    }

    fn run(&mut self, env: &mut JNIEnv, rx: Receiver<Command>) {
        while let Ok(command) = rx.recv() {
            match command {
                Command::Shutdown => break,
                Command::GenerateBatch { requests, reply } => {
                    let result = catch_unwind(AssertUnwindSafe(|| self.run_batch(env, requests)))
                        .unwrap_or_else(|_| Err("native batch panic".to_string()));
                    let _ = reply.send(result);
                }
            }
        }
    }

    fn run_batch(
        &mut self,
        env: &mut JNIEnv,
        requests: Vec<BatchRequest>,
    ) -> Result<String, String> {
        let request_count = requests.len();
        let mut results: Vec<Option<Value>> = (0..request_count).map(|_| None).collect();
        let mut pending: VecDeque<BatchRequest> = requests.into();
        let mut active: Vec<ActiveSeq> = Vec::new();
        let codec = TokenizerCodec(Arc::clone(&self.tokenizer));

        while !pending.is_empty() || !active.is_empty() {
            while active.len() < self.max_batch {
                let Some(request) = pending.pop_front() else {
                    break;
                };
                let index = request.index;
                if request.cancel.load(Ordering::Relaxed) {
                    results[index] = Some(error_value(index, "cancelled"));
                    continue;
                }
                match self.admit(request) {
                    Ok(sequence) => {
                        let request_index = sequence.request.index;
                        let listener = sequence.request.listener.clone();
                        match call_batch_on_start(env, &listener, request_index) {
                            Ok(()) => active.push(sequence),
                            Err(err) => {
                                results[request_index] = Some(error_value(request_index, &err))
                            }
                        }
                    }
                    Err(err) => results[index] = Some(error_value(index, &err)),
                }
            }
            if active.is_empty() {
                continue;
            }

            let mut step_tokens = Vec::new();
            let mut index = 0;
            while index < active.len() {
                let reason = {
                    let sequence = &active[index];
                    if sequence.request.cancel.load(Ordering::Relaxed) {
                        Some("cancelled")
                    } else if sequence.generated >= sequence.limit {
                        Some("length")
                    } else if self.stop_tokens.contains(&sequence.next_tok) {
                        Some("eos")
                    } else {
                        None
                    }
                };
                if let Some(reason) = reason {
                    let mut sequence = active.swap_remove(index);
                    let request_index = sequence.request.index;
                    results[request_index] = Some(self.finish(
                        &mut sequence,
                        env,
                        reason == "cancelled",
                        (reason != "cancelled").then_some(reason),
                    ));
                    continue;
                }

                let sequence = &mut active[index];
                let request_index = sequence.request.index;
                let listener = sequence.request.listener.clone();
                let mut callback_error = None;
                let push_result = {
                    let ActiveSeq {
                        stream,
                        output,
                        filter,
                        next_tok,
                        ..
                    } = sequence;
                    let NoThinkingStream { splitter, .. } = filter;
                    stream.push(&codec, *next_tok, &mut |chunk| {
                        if let Err(err) = push_answer(splitter, chunk, output, &mut |text| {
                            call_batch_on_delta(env, &listener, request_index, text)
                        }) {
                            callback_error = Some(err);
                        }
                    })
                };
                if let Err(err) = push_result {
                    active.swap_remove(index);
                    results[request_index] = Some(error_value(request_index, &err));
                    continue;
                }
                if let Some(err) = callback_error {
                    active.swap_remove(index);
                    results[request_index] = Some(error_value(request_index, &err));
                    continue;
                }
                sequence.context.push(sequence.next_tok);
                sequence.generated += 1;
                step_tokens.push(sequence.next_tok);
                index += 1;
            }

            if step_tokens.is_empty() {
                continue;
            }
            let logits = {
                let mut sequences: Vec<&mut SequenceState> = active
                    .iter_mut()
                    .map(|sequence| &mut sequence.seq)
                    .collect();
                self.batcher.step_batch(&mut sequences, &step_tokens)
            };
            match logits {
                Ok(mut rows) => {
                    for (sequence, logits) in active.iter_mut().zip(rows.iter_mut()) {
                        sequence.filter.process_logits(logits, &sequence.context);
                        sequence.next_tok =
                            sequence
                                .sampler
                                .sample(logits, &sequence.context, &self.stop_tokens)
                                as i32;
                        sequence.filter.observe_token(sequence.next_tok);
                    }
                }
                Err(err) => {
                    let message = err.to_string();
                    for sequence in active.drain(..) {
                        results[sequence.request.index] =
                            Some(error_value(sequence.request.index, &message));
                    }
                }
            }
        }

        let values = (0..request_count)
            .map(|index| {
                results[index]
                    .take()
                    .unwrap_or_else(|| error_value(index, "batch request did not run"))
            })
            .collect();
        Ok(Value::Array(values).to_string())
    }

    fn finish(
        &self,
        sequence: &mut ActiveSeq,
        env: &mut JNIEnv,
        cancelled: bool,
        stop_reason: Option<&str>,
    ) -> Value {
        let request_index = sequence.request.index;
        let listener = sequence.request.listener.clone();
        let mut callback_error = None;
        {
            let ActiveSeq {
                stream,
                output,
                filter,
                ..
            } = sequence;
            let NoThinkingStream { splitter, .. } = filter;
            stream.finish(&mut |chunk| {
                if let Err(err) = push_answer(splitter, chunk, output, &mut |text| {
                    call_batch_on_delta(env, &listener, request_index, text)
                }) {
                    callback_error = Some(err);
                }
            });
            if callback_error.is_none()
                && let Err(err) = flush_answer(splitter, output, &mut |text| {
                    call_batch_on_delta(env, &listener, request_index, text)
                })
            {
                callback_error = Some(err);
            }
        }
        let generation_seconds = sequence.gen_start.elapsed().as_secs_f64();
        let gen_tps = if generation_seconds > 0.0 {
            sequence.generated as f64 / generation_seconds
        } else {
            0.0
        };
        let prompt_seconds = sequence.prompt_duration.as_secs_f64();
        let prompt_tps = if prompt_seconds > 0.0 {
            sequence.prefilled as f64 / prompt_seconds
        } else {
            0.0
        };
        let mut result = json!({
            "index": request_index,
            "text": sequence.output,
            "promptTokens": sequence.prompt_len,
            "cachedTokens": sequence.prompt_len - sequence.prefilled,
            "genTokens": sequence.generated,
            "genTps": gen_tps,
            "promptTps": prompt_tps,
            "cancelled": cancelled || callback_error.is_some(),
            "stopReason": stop_reason,
        });
        if let Some(err) = callback_error {
            result["error"] = Value::String(err);
        }
        result
    }
}

fn call_batch_on_start(env: &mut JNIEnv, listener: &GlobalRef, index: usize) -> Result<(), String> {
    env.call_method(
        listener.as_obj(),
        "onStart",
        "(I)V",
        &[JValue::Int(index as i32)],
    )
    .map(|_| ())
    .map_err(|err| {
        let _ = env.exception_clear();
        err.to_string()
    })
}

fn call_batch_on_delta(
    env: &mut JNIEnv,
    listener: &GlobalRef,
    index: usize,
    text: &str,
) -> Result<(), String> {
    let text = env.new_string(text).map_err(|err| err.to_string())?;
    env.call_method(
        listener.as_obj(),
        "onDelta",
        "(ILjava/lang/String;)V",
        &[JValue::Int(index as i32), JValue::Object(&text)],
    )
    .map(|_| ())
    .map_err(|err| {
        let _ = env.exception_clear();
        err.to_string()
    })
}

fn error_value(index: usize, message: &str) -> Value {
    json!({"index": index, "error": message, "cancelled": message == "cancelled"})
}

pub fn spawn(
    path: String,
    max_context: usize,
    max_batch: usize,
    vm: JavaVM,
) -> Result<BatchHandle, String> {
    let (setup_tx, setup_rx) = mpsc::sync_channel::<Result<(usize, usize), String>>(1);
    let (tx, rx) = mpsc::channel::<Command>();
    let join = std::thread::Builder::new()
        .name("mantle-batch-engine".to_string())
        .spawn(move || {
            let mut engine = match BatchEngine::load(&path, max_context, max_batch) {
                Ok(engine) => {
                    let setup = (engine.context_limit, engine.max_batch);
                    let _ = setup_tx.send(Ok(setup));
                    engine
                }
                Err(err) => {
                    let _ = setup_tx.send(Err(err));
                    return;
                }
            };
            let mut attached = match vm.attach_current_thread() {
                Ok(attached) => attached,
                Err(err) => {
                    let _ = setup_tx.send(Err(format!("could not attach to the JVM: {err}")));
                    return;
                }
            };
            let env: &mut JNIEnv = &mut attached;
            engine.run(env, rx);
        })
        .map_err(|err| err.to_string())?;
    let (context_limit, max_batch) = setup_rx
        .recv()
        .map_err(|_| "model loader thread exited".to_string())??;
    let _ = max_batch;
    Ok(BatchHandle {
        tx,
        active: Mutex::new(HashMap::new()),
        call_lock: Mutex::new(()),
        join: Mutex::new(Some(join)),
        context_limit,
    })
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_example_mantle_engine_MantleNative_loadModelBatch(
    mut env: JNIEnv,
    _this: JObject,
    path: JString,
    max_context: jint,
    max_batch: jint,
) -> jlong {
    let result = catch_unwind(AssertUnwindSafe(|| -> Result<jlong, String> {
        let path: String = env.get_string(&path).map_err(|err| err.to_string())?.into();
        let vm = env.get_java_vm().map_err(|err| err.to_string())?;
        let handle = spawn(
            path,
            usize::try_from(max_context.max(0)).unwrap_or(0),
            usize::try_from(max_batch.max(1)).unwrap_or(1),
            vm,
        )?;
        Ok(Box::into_raw(Box::new(handle)) as jlong)
    }));
    match result {
        Ok(Ok(ptr)) => ptr,
        Ok(Err(err)) => {
            throw(&mut env, &err);
            0
        }
        Err(_) => {
            throw(&mut env, "native panic while loading the batch model");
            0
        }
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_example_mantle_engine_MantleNative_generateBatch(
    mut env: JNIEnv,
    _this: JObject,
    handle: jlong,
    requests_json: JString,
    listener: JObject,
) -> jstring {
    let result = catch_unwind(AssertUnwindSafe(|| -> Result<String, String> {
        if handle == 0 {
            return Err("batch model is not loaded".to_string());
        }
        let handle = unsafe { &*(handle as *const BatchHandle) };
        let _call_guard = handle
            .call_lock
            .lock()
            .map_err(|_| "batch call lock is poisoned".to_string())?;
        let requests_json: String = env
            .get_string(&requests_json)
            .map_err(|err| err.to_string())?
            .into();
        let values: Vec<Value> = serde_json::from_str(&requests_json)
            .map_err(|err| format!("bad batch requests: {err}"))?;
        let listener = env
            .new_global_ref(&listener)
            .map_err(|err| err.to_string())?;
        let mut requests = Vec::with_capacity(values.len());
        let mut cancels = Vec::with_capacity(values.len());
        for (index, value) in values.into_iter().enumerate() {
            let messages: Vec<Message> = serde_json::from_value(
                value
                    .get("messages")
                    .cloned()
                    .unwrap_or(Value::Array(Vec::new())),
            )
            .map_err(|err| format!("bad messages at {index}: {err}"))?;
            let max_tokens = value
                .get("maxTokens")
                .and_then(Value::as_i64)
                .unwrap_or(512);
            let temperature = value
                .get("temperature")
                .and_then(Value::as_f64)
                .unwrap_or(0.6) as f32;
            let cancel = Arc::new(AtomicBool::new(false));
            cancels.push((index, Arc::clone(&cancel)));
            requests.push(BatchRequest {
                index,
                messages,
                max_tokens: if max_tokens <= 0 { 512 } else { max_tokens },
                temperature,
                cancel,
                listener: listener.clone(),
            });
        }
        {
            let mut active = handle
                .active
                .lock()
                .map_err(|_| "batch active lock is poisoned".to_string())?;
            for (index, cancel) in cancels {
                active.insert(index, cancel);
            }
        }
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        let send_result = handle.tx.send(Command::GenerateBatch {
            requests,
            reply: reply_tx,
        });
        if let Err(err) = send_result {
            if let Ok(mut active) = handle.active.lock() {
                active.clear();
            }
            return Err(format!("batch engine thread has stopped: {err}"));
        }
        let result = reply_rx
            .recv()
            .map_err(|_| "batch engine thread stopped during generation".to_string());
        if let Ok(mut active) = handle.active.lock() {
            active.clear();
        }
        result?
    }));
    match result {
        Ok(Ok(json)) => match env.new_string(&json) {
            Ok(text) => text.into_raw(),
            Err(err) => {
                throw(&mut env, &err.to_string());
                std::ptr::null_mut()
            }
        },
        Ok(Err(err)) => {
            throw(&mut env, &err);
            std::ptr::null_mut()
        }
        Err(_) => {
            throw(&mut env, "native panic while generating a batch");
            std::ptr::null_mut()
        }
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_example_mantle_engine_MantleNative_cancelBatch(
    _env: JNIEnv,
    _this: JObject,
    handle: jlong,
    request_index: jint,
) {
    if handle == 0 {
        return;
    }
    let handle = unsafe { &*(handle as *const BatchHandle) };
    let Ok(active) = handle.active.lock() else {
        return;
    };
    if request_index < 0 {
        for cancel in active.values() {
            cancel.store(true, Ordering::SeqCst);
        }
    } else if let Some(cancel) = active.get(&(request_index as usize)) {
        cancel.store(true, Ordering::SeqCst);
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_example_mantle_engine_MantleNative_contextLimitBatch(
    _env: JNIEnv,
    _this: JObject,
    handle: jlong,
) -> jint {
    if handle == 0 {
        return 0;
    }
    let handle = unsafe { &*(handle as *const BatchHandle) };
    handle.context_limit as jint
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_example_mantle_engine_MantleNative_freeModelBatch(
    _env: JNIEnv,
    _this: JObject,
    handle: jlong,
) {
    if handle == 0 {
        return;
    }
    let handle = unsafe { Box::from_raw(handle as *mut BatchHandle) };
    if let Ok(active) = handle.active.lock() {
        for cancel in active.values() {
            cancel.store(true, Ordering::SeqCst);
        }
    }
    let _ = handle.tx.send(Command::Shutdown);
    if let Ok(mut join) = handle.join.lock()
        && let Some(thread) = join.take()
    {
        let _ = thread.join();
    }
}

fn throw(env: &mut JNIEnv, message: &str) {
    let _ = env.throw_new("java/lang/RuntimeException", message);
}
