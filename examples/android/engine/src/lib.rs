//! JNI bridge between the Android sample app and `mantle-engine`.
//!
//! Sessions are `!Send`, so each loaded model owns a dedicated OS thread.
//! Kotlin blocks on `generate` from an IO dispatcher and receives streamed
//! text through `onDelta`; `cancel` sets the flag the engine checks at each
//! token.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Sender, SyncSender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use jni::JNIEnv;
use jni::JavaVM;
use jni::objects::{GlobalRef, JObject, JString, JValue};
use jni::sys::{jfloat, jint, jlong, jstring};

use mantle_app::template::resolve::prompt_template;
use mantle_app::template::{Engine as TemplateEngine, Message, RenderOptions};
use mantle_decoding::gen_config::{GenDefaults, build_stop_tokens, parse_hf_generation_defaults};
use mantle_decoding::sampler::{Sampler, SamplerConfig};
use mantle_engine::generate::Decoder;
use mantle_engine::kv::KvDtype;
use mantle_engine::loader::{LoadOptions, load_model_from_set, open_container_set};
use mantle_engine::runner::Runner;
use mantle_engine::session::{Encoder, Session};
use mantle_tokenizer::Tokenizer;
use mantle_tokenizer::from_mcf::{TokenizerPaths, TokenizerSource, load_tokenizer_source};
use mcf::SectionType;

/// Tokenizer-backed codec for the engine's streaming decoder and prompt encoder.
struct TokenizerCodec(Arc<Tokenizer>);

impl Decoder for TokenizerCodec {
    fn decode(&self, ids: &[i32]) -> Result<String, String> {
        let ids: Vec<u32> = ids.iter().map(|&id| id as u32).collect();
        self.0.decode(&ids).map_err(|err| err.to_string())
    }

    fn decode_token_bytes(&self, id: i32) -> Result<Vec<u8>, String> {
        self.0
            .decode_bytes(&[id as u32])
            .map_err(|err| err.to_string())
    }

    fn vocab_size(&self) -> Option<usize> {
        Some(self.0.decoder_len())
    }
}

impl Encoder for TokenizerCodec {
    fn encode(&self, text: &str) -> Result<Vec<i32>, String> {
        self.0
            .encode(text)
            .map(|ids| ids.into_iter().map(|id| id as i32).collect())
            .map_err(|err| err.to_string())
    }
}

struct Engine {
    session: Session<Runner, TokenizerCodec>,
    tokenizer: Arc<Tokenizer>,
    template: String,
    arch: String,
    gen_defaults: GenDefaults,
    context_limit: usize,
}

enum Command {
    Generate {
        messages: Vec<Message>,
        max_tokens: i64,
        temperature: f32,
        cancel: Arc<AtomicBool>,
        listener: GlobalRef,
        reply: SyncSender<Result<String, String>>,
    },
    Shutdown,
}

/// Opaque pointer handed to Kotlin as a `jlong`.
struct Handle {
    tx: Sender<Command>,
    active: Mutex<Option<Arc<AtomicBool>>>,
    context_limit: usize,
    join: Mutex<Option<JoinHandle<()>>>,
}

fn sampler_config(gen_defaults: &GenDefaults, temperature: Option<f32>) -> SamplerConfig {
    SamplerConfig {
        seed: 0,
        temperature: temperature
            .or(gen_defaults.temperature.map(|v| v as f32))
            .unwrap_or(0.8),
        top_k: gen_defaults.top_k.map(|v| v as i32).unwrap_or(40),
        top_p: gen_defaults.top_p.map(|v| v as f32).unwrap_or(0.95),
        min_p: 0.0,
        repeat_penalty: gen_defaults
            .repetition_penalty
            .map(|v| v as f32)
            .unwrap_or(1.1),
        repeat_last_n: 0,
    }
}

/// EOS plus any single-token turn-end marker named by the chat template.
fn stop_tokens_for(tokenizer: &Tokenizer, gen_defaults: &GenDefaults, tok_cfg: &[u8]) -> Vec<i32> {
    let eos = tokenizer.eos_id().map(|id| id as i32).unwrap_or(-1);
    let mut stops = build_stop_tokens(eos, &gen_defaults.eos_token_ids);
    const TURN_END_MARKERS: &[&str] = &[
        "<|im_end|>",
        "<|eot_id|>",
        "<end_of_turn>",
        "<|turn_end|>",
        "<|end|>",
        "<|return|>",
        "</s>",
    ];
    let Some(template) = serde_json::from_slice::<serde_json::Value>(tok_cfg)
        .ok()
        .and_then(|v| v.get("chat_template")?.as_str().map(str::to_string))
    else {
        return stops;
    };
    let specials = tokenizer.special_tokens();
    for &marker in TURN_END_MARKERS {
        if !template.contains(marker) || !specials.iter().any(|s| s == marker) {
            continue;
        }
        if let Ok(ids) = tokenizer.encode_raw(marker)
            && ids.len() == 1
        {
            let id = ids[0] as i32;
            if !stops.contains(&id) {
                stops.push(id);
            }
        }
    }
    stops
}

fn load_engine(path: &str, max_context: usize) -> Result<Engine, String> {
    let label = path.to_string();
    let set = mcf::ContainerSet::map(path).map_err(|err| format!("open {path}: {err}"))?;
    let primary = set.primary();
    let opened = open_container_set(&set, &label).map_err(|err| format!("open {path}: {err}"))?;
    let arch = opened.spec.name.clone();
    let (tokenizer, tok_cfg) = match load_tokenizer_source(primary, &TokenizerPaths::default())
        .map_err(|e| e.to_string())?
    {
        TokenizerSource::Hf {
            tokenizer_json,
            tokenizer_config,
        } => (
            Tokenizer::from_slices(&tokenizer_json, &tokenizer_config)
                .map_err(|e| e.to_string())?,
            tokenizer_config,
        ),
        TokenizerSource::Tiktoken {
            tiktoken_model,
            tokenizer_config,
        } => (
            Tokenizer::from_tiktoken(&tiktoken_model, &tokenizer_config)
                .map_err(|e| e.to_string())?,
            tokenizer_config,
        ),
    };
    let gen_bytes = primary
        .read_metadata_section(SectionType::HF_GENERATION_CONFIG_JSON)
        .map_err(|e| e.to_string())?
        .unwrap_or_default();
    let gen_defaults = parse_hf_generation_defaults(&gen_bytes);
    let hf_cfg = primary
        .read_metadata_section(SectionType::HF_CONFIG_JSON)
        .map_err(|e| e.to_string())?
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
    let runner = Runner::load(instance).map_err(|err| format!("load {path}: {err}"))?;
    let tokenizer = Arc::new(tokenizer);
    let stop_tokens = stop_tokens_for(&tokenizer, &gen_defaults, &tok_cfg);
    let codec = TokenizerCodec(Arc::clone(&tokenizer));
    let sampler = Sampler::new(sampler_config(&gen_defaults, None));
    let session = Session::new(runner, sampler, codec, stop_tokens);
    Ok(Engine {
        session,
        tokenizer,
        template,
        arch,
        gen_defaults,
        context_limit,
    })
}

fn render_prompt(engine: &Engine, messages: &[Message]) -> Result<String, String> {
    let bos = engine
        .tokenizer
        .bos_id()
        .map(|id| engine.tokenizer.token_string(id))
        .unwrap_or_default();
    let eos = engine
        .tokenizer
        .eos_id()
        .map(|id| engine.tokenizer.token_string(id))
        .unwrap_or_default();
    let rendered = mantle_app::template::render(&RenderOptions {
        template: &engine.template,
        arch: &engine.arch,
        bos_token: bos,
        eos_token: eos,
        add_bos: engine.tokenizer.add_bos(),
        add_generation_prompt: true,
        disable_thinking: false,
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

/// Runs one turn and returns a JSON summary. Streamed chunks go to `emit`.
fn run_turn(
    engine: &mut Engine,
    messages: &[Message],
    max_tokens: i64,
    temperature: f32,
    cancel: &AtomicBool,
    emit: &mut dyn FnMut(&str) -> Result<(), String>,
) -> Result<String, String> {
    let prompt = render_prompt(engine, messages)?;
    let prompt_tokens = engine
        .tokenizer
        .encode(&prompt)
        .map_err(|err| err.to_string())?
        .len();
    if prompt_tokens >= engine.context_limit {
        return Err(format!(
            "prompt is {prompt_tokens} tokens; the loaded context limit is {}",
            engine.context_limit
        ));
    }
    let sampler = Sampler::new(sampler_config(&engine.gen_defaults, Some(temperature)));
    engine.session.set_sampler(sampler);
    let mut callback_error = None;
    let outcome = {
        let mut stream = |chunk: &str| {
            if callback_error.is_some() {
                return;
            }
            if let Err(err) = emit(chunk) {
                cancel.store(true, Ordering::SeqCst);
                callback_error = Some(err);
            }
        };
        engine
            .session
            .generate(&prompt, max_tokens, Some(cancel), Some(&mut stream))
    };
    if let Some(err) = callback_error {
        return Err(format!("stream callback failed: {err}"));
    }
    let result = outcome.map_err(|err| err.to_string())?;
    let stats = result.stats;
    let gen_secs = stats.generation_duration.as_secs_f64();
    let prompt_secs = stats.prompt_duration.as_secs_f64();
    let gen_tps = if gen_secs > 0.0 {
        stats.tokens_generated as f64 / gen_secs
    } else {
        0.0
    };
    let prompt_tps = if prompt_secs > 0.0 {
        stats.prompt_tokens as f64 / prompt_secs
    } else {
        0.0
    };
    let cancelled = stats.cancelled || cancel.load(Ordering::Relaxed);
    Ok(serde_json::json!({
        "text": result.generated_text,
        "promptTokens": stats.prompt_tokens,
        "genTokens": stats.tokens_generated,
        "genTps": gen_tps,
        "promptTps": prompt_tps,
        "cancelled": cancelled,
    })
    .to_string())
}

fn call_on_delta(env: &mut JNIEnv, listener: &JObject, text: &str) -> Result<(), String> {
    let jtext = env.new_string(text).map_err(|e| e.to_string())?;
    match env.call_method(
        listener,
        "onDelta",
        "(Ljava/lang/String;)V",
        &[JValue::Object(&jtext)],
    ) {
        Ok(_) => Ok(()),
        Err(err) => {
            let _ = env.exception_clear();
            Err(err.to_string())
        }
    }
}

fn spawn_engine(path: String, max_context: usize, vm: JavaVM) -> Result<Handle, String> {
    let (setup_tx, setup_rx) = mpsc::sync_channel::<Result<usize, String>>(1);
    let (tx, rx) = mpsc::channel::<Command>();
    let join = std::thread::Builder::new()
        .name("mantle-engine".to_string())
        .spawn(move || {
            let mut engine = match load_engine(&path, max_context) {
                Ok(engine) => {
                    let _ = setup_tx.send(Ok(engine.context_limit));
                    engine
                }
                Err(err) => {
                    let _ = setup_tx.send(Err(err));
                    return;
                }
            };
            let mut guard = vm.attach_current_thread().ok();
            while let Ok(command) = rx.recv() {
                match command {
                    Command::Shutdown => break,
                    Command::Generate {
                        messages,
                        max_tokens,
                        temperature,
                        cancel,
                        listener,
                        reply,
                    } => {
                        let result = match guard.as_mut() {
                            Some(attached) => {
                                let env: &mut JNIEnv = attached;
                                let mut emit =
                                    |chunk: &str| call_on_delta(env, listener.as_obj(), chunk);
                                run_turn(
                                    &mut engine,
                                    &messages,
                                    max_tokens,
                                    temperature,
                                    &cancel,
                                    &mut emit,
                                )
                            }
                            None => Err("could not attach to the JVM".to_string()),
                        };
                        let _ = reply.send(result);
                    }
                }
            }
        })
        .map_err(|err| err.to_string())?;
    let context_limit = setup_rx
        .recv()
        .map_err(|_| "model loader thread exited".to_string())??;
    Ok(Handle {
        tx,
        active: Mutex::new(None),
        context_limit,
        join: Mutex::new(Some(join)),
    })
}

fn throw(env: &mut JNIEnv, message: &str) {
    let _ = env.throw_new("java/lang/RuntimeException", message);
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_example_mantle_engine_MantleNative_loadModel(
    mut env: JNIEnv,
    _this: JObject,
    path: JString,
    max_context: jint,
) -> jlong {
    let result = catch_unwind(AssertUnwindSafe(|| -> Result<jlong, String> {
        let path: String = env.get_string(&path).map_err(|e| e.to_string())?.into();
        let vm = env.get_java_vm().map_err(|e| e.to_string())?;
        let max_context = usize::try_from(max_context.max(0)).unwrap_or(0);
        let handle = spawn_engine(path, max_context, vm)?;
        Ok(Box::into_raw(Box::new(handle)) as jlong)
    }));
    match result {
        Ok(Ok(ptr)) => ptr,
        Ok(Err(err)) => {
            throw(&mut env, &err);
            0
        }
        Err(_) => {
            throw(&mut env, "native panic while loading the model");
            0
        }
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_example_mantle_engine_MantleNative_generate(
    mut env: JNIEnv,
    _this: JObject,
    handle: jlong,
    messages_json: JString,
    max_tokens: jint,
    temperature: jfloat,
    listener: JObject,
) -> jstring {
    let result = catch_unwind(AssertUnwindSafe(|| -> Result<String, String> {
        if handle == 0 {
            return Err("model is not loaded".to_string());
        }
        let handle = unsafe { &*(handle as *const Handle) };
        let messages_json: String = env
            .get_string(&messages_json)
            .map_err(|e| e.to_string())?
            .into();
        let messages: Vec<Message> =
            serde_json::from_str(&messages_json).map_err(|e| format!("bad messages: {e}"))?;
        let max_tokens = i64::from(if max_tokens <= 0 { 512 } else { max_tokens });
        let listener = env.new_global_ref(&listener).map_err(|e| e.to_string())?;
        let cancel = Arc::new(AtomicBool::new(false));
        *handle
            .active
            .lock()
            .map_err(|_| "engine lock is poisoned".to_string())? = Some(Arc::clone(&cancel));
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        handle
            .tx
            .send(Command::Generate {
                messages,
                max_tokens,
                temperature,
                cancel,
                listener,
                reply: reply_tx,
            })
            .map_err(|_| "engine thread has stopped".to_string())?;
        let result = reply_rx
            .recv()
            .map_err(|_| "engine thread stopped during generation".to_string())?;
        if let Ok(mut active) = handle.active.lock() {
            *active = None;
        }
        result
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
            throw(&mut env, "native panic while generating");
            std::ptr::null_mut()
        }
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_example_mantle_engine_MantleNative_contextLimit(
    _env: JNIEnv,
    _this: JObject,
    handle: jlong,
) -> jint {
    if handle == 0 {
        return 0;
    }
    let handle = unsafe { &*(handle as *const Handle) };
    handle.context_limit as jint
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_example_mantle_engine_MantleNative_cancel(
    _env: JNIEnv,
    _this: JObject,
    handle: jlong,
) {
    if handle == 0 {
        return;
    }
    let handle = unsafe { &*(handle as *const Handle) };
    if let Ok(active) = handle.active.lock()
        && let Some(flag) = active.as_ref()
    {
        flag.store(true, Ordering::SeqCst);
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_example_mantle_engine_MantleNative_freeModel(
    _env: JNIEnv,
    _this: JObject,
    handle: jlong,
) {
    if handle == 0 {
        return;
    }
    let handle = unsafe { Box::from_raw(handle as *mut Handle) };
    if let Ok(active) = handle.active.lock()
        && let Some(flag) = active.as_ref()
    {
        flag.store(true, Ordering::SeqCst);
    }
    let _ = handle.tx.send(Command::Shutdown);
    if let Ok(mut join) = handle.join.lock()
        && let Some(thread) = join.take()
    {
        let _ = thread.join();
    }
    drop(handle);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn temperature_override_beats_generation_defaults() {
        let defaults = GenDefaults {
            temperature: Some(0.2),
            top_k: Some(7),
            top_p: Some(0.5),
            repetition_penalty: Some(1.3),
            ..Default::default()
        };
        let from_defaults = sampler_config(&defaults, None);
        assert_eq!(from_defaults.temperature, 0.2);
        assert_eq!(from_defaults.top_k, 7);
        let overridden = sampler_config(&defaults, Some(0.9));
        assert_eq!(overridden.temperature, 0.9);
        assert_eq!(overridden.top_p, 0.5);
    }

    #[test]
    fn loads_and_streams_from_a_local_model() {
        let path = "/work/models/mcf/LFM3-1.7B.k4.mcf";
        if !std::path::Path::new(path).exists() {
            return;
        }
        let mut engine = load_engine(path, 512).expect("load model");
        let messages = vec![Message {
            role: "user".to_string(),
            content: Some(mantle_app::template::Value::String("Say hi.".to_string())),
            ..Default::default()
        }];
        let mut streamed = String::new();
        let cancel = AtomicBool::new(false);
        let json = run_turn(&mut engine, &messages, 16, 0.0, &cancel, &mut |chunk| {
            streamed.push_str(chunk);
            Ok(())
        })
        .expect("generate");
        let value: serde_json::Value = serde_json::from_str(&json).expect("json");
        assert!(!streamed.is_empty(), "no streamed text in {json}");
        assert_eq!(value["text"].as_str(), Some(streamed.as_str()));
    }
}
