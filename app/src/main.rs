//! The `mantle` binary.
//!
//! `run` loads an MCF container, resolves and renders the chat template,
//! tokenizes, generates and streams the text out; `benchmark` runs the same
//! pipeline without rendering. The other commands (inspect, pack, quantize,
//! config, trace) are separate units.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::{ArgMatches, Args, CommandFactory, FromArgMatches, Parser, Subcommand};
use mantle_decoding::gen_config::{GenDefaults, build_stop_tokens, parse_hf_generation_defaults};
use mantle_decoding::reasoning::Splitter;
use mantle_decoding::sampler::{Sampler, SamplerConfig};
use mantle_engine::dspark::load_dspark_for_target;
use mantle_engine::generate::{Decoder as GenDecoder, Generator, Model as GenModel};
use mantle_engine::kv::KvDtype;
use mantle_engine::loader::{LoadOptions, load_model};
use mantle_engine::multimodal::MediaInput;
use mantle_engine::runner::Runner;
use mantle_tokenizer::Tokenizer;
use mantle_tokenizer::from_mcf::{TokenizerPaths, load_tokenizer_bytes};
use mcf::{File, SectionType};

mod allocate;
mod benchmark;
mod compare;
mod config;
mod human;
mod inspect;
mod pack;
mod paths;
mod probe;
mod quantize;
mod show;
mod style;
mod text;
mod trace;
use mantle_app::template::resolve::resolve_chat_template;
use mantle_app::template::{
    Engine as TemplateEngine, Message, RenderOptions as TemplateOptions, Value, effort_note,
    load_messages_json, load_tools_json,
};

#[derive(Parser, Debug)]
#[command(
    name = "mantle",
    version,
    about = "Model execution from MCF containers"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

/// Coalesce an argument that a command accepts both positionally and by flag.
///
/// Both forms reach the same struct field's value; giving both is an error so
/// neither silently wins. `None` means nobody supplied it, which is only an
/// error where the command needs the value.
pub(crate) fn either<T>(
    command: &str,
    positional: Option<T>,
    flag: Option<T>,
    flag_name: &str,
) -> Result<Option<T>, String> {
    match (positional, flag) {
        (Some(_), Some(_)) => Err(format!(
            "{command}: give the value once, positionally or with --{flag_name}"
        )),
        (positional, flag) => Ok(positional.or(flag)),
    }
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Run a model from an MCF container
    Run(Box<RunArgs>),
    /// Inspect the contents of an .mcf container
    Inspect(inspect::InspectArgs),
    /// Quantise an existing .mcf
    #[command(alias = "quant")]
    Quantize(quantize::QuantizeArgs),
    /// Measure what each candidate quantisation costs every tensor, for
    /// allocation
    Probe(probe::ProbeArgs),
    /// Choose one quantisation method per tensor under a byte budget
    #[command(alias = "alloc")]
    Allocate(allocate::AllocateArgs),
    /// Pack a Safetensors model directory into a single .mcf file
    /// (compressed-tensors pack-quantized checkpoints import as gq* without
    /// re-quantizing)
    Pack(pack::PackArgs),
    /// Run standardized performance benchmarks
    #[command(alias = "bench")]
    Benchmark(benchmark::BenchmarkArgs),
    /// Compare a model's next-token distributions with a reference model over
    /// a text (KL, top-1 agreement, perplexity)
    #[command(alias = "cmp")]
    Compare(compare::CompareArgs),
    /// Show high-level metadata for an .mcf model
    Show(show::ShowArgs),
    /// List available MCF models
    #[command(name = "list-models", alias = "ls", alias = "models")]
    ListModels(show::ListModelsArgs),
    /// Manage global mantle configuration
    Config(config::ConfigArgs),
    /// Trace prompt activations for runtime debugging
    Trace(Box<trace::TraceArgs>),
    /// Print version information
    Version,
}

/// Arguments for `mantle run`.
#[derive(Args, Debug)]
struct RunArgs {
    /// Path to the .mcf model
    #[arg(index = 1, value_name = "MODEL")]
    model_pos: Option<PathBuf>,

    /// Path to the .mcf model (same argument as the positional)
    #[arg(short = 'm', long = "model")]
    model: Option<PathBuf>,

    /// Path to directory containing .mcf models
    #[arg(long = "models-path", alias = "path", env = "MANTLE_MODELS_DIR")]
    models_path: Option<String>,

    /// User prompt
    #[arg(index = 2, value_name = "PROMPT")]
    prompt_pos: Option<String>,

    /// User prompt (same argument as the positional)
    #[arg(long, default_value = "")]
    prompt: String,

    /// Optional system message
    #[arg(long)]
    system: Option<String>,

    /// Maximum tokens to generate; -1 means until a stop token
    #[arg(short = 'n', long = "steps", default_value_t = 128)]
    steps: i64,

    /// Loop passes for a looped model; defaults to the checkpoint's count
    #[arg(long = "loops")]
    loops: Option<usize>,

    /// Sampling temperature; 0 is greedy
    #[arg(long = "temp", alias = "temperature")]
    temperature: Option<f32>,

    /// Top-k cut-off
    #[arg(long = "top-k", alias = "top_k")]
    top_k: Option<i32>,

    /// Top-p cut-off
    #[arg(long = "top-p", alias = "top_p")]
    top_p: Option<f32>,

    /// Repetition penalty
    #[arg(long = "repeat-penalty", alias = "repeat_penalty")]
    repeat_penalty: Option<f32>,

    /// Sampling seed
    #[arg(long, default_value_t = 0)]
    seed: i64,

    /// Maximum context; 0 uses the model maximum
    #[arg(
        short = 'c',
        long = "max-context",
        visible_aliases = ["max-ctx", "ctx"],
        env = "MANTLE_MAX_CONTEXT",
        default_value_t = 4096
    )]
    max_context: usize,

    /// Execution backend. `auto` takes CUDA when the binary was built with it,
    /// a device is present and the model fits the device path, else CPU; `cuda`
    /// requires a device but falls back to CPU for architectures with no device
    /// path.
    #[arg(long = "backend", env = "MANTLE_BACKEND", default_value = "auto", value_parser = ["auto", "cpu", "cuda"])]
    backend: String,

    /// KV cache type (`f32`, `f16`, or `q8` on CPU; `f16` for `f32`/`f16` or `q8` on CUDA)
    #[arg(long = "cache-type", default_value = "f32", value_parser = ["f32", "f16", "q8"])]
    cache_type: String,

    /// Disable sliding-window attention clamping and use full-context KV caches
    #[arg(long = "no-swa")]
    no_swa: bool,

    /// Send the prompt to the model without a chat template
    #[arg(long = "no-template")]
    no_template: bool,

    /// Print the prompt token ids
    #[arg(long = "show-tokens")]
    show_tokens: bool,

    /// Reasoning budget: -1 unrestricted, 0 suppresses reasoning, N caps it
    #[arg(long = "reasoning-budget", default_value_t = -1)]
    reasoning_budget: i32,

    /// Reasoning effort for the model's template: a level (`minimal`, `low`,
    /// `medium`, `high`, `xhigh`, `max`) or a number. A template that wants the
    /// other kind is coerced, and says so.
    #[arg(long = "reasoning-effort", alias = "effort", value_name = "LEVEL")]
    reasoning_effort: Option<String>,

    /// Render the template as if thinking were disabled, for models whose
    /// template declares `enable_thinking`.
    #[arg(long = "no-thinking", alias = "no-reasoning")]
    no_thinking: bool,

    /// Reasoning format: "auto" splits <think> blocks, "none" prints raw text
    #[arg(long = "reasoning-format", default_value = "auto")]
    reasoning_format: String,

    /// Override the tokenizer.json path
    #[arg(long = "tokenizer-json")]
    tokenizer_json: Option<PathBuf>,

    /// Override the tokenizer_config.json path
    #[arg(long = "tokenizer-config")]
    tokenizer_config: Option<PathBuf>,

    /// Chat template override: template text or a path to a .jinja file
    #[arg(long = "chat-template")]
    chat_template: Option<String>,

    /// DSpark draft MCF; enables speculative decoding against it
    #[arg(long = "draft-model", env = "MANTLE_DRAFT_MODEL")]
    draft_model: Option<PathBuf>,

    /// Draft block length; 0 uses the draft config's block_size
    #[arg(long = "draft-tokens", default_value_t = 0)]
    draft_tokens: usize,

    /// Confidence threshold for accepting a drafted token the target rejects; 0 is exact rejection sampling
    #[arg(long = "draft-confidence", default_value_t = 0.0)]
    draft_confidence: f64,

    /// Path to an image (PNG/JPEG) to attach to the prompt; repeatable
    #[arg(long = "image")]
    image: Vec<PathBuf>,

    /// Path to a video: a directory of frame images (sorted by name) or one image file, attached as a video; repeatable
    #[arg(long = "video")]
    video: Vec<PathBuf>,

    /// Path to a WAV clip (16 kHz mono/stereo, 16-bit PCM or 32-bit float) to attach to the prompt; repeatable
    #[arg(long = "audio")]
    audio: Vec<PathBuf>,

    /// Path to a JSON file of chat messages (array or {"messages": [...]})
    #[arg(long = "messages-json")]
    messages_json: Option<PathBuf>,

    /// Path to a JSON file of tool definitions (array or {"tools": [...]})
    #[arg(long = "tools-json")]
    tools_json: Option<PathBuf>,
}

struct TokenizerDecoder<'a>(&'a Tokenizer);

impl GenDecoder for TokenizerDecoder<'_> {
    fn decode(&self, ids: &[i32]) -> Result<String, String> {
        let ids: Vec<u32> = ids.iter().map(|&id| id as u32).collect();
        self.0.decode(&ids).map_err(|err| err.to_string())
    }

    fn vocab_size(&self) -> Option<usize> {
        Some(self.0.decoder_len())
    }
}

fn main() {
    let matches = Cli::command().get_matches();
    let cli = Cli::from_arg_matches(&matches).unwrap_or_else(|err| err.exit());
    let result: Result<(), Box<dyn std::error::Error>> = match cli.command {
        Commands::Run(args) => {
            let run_matches = matches.subcommand_matches("run").expect("run matches");
            run(*args, run_matches)
        }
        Commands::Inspect(args) => inspect::run(args),
        Commands::Quantize(args) => quantize::run(args).map_err(Into::into),
        Commands::Probe(args) => probe::run(args),
        Commands::Allocate(args) => allocate::run(args),
        Commands::Pack(args) => pack::run(args).map_err(Into::into),
        Commands::Benchmark(args) => benchmark::run(args),
        Commands::Compare(args) => compare::run(args),
        Commands::Show(args) => show::run_show(args),
        Commands::ListModels(args) => show::run_list_models(args),
        Commands::Config(args) => config::run(args),
        Commands::Trace(args) => {
            let trace_matches = matches.subcommand_matches("trace").expect("trace matches");
            trace::run(*args, trace_matches)
        }
        Commands::Version => {
            show::run_version();
            Ok(())
        }
    };
    if let Err(err) = result {
        if err.is::<inspect::Exit>() {
            eprintln!("{err}");
        } else {
            eprintln!("mantle: {err}");
        }
        std::process::exit(1);
    }
}

/// Where to load the model: the flags `run` and `benchmark` share.
pub(crate) struct BackendRequest<'a> {
    pub(crate) model: &'a Path,
    pub(crate) tokenizer_paths: &'a TokenizerPaths,
    pub(crate) backend: &'a str,
    pub(crate) max_context: usize,
    /// The reason this request has no device path, if it has none.
    pub(crate) cpu_only: Option<&'static str>,
}

/// What both commands need once the container is open.
pub(crate) struct Prepared {
    pub(crate) engine: Engine,
    pub(crate) tokenizer: Tokenizer,
    pub(crate) gen_defaults: GenDefaults,
    pub(crate) tok_cfg: Vec<u8>,
    pub(crate) hf_cfg: Vec<u8>,
    pub(crate) arch: String,
}

/// Loads the model on the requested backend and copies out the tokenizer
/// bytes, the generation defaults and the two config sections.
pub(crate) fn prepare_model(
    req: BackendRequest<'_>,
    load_opts: &LoadOptions,
) -> Result<Prepared, Box<dyn std::error::Error>> {
    let engine = load_engine(&req, load_opts)?;
    let arch = engine.arch().to_string();
    let container = File::map(req.model)?;
    let (tok_json, tok_cfg) = load_tokenizer_bytes(&container, req.tokenizer_paths)?;
    let tokenizer = Tokenizer::from_slices(&tok_json, &tok_cfg)?;
    let gen_bytes = container
        .section(SectionType::HF_GENERATION_CONFIG_JSON)
        .map(|s| container.read_section(s))
        .transpose()?
        .unwrap_or_default();
    let gen_defaults = parse_hf_generation_defaults(&gen_bytes);
    let hf_cfg = container
        .section(SectionType::HF_CONFIG_JSON)
        .map(|s| container.read_section(s))
        .transpose()?
        .unwrap_or_default();
    Ok(Prepared {
        engine,
        tokenizer,
        gen_defaults,
        tok_cfg,
        hf_cfg,
        arch,
    })
}

/// Resolve `run`'s model and prompt from either form, leaving the prompt set.
fn coalesce_run(cli: &mut RunArgs) -> Result<PathBuf, Box<dyn std::error::Error>> {
    cli.prompt = cli
        .prompt_pos
        .take()
        .unwrap_or_else(|| std::mem::take(&mut cli.prompt));
    either("run", cli.model_pos.take(), cli.model.take(), "model")?
        .ok_or_else(|| "run: missing the model path (positionally, or with --model)".into())
}

fn run(mut cli: RunArgs, matches: &ArgMatches) -> Result<(), Box<dyn std::error::Error>> {
    let cfg = config::load_config();
    config::apply_run_config(&mut cli, &cfg, |id| config::was_set(matches, id));
    let model = coalesce_run(&mut cli)?;
    let model_flag = model.to_string_lossy();
    let model = paths::resolve_model_path(Some(&model_flag), cli.models_path.as_deref())?;
    let media = load_media(&cli)?;

    let cache_type = kv_dtype(&cli.cache_type);
    let load_opts = LoadOptions {
        build_quant_cache: true,
        cache_q8: false,
        cache_type,
        disable_swa: cli.no_swa,
    };
    let tokenizer_paths = TokenizerPaths {
        tokenizer_json: cli.tokenizer_json.clone(),
        tokenizer_config: cli.tokenizer_config.clone(),
    };
    let Prepared {
        engine,
        tokenizer,
        gen_defaults,
        tok_cfg,
        hf_cfg,
        arch,
    } = prepare_model(
        BackendRequest {
            model: &model,
            tokenizer_paths: &tokenizer_paths,
            backend: &cli.backend,
            max_context: cli.max_context,
            cpu_only: cpu_only(&cli),
        },
        &load_opts,
    )?;

    let messages = build_messages(&cli, &media)?;
    let tools = match &cli.tools_json {
        Some(path) => load_tools_json(path)?,
        None => Vec::new(),
    };

    // A template the engine cannot evaluate still renders through a ported
    // renderer, and the prompt then differs from the model's own: say so.
    mantle_app::template::set_fallback_reporter(|err| {
        style::warning(&format!(
            "model template could not be evaluated ({err}); rendered with the ported renderer instead."
        ))
    });
    let (prompt_text, display) = if cli.no_template {
        let raw = if !cli.prompt.is_empty() {
            cli.prompt.clone()
        } else if cli.messages_json.is_some() {
            last_user_text(&messages)?
        } else {
            cli.prompt.clone()
        };
        (raw, Default::default())
    } else {
        let rendered = render_messages_prompt(
            &messages,
            &tools,
            &cli.prompt,
            &tokenizer,
            &tok_cfg,
            &hf_cfg,
            &arch,
            cli.chat_template.as_deref(),
            cli.reasoning_effort.as_deref(),
            cli.no_thinking,
        )?;
        if let Some(warning) = rendered.warning {
            style::warning(&warning);
        }
        (rendered.text, rendered.display)
    };

    // A template with a thinking switch ends the generation prompt with the open
    // tag (`template/render_chatml.rs`), so the splitter starts inside the
    // block. Without a template there is no such tag even though a model may
    // still close one; the splitter then treats the close tag as framing.
    let prompt_opened_thinking = prompt_text
        .trim_end()
        .to_ascii_lowercase()
        .ends_with("<think>");
    let token_ids: Vec<u32> = tokenizer.encode(&prompt_text)?;
    if cli.show_tokens {
        // A diagnostic: it must not land in a redirected answer.
        style::diagnostic(&format!(
            "Input tokens ({}): {token_ids:?}",
            token_ids.len()
        ));
    }
    let tokens: Vec<i32> = token_ids.iter().map(|&id| id as i32).collect();

    let sampler = Sampler::new(sampler_config(&cli, &cfg, &gen_defaults));

    let stop = build_stop_tokens(
        tokenizer.eos_id().map(|id| id as i32).unwrap_or(-1),
        &gen_defaults.eos_token_ids,
    );

    let decoder = TokenizerDecoder(&tokenizer);
    // A single arm without the `cuda` feature; the match is the cfg seam.
    #[allow(clippy::infallible_destructuring_match)]
    let instance = match engine {
        Engine::Cpu(instance) => instance,
        #[cfg(feature = "cuda")]
        Engine::Cuda(device) => {
            return generate(
                &cli,
                Generator::new(*device, sampler, decoder, stop),
                &tokens,
                prompt_opened_thinking,
                arch.clone(),
                display.clone(),
                None,
            );
        }
    };

    // The towers encode on the CPU, so the media path is resolved here, before
    // the instance moves into a driver.
    let expanded = if media.is_empty() {
        None
    } else {
        let mut encode_text = |text: &str| {
            tokenizer
                .encode(text)
                .map(|ids| ids.into_iter().map(|id| id as i32).collect::<Vec<i32>>())
                .map_err(|err| err.to_string())
        };
        Some(mantle_engine::multimodal::expand_prompt(
            &instance,
            &media,
            &tokens,
            &mut encode_text,
        )?)
    };
    let (prompt_tokens, embeds) = match &expanded {
        Some(expanded) => {
            if cli.show_tokens {
                println!(
                    "Expanded tokens ({}): {:?}",
                    expanded.tokens.len(),
                    expanded.tokens
                );
            }
            (expanded.tokens.as_slice(), Some(expanded.embeds.as_slice()))
        }
        None => (tokens.as_slice(), None),
    };

    match &cli.draft_model {
        Some(draft) => {
            let model = load_dspark_for_target(
                *instance,
                draft,
                &load_opts,
                cli.draft_tokens,
                cli.draft_confidence,
            )?;
            generate(
                &cli,
                Generator::new(model, sampler, decoder, stop),
                prompt_tokens,
                prompt_opened_thinking,
                arch.clone(),
                display.clone(),
                embeds,
            )
        }
        None => {
            let passes = cli
                .loops
                .unwrap_or_else(|| instance.config.loop_passes_max.max(1));
            let model = Runner::load_with_passes(*instance, passes)?;
            generate(
                &cli,
                Generator::new(model, sampler, decoder, stop),
                prompt_tokens,
                prompt_opened_thinking,
                arch.clone(),
                display.clone(),
                embeds,
            )
        }
    }
}

/// Why a run has no device backend, when it has none.
///
/// Media prompts are refused on the device rather than run as text: the towers
/// and the embedding splice are CPU paths.
fn cpu_only(cli: &RunArgs) -> Option<&'static str> {
    if cli.draft_model.is_some() {
        return Some("--draft-model runs on the CPU backend only");
    }
    if !cli.image.is_empty() || !cli.video.is_empty() || !cli.audio.is_empty() {
        return Some("media prompts run on the CPU backend only");
    }
    None
}

/// Reads the media the flags name, in flag order.
fn load_media(cli: &RunArgs) -> Result<MediaInput, Box<dyn std::error::Error>> {
    let mut media = MediaInput::default();
    for path in &cli.image {
        media.images.push(
            std::fs::read(path)
                .map_err(|error| format!("read image {}: {error}", path.display()))?,
        );
    }
    for path in &cli.video {
        media.videos.push(
            video_frames(path)
                .map_err(|error| format!("load video {}: {error}", path.display()))?,
        );
    }
    for path in &cli.audio {
        media.audio.push(
            std::fs::read(path)
                .map_err(|error| format!("read audio {}: {error}", path.display()))?,
        );
    }
    Ok(media)
}

/// Reads a video: a directory of frame images sorted by name, or a single image
/// file as a one-frame video.
fn video_frames(path: &Path) -> Result<Vec<Vec<u8>>, Box<dyn std::error::Error>> {
    if !path.is_dir() {
        return Ok(vec![std::fs::read(path)?]);
    }
    let mut names: Vec<String> = Vec::new();
    for entry in std::fs::read_dir(path)? {
        let entry = entry?;
        if entry.file_type()?.is_dir() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().to_string();
        let lowered = name.to_ascii_lowercase();
        if [".png", ".jpg", ".jpeg"]
            .iter()
            .any(|suffix| lowered.ends_with(suffix))
        {
            names.push(name);
        }
    }
    names.sort();
    if names.is_empty() {
        return Err(format!("no image frames in {}", path.display()).into());
    }
    names
        .iter()
        .map(|name| std::fs::read(path.join(name)).map_err(Into::into))
        .collect()
}

/// The sampler a run starts with: the flag, else the model's
/// `generation_config`, else Go's default.
///
/// `min_p` is the one sampling key `run` takes from the config file. Go applies
/// it inline under an `IsSet("min-p")` guard, after the `ResolveRequest` that
/// discards the config's temperature, top-k, top-p and repeat penalty.
fn sampler_config(
    cli: &RunArgs,
    cfg: &config::Config,
    gen_defaults: &GenDefaults,
) -> SamplerConfig {
    SamplerConfig {
        seed: cli.seed,
        temperature: cli
            .temperature
            .or(gen_defaults.temperature.map(|v| v as f32))
            .unwrap_or(0.8),
        top_k: cli
            .top_k
            .or(gen_defaults.top_k.map(|v| v as i32))
            .unwrap_or(40),
        top_p: cli
            .top_p
            .or(gen_defaults.top_p.map(|v| v as f32))
            .unwrap_or(0.95),
        min_p: cfg.min_p.map(|v| v as f32).unwrap_or_default(),
        repeat_penalty: cli
            .repeat_penalty
            .or(gen_defaults.repetition_penalty.map(|v| v as f32))
            .unwrap_or(1.1),
        ..Default::default()
    }
}

/// The model a run executes on, chosen once before the prompt is built.
enum Engine {
    Cpu(Box<mantle_engine::runtime::Instance>),
    #[cfg(feature = "cuda")]
    Cuda(Box<mantle_cuda::DeviceModel>),
}

impl Engine {
    fn arch(&self) -> &str {
        match self {
            Engine::Cpu(instance) => &instance.config.arch,
            #[cfg(feature = "cuda")]
            Engine::Cuda(device) => device.arch(),
        }
    }
}

enum CudaLoadError {
    /// The model architecture or layer features have no device path.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    Unsupported(String),
    /// Binary built without CUDA, no GPU/driver, VRAM exhausted, or load error.
    Failed(Box<dyn std::error::Error>),
}

/// Decide whether a CUDA load error falls back to the CPU or aborts loading.
///
/// Per ADR-015, a model outside the device subset (`Unsupported`) explains why
/// on stderr and runs on the CPU even under `--backend cuda`. Hard build,
/// device, memory and container errors (`Failed`) remain errors under
/// `--backend cuda` and fall back to the CPU under `--backend auto`.
fn resolve_cuda_fallback(
    backend: &str,
    cuda_built: bool,
    error: CudaLoadError,
) -> Result<Option<String>, Box<dyn std::error::Error>> {
    let label = if backend == "cuda" { "cuda" } else { "auto" };
    match error {
        CudaLoadError::Unsupported(reason) => {
            Ok(Some(format!("backend {label}: using CPU ({reason})")))
        }
        CudaLoadError::Failed(error) if backend == "cuda" => Err(error),
        CudaLoadError::Failed(error) => Ok(Some(match cuda_built {
            true => format!("backend {label}: using CPU ({error})"),
            // A CPU-only build cannot honour either backend, and staying silent
            // about it costs whole measurement runs that look like CPU results.
            false => format!(
                "backend {label}: this build has no CUDA (just build-cuda); \
                 running on the CPU"
            ),
        })),
    }
}

/// Resolve `--backend` and load the model on it.
///
/// Under `cuda`, models whose architecture or layer features have no device
/// path explain why on stderr and fall back to the CPU (ADR-015); build,
/// device, memory and load failures remain errors. `auto` falls back to the CPU
/// on any device error (printing the reason when CUDA is built in). DSpark
/// drafting is CPU-only.
fn load_engine(
    req: &BackendRequest<'_>,
    load_opts: &LoadOptions,
) -> Result<Engine, Box<dyn std::error::Error>> {
    let backend = req.backend.trim().to_ascii_lowercase();
    if backend == "cuda"
        && let Some(why) = req.cpu_only
    {
        return Err(why.into());
    }
    let try_cuda = match backend.as_str() {
        "cpu" => false,
        "cuda" => true,
        _ => req.cpu_only.is_none(),
    };
    if try_cuda {
        match load_cuda(req, load_opts) {
            Ok(engine) => return Ok(engine),
            Err(error) => {
                if let Some(notice) =
                    resolve_cuda_fallback(&backend, cfg!(feature = "cuda"), error)?
                {
                    eprintln!("{notice}");
                }
            }
        }
    }
    let instance = load_model(req.model, req.max_context, load_opts)?;
    Ok(Engine::Cpu(Box::new(instance)))
}

/// The `--cache-type` spellings, shared by `run` and `trace`.
fn kv_dtype(name: &str) -> KvDtype {
    match name {
        "f16" => KvDtype::F16,
        "q8" => KvDtype::Q8,
        _ => KvDtype::F32,
    }
}

#[cfg(feature = "cuda")]
fn device_kv_type(cache_type: KvDtype) -> mantle_cuda::DeviceKvType {
    match cache_type {
        KvDtype::Q8 => mantle_cuda::DeviceKvType::Q8,
        // Device caches do not have an f32 layout; the default f32 flag maps to
        // f16 on device so `--backend cuda` works without requiring `--cache-type f16`.
        KvDtype::F16 | KvDtype::F32 => mantle_cuda::DeviceKvType::F16,
    }
}

#[cfg(feature = "cuda")]
fn load_cuda(req: &BackendRequest<'_>, load_opts: &LoadOptions) -> Result<Engine, CudaLoadError> {
    use mantle_cuda::{Cuda, DeviceError, DeviceModel, DeviceOptions};
    let cuda = Cuda::new().map_err(|err| CudaLoadError::Failed(Box::new(err)))?;
    let options = DeviceOptions {
        // 0 means the model maximum, as on the CPU; the loader clamps to it.
        max_context: if req.max_context == 0 {
            usize::MAX
        } else {
            req.max_context
        },
        kv_type: device_kv_type(load_opts.cache_type),
        disable_swa: load_opts.disable_swa,
        ..DeviceOptions::default()
    };
    match DeviceModel::load(cuda, req.model, &options) {
        Ok(device) => Ok(Engine::Cuda(Box::new(device))),
        Err(DeviceError::Unsupported(reason)) => Err(CudaLoadError::Unsupported(reason)),
        Err(err) => Err(CudaLoadError::Failed(Box::new(err))),
    }
}

#[cfg(not(feature = "cuda"))]
fn load_cuda(_req: &BackendRequest<'_>, _load_opts: &LoadOptions) -> Result<Engine, CudaLoadError> {
    Err(CudaLoadError::Failed(
        "this binary was built without CUDA (cargo build --features cuda)".into(),
    ))
}

/// Why the last prompt pass ran one token at a time, if it did.
fn prefill_fallback<M: GenModel>(model: &M) -> Option<String> {
    model
        .prefill_fallback()
        .map(|reason| reason.trim().to_string())
        .filter(|reason| !reason.is_empty())
}

fn generate<M: GenModel, D: GenDecoder>(
    cli: &RunArgs,
    mut generator: Generator<M, D>,
    tokens: &[i32],
    prompt_opened_thinking: bool,
    display_arch: String,
    display: mantle_app::template::DisplayTags,
    embeds: Option<&[Option<Vec<f32>>]>,
) -> Result<(), Box<dyn std::error::Error>> {
    let started = Instant::now();
    let mut stdout = std::io::stdout();
    let reasoning_enabled = !cli.reasoning_format.eq_ignore_ascii_case("none");
    // What the template says about its own framing, else the ChatML default.
    let tags = match (&display.thinking_open, &display.thinking_close) {
        (Some(open), Some(close)) => {
            mantle_decoding::reasoning::ThinkTags::new(open.clone(), close.clone())
        }
        _ => mantle_decoding::reasoning::ThinkTags::for_arch(&display_arch),
    };
    let mut splitter = if prompt_opened_thinking {
        // The chat template ended the generation prompt with the open tag, so the
        // stream carries the reasoning and the close tag but never the open one.
        let mut splitter = Splitter::with_tags(tags);
        splitter.start_inside_thinking();
        splitter
    } else {
        Splitter::with_tags(tags)
    };
    if reasoning_enabled && cli.reasoning_budget >= 0 {
        splitter.set_reasoning_budget(cli.reasoning_budget);
    }
    let mut output = style::Output::detect().with_framing(display.framing.clone());
    let (all_tokens, stats) = {
        let mut stream = |text: &str| {
            if reasoning_enabled {
                for delta in splitter.push(text) {
                    match delta.kind {
                        mantle_decoding::reasoning::DeltaKind::Reasoning => {
                            output.reasoning(&delta.text)
                        }
                        mantle_decoding::reasoning::DeltaKind::Content => {
                            output.content(&delta.text)
                        }
                    }
                }
            } else {
                output.content(text);
            }
            let _ = stdout.flush();
        };
        let result = match embeds {
            Some(embeds) => generator.run_embeds(tokens, embeds, cli.steps, Some(&mut stream)),
            None => generator.run(tokens, cli.steps, Some(&mut stream)),
        };
        result?
    };
    if reasoning_enabled {
        for delta in splitter.flush() {
            match delta.kind {
                mantle_decoding::reasoning::DeltaKind::Reasoning => output.reasoning(&delta.text),
                mantle_decoding::reasoning::DeltaKind::Content => output.content(&delta.text),
            }
        }
    }
    output.end_thinking();
    println!();

    if let Some(reason) = prefill_fallback(generator.model()) {
        style::warning(&format!("prompt ran one token at a time: {reason}"));
    }
    let total = started.elapsed().as_secs_f64();
    let gen_secs = stats.generation_duration.as_secs_f64();
    let prompt_secs = stats.prompt_duration.as_secs_f64();
    let generated = stats.tokens_generated;
    let tps = if gen_secs > 0.0 {
        generated as f64 / gen_secs
    } else {
        0.0
    };
    let prompt_tps = if prompt_secs > 0.0 {
        stats.prompt_tokens as f64 / prompt_secs
    } else {
        0.0
    };
    let summary = style::RunSummary {
        gen_tps: tps,
        gen_tokens: generated,
        gen_secs,
        prompt_tps,
        prompt_tokens: stats.prompt_tokens,
        prompt_secs,
        total_secs: total,
        context: all_tokens.len(),
        thought_tokens: output.thought_tokens(),
    };
    output.summary(&summary);
    // The profile is opt-in through MANTLE_PROFILE; without this the counters were
    // collected and never read outside `examples/token_profile`.
    if mantle_engine::profile::enabled() {
        mantle_engine::profile::dump(generated as u64);
    }

    Ok(())
}

// The message-content seam has one parameter per input the template reads, as
// Go's `RenderPromptTemplate` call does; grouping them would only move the list.
fn build_messages(
    cli: &RunArgs,
    media: &MediaInput,
) -> Result<Vec<Message>, Box<dyn std::error::Error>> {
    if let Some(path) = &cli.messages_json {
        let mut messages = load_messages_json(path)?;
        if let Some(system) = cli.system.as_deref()
            && !messages
                .first()
                .is_some_and(|m| m.role.eq_ignore_ascii_case("system"))
        {
            messages.insert(
                0,
                Message {
                    role: "system".to_string(),
                    content: Some(Value::String(system.to_string())),
                    ..Default::default()
                },
            );
        }
        if !cli.prompt.is_empty() || !media.is_empty() {
            messages.push(Message {
                role: "user".to_string(),
                content: Some(media_content(&cli.prompt, media)),
                ..Default::default()
            });
        }
        return Ok(messages);
    }

    let mut messages = Vec::new();
    if let Some(system) = cli.system.as_deref() {
        messages.push(Message {
            role: "system".to_string(),
            content: Some(Value::String(system.to_string())),
            ..Default::default()
        });
    }
    messages.push(Message {
        role: "user".to_string(),
        content: Some(media_content(&cli.prompt, media)),
        ..Default::default()
    });
    Ok(messages)
}

fn last_user_text(messages: &[Message]) -> Result<String, String> {
    for msg in messages.iter().rev() {
        if msg.role.eq_ignore_ascii_case("user")
            && let Some(text) = msg.text()
        {
            return Ok(text.to_string());
        }
    }
    Err("no user text message found for --no-template".to_string())
}

#[allow(clippy::too_many_arguments)]
fn render_prompt(
    system: Option<&str>,
    prompt: &str,
    tokenizer: &Tokenizer,
    tok_cfg: &[u8],
    hf_cfg: &[u8],
    arch: &str,
    template_override: Option<&str>,
    media: &MediaInput,
    effort: Option<&str>,
    no_thinking: bool,
) -> Result<RenderedPrompt, Box<dyn std::error::Error>> {
    let mut messages = Vec::new();
    if let Some(system) = system {
        messages.push(Message {
            role: "system".to_string(),
            content: Some(Value::String(system.to_string())),
            ..Default::default()
        });
    }
    messages.push(Message {
        role: "user".to_string(),
        content: Some(media_content(prompt, media)),
        ..Default::default()
    });
    render_messages_prompt(
        &messages,
        &[],
        prompt,
        tokenizer,
        tok_cfg,
        hf_cfg,
        arch,
        template_override,
        effort,
        no_thinking,
    )
}

#[allow(clippy::too_many_arguments)]
fn render_messages_prompt(
    messages: &[Message],
    tools: &[Value],
    fallback_prompt: &str,
    tokenizer: &Tokenizer,
    tok_cfg: &[u8],
    hf_cfg: &[u8],
    arch: &str,
    template_override: Option<&str>,
    effort: Option<&str>,
    no_thinking: bool,
) -> Result<RenderedPrompt, Box<dyn std::error::Error>> {
    // The HF tokenizer config carries the template as a plain string on every
    // model in the corpus; a missing or non-string value means no template.
    let cfg_value: serde_json::Value = serde_json::from_slice(tok_cfg).unwrap_or_default();
    let tokenizer_template = cfg_value
        .get("chat_template")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let resolved = resolve_chat_template(
        template_override.unwrap_or(""),
        tokenizer_template,
        arch,
        hf_cfg,
    );

    let bos = tokenizer
        .bos_id()
        .map(|id| tokenizer.token_string(id).to_string())
        .unwrap_or_default();
    let eos = tokenizer
        .eos_id()
        .map(|id| tokenizer.token_string(id).to_string())
        .unwrap_or_default();

    // What the template wants to be told, and what to say when it is not what
    // the caller asked for.
    let (effort_value, effort_warning) = match effort {
        Some(requested) => {
            let (value, note) = effort_note(&resolved.template, requested);
            (Some(value), note)
        }
        None => (None, None),
    };
    let rendered = mantle_app::template::render(&TemplateOptions {
        template: &resolved.template,
        arch,
        bos_token: &bos,
        eos_token: &eos,
        add_bos: tokenizer.add_bos(),
        add_generation_prompt: true,
        disable_thinking: no_thinking,
        messages,
        tools,
        today: None,
        reasoning_effort: effort_value,
        engine: TemplateEngine::Auto,
    });
    let text = match rendered {
        Ok(r) if r.matched => r.output,
        _ => fallback_prompt.to_string(),
    };
    Ok(RenderedPrompt {
        text,
        warning: effort_warning,
        // Read from the same template the prompt came from, so a family's
        // markers are never guessed at from its name.
        display: mantle_app::template::display_tags(&resolved.template),
    })
}

/// A rendered prompt, plus what its template says about how to display the reply.
struct RenderedPrompt {
    text: String,
    warning: Option<String>,
    display: mantle_app::template::DisplayTags,
}

/// The user message's content: the prompt alone, or one block per attached
/// item followed by the text block.
///
/// The markers themselves are the template's: a chatml template renders an
/// image, video or audio block as `<|vision_start|><|image|><|vision_end|>` and
/// its siblings, which is the placeholder the engine expands.
fn media_content(prompt: &str, media: &MediaInput) -> Value {
    if media.is_empty() {
        return Value::String(prompt.to_string());
    }
    let mut blocks: Vec<Value> =
        Vec::with_capacity(media.images.len() + media.videos.len() + media.audio.len() + 1);
    let block = |kind: &str| {
        Value::Object(BTreeMap::from([(
            "type".to_string(),
            Value::String(kind.to_string()),
        )]))
    };
    for _ in &media.images {
        blocks.push(block("image"));
    }
    for _ in &media.videos {
        blocks.push(block("video"));
    }
    for _ in &media.audio {
        blocks.push(block("audio"));
    }
    blocks.push(Value::Object(BTreeMap::from([
        ("type".to_string(), Value::String("text".to_string())),
        ("text".to_string(), Value::String(prompt.to_string())),
    ])));
    Value::Array(blocks)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_args(extra: &[&str]) -> RunArgs {
        applied(extra, &config::Config::default())
    }

    #[test]
    fn run_takes_the_model_and_prompt_positionally_or_by_flag() {
        let mut positional = parse_run(&["m.mcf", "hello"]);
        let mut flagged = parse_run(&["--model", "m.mcf", "--prompt", "hello"]);
        for cli in [&mut positional, &mut flagged] {
            let model = coalesce_run(cli).expect("model");
            assert_eq!(model, PathBuf::from("m.mcf"));
            assert_eq!(cli.prompt, "hello");
        }

        let mut both = parse_run(&["--model", "m.mcf", "other.mcf"]);
        let error = coalesce_run(&mut both).expect_err("both forms must be refused");
        assert!(error.to_string().contains("give the value once"), "{error}");

        let mut neither = parse_run(&[]);
        let error = coalesce_run(&mut neither).expect_err("a missing model is an error");
        assert!(
            error.to_string().contains("missing the model path"),
            "{error}"
        );
    }

    /// `run`'s argv exactly as typed, before the positional/flag coalescing.
    fn parse_run(argv: &[&str]) -> RunArgs {
        let mut full = vec!["mantle", "run"];
        full.extend_from_slice(argv);
        let matches = Cli::command()
            .try_get_matches_from(full)
            .unwrap_or_else(|err| panic!("parse {argv:?}: {err}"));
        match Commands::from_arg_matches(&matches).expect("args") {
            Commands::Run(args) => *args,
            other => panic!("expected run, got {other:?}"),
        }
    }

    /// `run`'s args after the config file has filled in what the flags left
    /// unset, parsed the way `main` parses them so the set/unset test is the
    /// real one.
    fn applied(extra: &[&str], cfg: &config::Config) -> RunArgs {
        let mut argv = vec!["mantle", "run", "--model", "m.mcf", "--prompt", "p"];
        argv.extend_from_slice(extra);
        let matches = Cli::command().try_get_matches_from(argv).expect("parse");
        let run_matches = matches.subcommand_matches("run").expect("run matches");
        let mut args = match Commands::from_arg_matches(&matches).expect("args") {
            Commands::Run(args) => *args,
            other => panic!("expected run, got {other:?}"),
        };
        config::apply_run_config(&mut args, cfg, |id| config::was_set(run_matches, id));
        args
    }

    fn config_file() -> config::Config {
        config::Config {
            models_dir: "/cfg/models".to_string(),
            temperature: Some(0.3),
            top_k: Some(5),
            top_p: Some(0.5),
            min_p: Some(0.02),
            repeat_penalty: Some(1.3),
            max_context: Some(2048),
            steps: Some(64),
            seed: Some(7),
            backend: "cpu".to_string(),
            ..config::Config::default()
        }
    }

    #[test]
    fn a_build_without_cuda_says_so_under_auto() {
        // Silence here is how a CPU-only build's numbers get read as GPU numbers.
        let message =
            resolve_cuda_fallback("auto", false, CudaLoadError::Failed("no driver".into()))
                .expect("auto never fails")
                .expect("a CPU-only build under auto has to warn");
        assert!(message.contains("no CUDA"), "{message}");
        assert!(message.contains("using the CPU") || message.contains("running on the CPU"));
    }

    #[test]
    fn a_cuda_build_reports_the_real_failure_under_auto() {
        let message =
            resolve_cuda_fallback("auto", true, CudaLoadError::Failed("VRAM exhausted".into()))
                .expect("auto never fails")
                .expect("a device failure under auto falls back with its reason");
        assert!(message.contains("VRAM exhausted"), "{message}");
    }

    #[test]
    fn cuda_backend_aborts_when_the_build_has_cuda() {
        let result =
            resolve_cuda_fallback("cuda", true, CudaLoadError::Failed("VRAM exhausted".into()));
        assert!(
            result.is_err(),
            "an explicit cuda request must not fall back"
        );
    }

    #[test]
    fn config_values_apply_where_the_flag_was_not_set() {
        let args = applied(&[], &config_file());
        // `--models-path` carries `env = "MANTLE_MODELS_DIR"`, and an environment
        // value outranks the config file (as in Go), so this expectation depends
        // on the caller's environment. `just` loads `.env`, which sets it.
        match std::env::var("MANTLE_MODELS_DIR") {
            Ok(from_env) => assert_eq!(args.models_path.as_deref(), Some(from_env.as_str())),
            Err(_) => assert_eq!(args.models_path.as_deref(), Some("/cfg/models")),
        }
        assert_eq!(args.max_context, 2048);
        assert_eq!(args.steps, 64);
        assert_eq!(args.seed, 7);
        assert_eq!(args.backend, "cpu");
    }

    /// Go's `run` writes the config's temperature, top-k, top-p and repeat
    /// penalty and then `inference.ResolveRequest` overwrites them from the
    /// model's `generation_config`, so they never reach the sampler. `min_p` is
    /// applied inline and does. Asserting only the first half would pass on a
    /// port that dropped `min_p` too.
    #[test]
    fn config_sampling_keys_are_inert_except_min_p() {
        let cfg = config_file();
        let args = applied(&[], &cfg);
        assert_eq!(args.temperature, None);
        assert_eq!(args.top_k, None);
        assert_eq!(args.top_p, None);
        assert_eq!(args.repeat_penalty, None);

        let defaults = GenDefaults::default();
        let sampler = sampler_config(&args, &cfg, &defaults);
        assert_eq!(sampler.temperature, 0.8, "Go's default, not the config's");
        assert_eq!(sampler.top_k, 40);
        assert_eq!(sampler.top_p, 0.95);
        assert_eq!(sampler.repeat_penalty, 1.1);
        assert_eq!(sampler.min_p, 0.02, "config min_p is applied");
        assert_eq!(
            sampler_config(&args, &config::Config::default(), &defaults).min_p,
            0.0,
            "and the port's own default stands when the file has none"
        );
    }

    /// `steps`, `seed`, `max_context` and `backend` all carry defaults, so the
    /// test has to be the argument's source and not `Option::is_some`.
    #[test]
    fn an_explicit_flag_beats_the_config_file() {
        let cfg = config_file();
        assert_eq!(applied(&["-c", "512"], &cfg).max_context, 512);
        assert_eq!(applied(&["-n", "5"], &cfg).steps, 5);
        assert_eq!(applied(&["--seed", "3"], &cfg).seed, 3);
        assert_eq!(applied(&["--backend", "auto"], &cfg).backend, "auto");
        assert_eq!(
            applied(&["--models-path", "/flag/models"], &cfg)
                .models_path
                .as_deref(),
            Some("/flag/models")
        );
    }

    /// The aliases a flag answers to all count as set, which is what Go's
    /// `IsSet("temp")`, `IsSet("temperature")`, ... check.
    #[test]
    fn sampling_flags_and_their_aliases_reach_the_sampler() {
        let cfg = config_file();
        let defaults = GenDefaults::default();
        for flag in ["--temp", "--temperature"] {
            let args = applied(&[flag, "0.9"], &cfg);
            assert_eq!(
                sampler_config(&args, &cfg, &defaults).temperature,
                0.9,
                "{flag}"
            );
        }
        for flag in ["--top-k", "--top_k"] {
            let args = applied(&[flag, "9"], &cfg);
            assert_eq!(sampler_config(&args, &cfg, &defaults).top_k, 9, "{flag}");
        }
        for flag in ["--top-p", "--top_p"] {
            let args = applied(&[flag, "0.8"], &cfg);
            assert_eq!(sampler_config(&args, &cfg, &defaults).top_p, 0.8, "{flag}");
        }
        for flag in ["--repeat-penalty", "--repeat_penalty"] {
            let args = applied(&[flag, "1.9"], &cfg);
            assert_eq!(
                sampler_config(&args, &cfg, &defaults).repeat_penalty,
                1.9,
                "{flag}"
            );
        }
    }

    #[test]
    fn max_context_defaults_to_go_and_takes_its_aliases() {
        assert_eq!(run_args(&[]).max_context, 4096);
        for flag in ["-c", "--max-context", "--max-ctx", "--ctx"] {
            assert_eq!(run_args(&[flag, "512"]).max_context, 512, "{flag}");
        }
    }

    #[test]
    fn backend_is_auto_by_default_and_validated() {
        assert_eq!(run_args(&[]).backend, "auto");
        assert_eq!(run_args(&["--backend", "cpu"]).backend, "cpu");
        let argv = [
            "mantle",
            "run",
            "--model",
            "m",
            "--prompt",
            "p",
            "--backend",
            "tpu",
        ];
        assert!(Cli::try_parse_from(argv).is_err());
    }

    #[test]
    fn draft_model_refuses_an_explicit_cuda_backend() {
        let args = run_args(&["--backend", "cuda", "--draft-model", "d.mcf"]);
        let load_opts = LoadOptions::default();
        let paths = TokenizerPaths::default();
        let error = load_engine(&bench_request(&args, &paths), &load_opts)
            .err()
            .expect("must refuse");
        assert!(error.to_string().contains("CPU backend only"), "{error}");
    }

    fn bench_request<'a>(args: &'a RunArgs, paths: &'a TokenizerPaths) -> BackendRequest<'a> {
        BackendRequest {
            model: args.model.as_ref().expect("the test argv sets --model"),
            tokenizer_paths: paths,
            backend: &args.backend,
            max_context: args.max_context,
            cpu_only: cpu_only(args),
        }
    }

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn explicit_cuda_without_the_feature_says_how_to_build_it() {
        let args = run_args(&["--backend", "cuda"]);
        let paths = TokenizerPaths::default();
        let error = load_engine(&bench_request(&args, &paths), &LoadOptions::default())
            .err()
            .expect("must refuse");
        assert!(error.to_string().contains("--features cuda"), "{error}");
    }

    #[test]
    fn media_refuses_an_explicit_cuda_backend() {
        let args = run_args(&["--backend", "cuda", "--image", "a.png"]);
        let error = load_engine(
            &bench_request(&args, &TokenizerPaths::default()),
            &LoadOptions::default(),
        )
        .err()
        .expect("must refuse");
        assert!(
            error
                .to_string()
                .contains("media prompts run on the CPU backend only"),
            "{error}"
        );
    }

    /// The media flags are read and the user message becomes one block per item
    /// followed by the text block, which is what the chat template turns into
    /// the vision and audio markers.
    #[test]
    fn media_flags_build_one_block_per_item_before_the_text() {
        let args = run_args(&["--image", "i.png", "--video", "clips", "--audio", "a.wav"]);
        assert_eq!(args.image.len(), 1);
        assert_eq!(args.video.len(), 1);
        assert_eq!(args.audio.len(), 1);

        let media = MediaInput {
            images: vec![vec![1]],
            videos: vec![vec![vec![2]]],
            audio: vec![vec![3]],
        };
        let content = media_content("hi", &media);
        let blocks = content.as_array().expect("an array of content blocks");
        let kinds: Vec<&str> = blocks
            .iter()
            .map(|block| block.get("type").and_then(Value::as_str).expect("a type"))
            .collect();
        assert_eq!(kinds, ["image", "video", "audio", "text"]);
        assert_eq!(
            blocks[3].get("text"),
            Some(&Value::String("hi".to_string()))
        );
        assert_eq!(
            media_content("hi", &MediaInput::default()),
            Value::String("hi".to_string()),
            "a text-only run keeps a plain string"
        );
    }

    #[test]
    fn a_video_directory_reads_its_frames_in_name_order() {
        let dir = std::env::temp_dir().join("mantle_video_frames_test");
        std::fs::create_dir_all(&dir).expect("create the frame directory");
        for name in ["frame10.png", "frame2.PNG", "frame1.jpg", "notes.txt"] {
            std::fs::write(dir.join(name), name.as_bytes()).expect("write a frame");
        }
        let frames = video_frames(&dir).expect("read the frames");
        std::fs::remove_dir_all(&dir).ok();
        let names: Vec<String> = frames
            .iter()
            .map(|bytes| String::from_utf8(bytes.clone()).expect("utf-8"))
            .collect();
        assert_eq!(
            names,
            ["frame1.jpg", "frame10.png", "frame2.PNG"],
            "byte order of the names, image suffixes only"
        );

        let empty = std::env::temp_dir().join("mantle_video_frames_test_empty");
        std::fs::create_dir_all(&empty).expect("create the directory");
        let error = video_frames(&empty).expect_err("no frames is an error");
        std::fs::remove_dir_all(&empty).ok();
        assert!(error.to_string().contains("no image frames"), "{error}");
    }

    #[test]
    fn cuda_fallback_policy_matches_backend_and_error_kind() {
        // Unsupported architecture falls back with an explanation under both `cuda` and `auto`.
        let notice = resolve_cuda_fallback(
            "cuda",
            true,
            CudaLoadError::Unsupported("inkling2_loop looped decoder architecture".into()),
        )
        .expect("cuda unsupported must fall back");
        assert_eq!(
            notice.as_deref(),
            Some("backend cuda: using CPU (inkling2_loop looped decoder architecture)")
        );

        let notice = resolve_cuda_fallback(
            "auto",
            true,
            CudaLoadError::Unsupported("layer 0: mixture-of-experts FFN".into()),
        )
        .expect("auto unsupported must fall back");
        assert_eq!(
            notice.as_deref(),
            Some("backend auto: using CPU (layer 0: mixture-of-experts FFN)")
        );

        // Hard failures remain errors under explicit `cuda`, regardless of feature build.
        let err = resolve_cuda_fallback(
            "cuda",
            true,
            CudaLoadError::Failed("model needs 8000 device bytes, 4000 available".into()),
        )
        .expect_err("cuda hard failure must error");
        assert!(err.to_string().contains("4000 available"), "{err}");

        let err = resolve_cuda_fallback(
            "cuda",
            false,
            CudaLoadError::Failed("this binary was built without CUDA".into()),
        )
        .expect_err("cuda without feature must error");
        assert!(err.to_string().contains("without CUDA"), "{err}");

        // Under `auto`, hard failures fall back; the stderr notice prints only when CUDA is built in.
        let notice = resolve_cuda_fallback(
            "auto",
            true,
            CudaLoadError::Failed("no CUDA device is visible".into()),
        )
        .expect("auto hard failure must fall back");
        assert_eq!(
            notice.as_deref(),
            Some("backend auto: using CPU (no CUDA device is visible)")
        );

        // A build without CUDA used to fall back in silence, which is how a CPU
        // run gets mistaken for a device one. It says so, and says how to build
        // it, but still runs.
        let notice = resolve_cuda_fallback(
            "auto",
            false,
            CudaLoadError::Failed("this binary was built without CUDA".into()),
        )
        .expect("auto without the cuda feature still runs")
        .expect("and warns");
        assert!(notice.contains("no CUDA"), "{notice}");
        assert!(notice.contains("just build-cuda"), "{notice}");
    }

    #[test]
    fn kv_dtype_maps_cache_type_spellings() {
        assert!(matches!(kv_dtype("f32"), KvDtype::F32));
        assert!(matches!(kv_dtype("f16"), KvDtype::F16));
        assert!(matches!(kv_dtype("q8"), KvDtype::Q8));
    }

    #[test]
    fn no_swa_messages_and_tools_flags_parse_and_load() {
        let dir = std::env::temp_dir().join(format!("mantle-run-flags-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let msgs_path = dir.join("messages.json");
        let tools_path = dir.join("tools.json");
        std::fs::write(
            &msgs_path,
            br#"{"messages":[{"role":"user","content":"first"},{"role":"assistant","content":"ok"},{"role":"user","content":"second"}]}"#,
        )
        .expect("write messages");
        std::fs::write(
            &tools_path,
            br#"{"tools":[{"type":"function","function":{"name":"lookup"}}]}"#,
        )
        .expect("write tools");

        let args = run_args(&[
            "--no-swa",
            "--messages-json",
            msgs_path.to_str().unwrap(),
            "--tools-json",
            tools_path.to_str().unwrap(),
        ]);
        assert!(args.no_swa);
        assert_eq!(args.messages_json.as_deref(), Some(msgs_path.as_path()));
        assert_eq!(args.tools_json.as_deref(), Some(tools_path.as_path()));

        let mut args_no_prompt = args;
        args_no_prompt.prompt.clear();
        let messages = build_messages(&args_no_prompt, &MediaInput::default()).expect("messages");
        assert_eq!(messages.len(), 3);
        assert_eq!(last_user_text(&messages).expect("last user"), "second");

        let tools = load_tools_json(&tools_path).expect("tools");
        assert_eq!(tools.len(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn device_kv_type_maps_cache_types_for_cuda() {
        assert!(matches!(
            device_kv_type(KvDtype::Q8),
            mantle_cuda::DeviceKvType::Q8
        ));
        assert!(matches!(
            device_kv_type(KvDtype::F16),
            mantle_cuda::DeviceKvType::F16
        ));
        assert!(matches!(
            device_kv_type(KvDtype::F32),
            mantle_cuda::DeviceKvType::F16
        ));
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn explicit_cuda_falls_back_to_cpu_for_unsupported_architecture() {
        if let Err(error) = mantle_cuda::Cuda::new() {
            if error.is_unavailable() {
                return;
            }
            panic!("CUDA initialization failed: {error}");
        }
        let model =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../oracle/inkling/tiny-model/tiny.mcf");
        assert!(
            model.exists(),
            "missing test checkpoint {}",
            model.display()
        );
        let paths = TokenizerPaths::default();
        let req = BackendRequest {
            model: &model,
            tokenizer_paths: &paths,
            backend: "cuda",
            max_context: 64,
            cpu_only: None,
        };
        let engine = load_engine(&req, &LoadOptions::default())
            .expect("unsupported architecture must fall back to CPU under --backend cuda");
        assert!(
            matches!(engine, Engine::Cpu(_)),
            "expected CPU fallback for inkling2_loop, got CUDA engine ({})",
            engine.arch()
        );
        assert_eq!(engine.arch(), "inkling2_loop");
    }
}
