//! The `mantle` binary.
//!
//! `run` answers a prompt, holds a conversation, or puts one prompt to
//! several models; see [`run`] for which. The other commands (ls, show,
//! benchmark, pack, quantize, config and the engine tools) are separate
//! units.

use std::borrow::Borrow;
use std::collections::BTreeMap;
use std::ffi::OsString;
use std::io::{IsTerminal, Read};
use std::path::{Path, PathBuf};

use clap::{ArgMatches, Args, CommandFactory, FromArgMatches, Parser, Subcommand};
use mantle_decoding::gen_config::{GenDefaults, parse_hf_generation_defaults};
use mantle_decoding::sampler::SamplerConfig;
use mantle_engine::generate::Decoder as GenDecoder;
use mantle_engine::kv::KvDtype;
use mantle_engine::loader::{LoadOptions, load_model_from_set};
use mantle_engine::multimodal::MediaInput;
use mantle_engine::session::Encoder as GenEncoder;
use mantle_tokenizer::Tokenizer;
use mantle_tokenizer::from_mcf::{TokenizerPaths, load_tokenizer_source};
use mcf::{ContainerSet, File, SectionType};

mod agent;
mod allocate;
mod benchmark;
mod benchmark_conv;
mod catalog;
mod chat;
mod companion;
mod compare;
mod config;
mod corpus;
mod fit;
mod human;
mod importance;
mod inspect;
mod keys;
mod lookup_index;
mod pack;
mod paths;
mod picker;
mod probe;
mod probe_kl;
mod prompt;
mod pull;
mod quantize;
mod remote;
mod self_update;
mod serve;
mod show;
mod sigma;
mod split_out;
mod staged;
mod style;
mod text;
mod trace;
mod turn;
mod verify;
use mantle_app::template::resolve::prompt_template;
use mantle_app::template::{
    Engine as TemplateEngine, Message, RenderOptions as TemplateOptions, Value, effort_note,
    load_messages_json, load_tools_json,
};

const ENGINE_TOOLS: &str = "\
Engine tools (run `mantle <tool> --help`):
  inspect   Dump the sections, tensors and tokenizer of an .mcf
  trace     Record per-layer activations for one prompt
  compare   Measure a model's predictions against a reference model
  probe     Measure each weight matrix's error under each quantisation
  allocate  Choose a quantisation per matrix to fit a size budget

Run `mantle --help --all` (or `--help-all`) to show hidden engine tools and expert options.";

#[derive(Parser, Debug)]
#[command(
    name = "mantle",
    version = mantle_app::VERSION,
    disable_version_flag = true,
    about = "Run language models from MCF files",
    after_help = ENGINE_TOOLS
)]
struct Cli {
    /// Print version
    #[arg(short = 'v', long = "version", action = clap::ArgAction::Version)]
    _version: Option<bool>,

    #[command(subcommand)]
    command: Option<Commands>,
}

/// Arguments for `mantle completions`.
#[derive(Args, Debug)]
struct CompletionsArgs {
    /// Shell to print completions for
    #[arg(value_enum)]
    shell: clap_complete::Shell,
}

/// Arguments for `mantle worker`.
#[derive(Args, Debug)]
struct WorkerArgs {
    /// Address to listen on for remote inference requests
    #[arg(long, default_value = "0.0.0.0:9140")]
    bind: String,

    /// Directory of .mcf models
    #[arg(long = "models-path", env = "MANTLE_MODELS_DIR")]
    models_path: Option<PathBuf>,

    /// Serve model tensor ranges on demand to remote clients
    #[arg(long = "tensor-share")]
    tensor_share: bool,
}

/// Parses a human-readable byte size: plain bytes, or a number with a
/// `B`, `K`/`KiB`/`KB`, `M`/`MiB`/`MB` or `G`/`GiB`/`GB` suffix.
pub(crate) fn parse_byte_size(raw: &str) -> Result<u64, String> {
    let text = raw.trim();
    if text.is_empty() {
        return Err("empty byte size".to_string());
    }
    let split = text
        .find(|c: char| !(c.is_ascii_digit() || c == '.'))
        .unwrap_or(text.len());
    let (number, suffix) = text.split_at(split);
    let value: f64 = number
        .parse()
        .map_err(|_| format!("invalid byte size {raw:?}"))?;
    if !value.is_finite() || value < 0.0 {
        return Err(format!("invalid byte size {raw:?}"));
    }
    let multiplier: u64 = match suffix.trim().to_ascii_lowercase().as_str() {
        "" | "b" => 1,
        "k" | "kb" => 1_000,
        "ki" | "kib" => 1024,
        "m" | "mb" => 1_000_000,
        "mi" | "mib" => 1024 * 1024,
        "g" | "gb" => 1_000_000_000,
        "gi" | "gib" => 1024 * 1024 * 1024,
        "t" | "tb" => 1_000_000_000_000,
        "ti" | "tib" => 1024u64 * 1024 * 1024 * 1024,
        other => return Err(format!("unknown byte size suffix {other:?}")),
    };
    let bytes = value * multiplier as f64;
    if bytes > u64::MAX as f64 {
        return Err(format!("byte size {raw:?} is too large"));
    }
    Ok(bytes as u64)
}

/// Returns the positional value or the flag value. Clap rejects giving both.
pub(crate) fn either<T>(positional: Option<T>, flag: Option<T>) -> Option<T> {
    positional.or(flag)
}

/// [`either`] for an argument that clap requires.
pub(crate) fn required<T>(positional: Option<T>, flag: Option<T>) -> T {
    either(positional, flag).expect("clap requires one of the positional and the flag")
}

/// Positional arguments for the slots whose flags were not given, handed out
/// in order.
///
/// Clap binds positionals by index, so with one positional per slot
/// `compare --ref A --text-file B C` would read `C` as the reference and then
/// refuse `--ref` beside it. Commands with more than one slot collect their
/// positionals here, in index order, and fill each slot from its flag or from
/// the next positional.
pub(crate) struct Positionals<T> {
    command: &'static str,
    free: std::collections::VecDeque<T>,
}

impl<T: std::fmt::Debug> Positionals<T> {
    pub(crate) fn new(command: &'static str, free: impl IntoIterator<Item = T>) -> Self {
        Self {
            command,
            free: free.into_iter().collect(),
        }
    }

    /// The flag's value, or the next positional when the flag was not given.
    pub(crate) fn fill(&mut self, flag: Option<T>) -> Option<T> {
        flag.or_else(|| self.free.pop_front())
    }

    /// [`Self::fill`] for a slot that must be given. `name` and `long` are how
    /// the help shows the positional and the flag.
    pub(crate) fn require(&mut self, flag: Option<T>, name: &str, long: &str) -> Result<T, String> {
        self.fill(flag)
            .ok_or_else(|| format!("{}: missing {name} (or {long})", self.command))
    }

    /// The positionals not handed out yet.
    pub(crate) fn rest(self) -> Vec<T> {
        self.free.into()
    }

    /// Fails on a positional left over because every slot it could fill was
    /// given by flag.
    pub(crate) fn finish(self) -> Result<(), String> {
        match self.free.front() {
            Some(extra) => Err(format!("{}: unexpected argument {extra:?}", self.command)),
            None => Ok(()),
        }
    }
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Ask a model something, or talk to it
    ///
    /// With a prompt, prints one answer. With none, a terminal opens a
    /// conversation and a pipe is read as the prompt.
    Run(Box<RunArgs>),
    /// Serve models over an OpenAI-compatible HTTP/1.1 API
    Serve(Box<serve::ServeArgs>),
    /// Serve models to remote clients
    Worker(WorkerArgs),
    /// List the models, grouped by family
    #[command(name = "list-models", aliases = ["ls", "models"])]
    ListModels(show::ListModelsArgs),
    /// Download and verify an .mcf model from Hugging Face
    #[command(alias = "download")]
    Pull(pull::PullArgs),
    /// Show one model's details
    Show(show::ShowArgs),
    /// Measure a model's speed
    #[command(alias = "bench")]
    Benchmark(benchmark::BenchmarkArgs),
    /// Convert a safetensors model directory to an .mcf file
    ///
    /// Imports compressed-tensors `pack-quantized` checkpoints as GPU-native
    /// `aq4` / `q8` (or `BF16` with `--dequant-compressed-tensors`).
    Pack(pack::PackArgs),
    /// Make a smaller, quantised copy of an .mcf
    #[command(aliases = ["quant", "quantise", "q"])]
    Quantize(quantize::QuantizeArgs),
    /// Verify container integrity, structure, and optional signature
    Verify(verify::VerifyArgs),
    /// Sign an .mcf container with an Ed25519 key
    Sign(verify::SignArgs),
    /// Set where models live and the default settings
    Config(config::ConfigArgs),
    /// Update mantle to a newer GitHub release
    #[command(name = "self-update", alias = "update")]
    SelfUpdate(self_update::SelfUpdateArgs),
    /// Print version information
    Version,
    /// Print a shell completion script
    Completions(CompletionsArgs),
    /// Inspect the contents of an .mcf container
    Inspect(inspect::InspectArgs),
    /// Test how much each quantisation method would degrade each weight matrix
    ///
    /// Step 1 of mixed quantisation. Records each weight matrix's size and
    /// error under each method. Pass the output to `mantle allocate`.
    #[command(hide = true)]
    Probe(probe::ProbeArgs),
    /// Choose a quantisation method for each weight matrix to fit a size budget
    ///
    /// Step 2 of mixed quantisation. Picks the methods with the least error
    /// that fit the budget. Pass the output to `mantle quantize --assignments`.
    #[command(alias = "alloc", hide = true)]
    Allocate(allocate::AllocateArgs),
    /// Compare a model's next-token predictions with a reference model
    ///
    /// Reports KL divergence, top-1 agreement and perplexity over a text file
    /// or the built-in calibration corpus.
    #[command(alias = "cmp")]
    Compare(compare::CompareArgs),
    /// Trace prompt activations for runtime debugging
    #[command(hide = true)]
    Trace(Box<trace::TraceArgs>),
}

const SAMPLING: &str = "Sampling";
const DIFFUSION: &str = "Diffusion";
const REASONING: &str = "Reasoning";
const TOOLS: &str = "Tools";
const MEDIA: &str = "Media";
const OUTPUT: &str = "Output";
const ADVANCED: &str = "Advanced";

/// Arguments for `mantle run`.
#[derive(Clone, Args, Debug)]
struct RunArgs {
    /// Path to YAML config file with global defaults and `models:` profiles
    #[arg(long = "config", value_name = "PATH", env = "MANTLE_CONFIG", help_heading = ADVANCED)]
    config: Option<PathBuf>,

    /// A model name from `mantle ls`, the start of one, or an .mcf path
    #[arg(index = 1, value_name = "MODEL")]
    model_pos: Option<String>,

    /// What to ask, or `-` to read from stdin
    #[arg(index = 2, value_name = "PROMPT")]
    prompt_pos: Option<String>,

    /// Model to run; repeat it to put the same prompt to several models
    #[arg(short = 'm', long = "model", value_name = "MODEL")]
    model: Vec<String>,

    /// What to ask, or `-` to read from stdin
    #[arg(short = 'p', long, default_value = "", hide_default_value = true)]
    prompt: String,

    /// System message
    #[arg(short = 's', long)]
    system: Option<String>,

    #[arg(
        long = "continue",
        short = 'C',
        help = "Continue the last saved conversation with this model (one model only)"
    )]
    continue_chat: bool,

    /// Maximum tokens to generate; -1 means until the model stops or the
    /// context is full. On a diffusion checkpoint this caps committed tokens,
    /// not sampler steps (see --denoise-steps).
    #[arg(short = 'n', long = "steps", visible_aliases = ["max-tokens", "tokens"], default_value_t = -1, allow_negative_numbers = true)]
    steps: i64,

    /// Context length in tokens; 0 uses the model maximum. Unset, the model
    /// maximum is lowered to what fits in memory
    #[arg(
        short = 'c',
        long = "max-context",
        visible_aliases = ["max-ctx", "ctx"],
        env = "MANTLE_MAX_CONTEXT"
    )]
    max_context: Option<usize>,

    /// Sampling temperature; 0 always picks the most likely token
    #[arg(long = "temp", alias = "temperature", help_heading = SAMPLING)]
    temperature: Option<f32>,

    /// Top-k cut-off
    #[arg(long = "top-k", alias = "top_k", help_heading = SAMPLING)]
    top_k: Option<i32>,

    /// Top-p cut-off
    #[arg(long = "top-p", alias = "top_p", help_heading = SAMPLING)]
    top_p: Option<f32>,

    /// Repetition penalty
    #[arg(long = "repeat-penalty", alias = "repeat_penalty", help_heading = SAMPLING)]
    repeat_penalty: Option<f32>,

    /// Sampling seed; random when unset, and shown in the stats so a run can be
    /// repeated
    #[arg(long, help_heading = SAMPLING)]
    seed: Option<i64>,

    /// Decoder: `auto` runs the checkpoint's own sampler on a diffusion model
    /// and the token loop otherwise; `ar` forces the token loop through
    /// `ar_head`, `diffusion` the block sampler, `spec` self-speculation
    #[arg(long = "mode", default_value = "auto", value_name = "MODE", help_heading = DIFFUSION)]
    mode: String,

    /// Sampler (denoising) steps per diffusion block; NFE per block is steps +
    /// 1, doubled with CFG. In `spec` mode this is the denoiser calls per
    /// round. This is not the generated-token cap (see --steps/--max-tokens).
    #[arg(long = "denoise-steps", visible_aliases = ["sampler-steps"], value_name = "N", help_heading = DIFFUSION)]
    denoise_steps: Option<usize>,

    /// Tokens decoded per block; in `spec` mode the draft width
    #[arg(long = "block-length", value_name = "N", help_heading = DIFFUSION)]
    block_length: Option<usize>,

    /// Diffusion transition: `ddpm`, `ddim` or `fresh_x0`
    #[arg(long = "sampler", value_name = "SAMPLER", help_heading = DIFFUSION)]
    sampler: Option<String>,

    /// Gamma grid: `log_snr` or `edm_sigma`
    #[arg(long = "time-schedule", value_name = "GRID", help_heading = DIFFUSION)]
    time_schedule: Option<String>,

    /// Classifier-free guidance weight; 1 disables the second pass
    #[arg(long = "cfg", value_name = "W", help_heading = DIFFUSION)]
    cfg: Option<f64>,

    /// Score temperature: divides epsilon; 1 is off
    #[arg(long = "score-temp", value_name = "T", help_heading = DIFFUSION)]
    score_temp: Option<f64>,

    /// Final readout of a diffusion block: `argmax` or `softmax`
    #[arg(long = "last-step", value_name = "READOUT", help_heading = DIFFUSION)]
    last_step: Option<String>,

    /// Gamma endpoints: `checkpoint` (the stored values) or `legacy` (-3, 6)
    #[arg(long = "gamma-bounds", value_name = "BOUNDS", help_heading = DIFFUSION)]
    gamma_bounds: Option<String>,

    /// Stop once the decoded text contains this string; repeatable
    #[arg(long = "stop-string", value_name = "TEXT", help_heading = DIFFUSION)]
    stop_string: Vec<String>,

    /// Turn thinking off, if the model can
    #[arg(long = "no-thinking", alias = "no-reasoning", help_heading = REASONING)]
    no_thinking: bool,

    /// How hard to think: `minimal`, `low`, `medium`, `high`, `xhigh`, `max` or
    /// a number
    #[arg(long = "reasoning-effort", alias = "effort", value_name = "LEVEL", help_heading = REASONING)]
    reasoning_effort: Option<String>,

    /// Thinking token limit: -1 unlimited, 0 none
    #[arg(long = "reasoning-budget", default_value_t = -1, allow_negative_numbers = true, help_heading = REASONING)]
    reasoning_budget: i32,

    /// `auto` shows thinking apart from the answer; `none` prints raw text
    #[arg(long = "reasoning-format", default_value = "auto", help_heading = REASONING)]
    reasoning_format: String,

    /// Enable the built-in read-only tools (`read`, `grep`, `find`, `ls`) and run the tool loop
    #[arg(long = "agent", help_heading = TOOLS)]
    agent: bool,

    /// Comma-separated built-in tools to enable (`read,grep,find,ls,write,edit,bash`, `readonly`, `rw`, `coding`, or `off`)
    #[arg(short = 't', long = "tools", value_name = "LIST", help_heading = TOOLS)]
    tools: Option<String>,

    /// Prompt on stderr before running each tool call (including read-only tools)
    #[arg(long = "confirm", help_heading = TOOLS)]
    confirm: bool,

    /// Skip confirmation prompts for mutating tools (`write`, `edit`, `bash`)
    #[arg(short = 'y', long = "yes", alias = "no-confirm", help_heading = TOOLS)]
    yes: bool,

    /// Endpoint URL (`POST /v1/decisions`) for automated mutating/MCP tool safety gating
    #[arg(long = "decide-url", value_name = "URL", help_heading = TOOLS)]
    decide_url: Option<String>,

    /// Minimum safe probability in [0, 1] required by `--decide-url` to auto-approve a tool call
    #[arg(long = "decide-threshold", default_value_t = 0.8, allow_negative_numbers = true, value_name = "F32", help_heading = TOOLS)]
    decide_threshold: f32,

    /// Maximum tool-call rounds per prompt; 0 means unlimited
    #[arg(long = "max-tool-turns", default_value_t = 0, help_heading = TOOLS)]
    max_tool_turns: usize,

    /// Maximum wall-clock seconds for the agent loop per prompt; 0 means unlimited
    #[arg(long = "max-agent-secs", default_value_t = 0, value_name = "SECS", help_heading = TOOLS)]
    max_agent_secs: u64,

    /// Maximum generated tokens across the agent loop per prompt; 0 means unlimited
    #[arg(long = "max-agent-tokens", default_value_t = 0, value_name = "TOKENS", help_heading = TOOLS)]
    max_agent_tokens: usize,

    /// Stop the agent loop after this many consecutive identical tool-call rounds; 0 disables
    #[arg(long = "max-repeated-tool-calls", default_value_t = 0, value_name = "N", help_heading = TOOLS)]
    max_repeated_tool_calls: usize,

    /// Root directory for built-in tools; paths outside it are rejected (defaults to the current directory)
    #[arg(long = "workdir", value_name = "DIR", help_heading = TOOLS)]
    workdir: Option<PathBuf>,

    /// Connect a stdio MCP server (`NAME=CMD [ARGS...]`); repeatable
    #[arg(long = "mcp-server", value_name = "NAME=CMD", help_heading = TOOLS)]
    mcp_server: Vec<String>,

    /// Load MCP server definitions from a JSON config file (`{"mcpServers": {...}}`)
    #[arg(long = "mcp-config", value_name = "PATH", help_heading = TOOLS)]
    mcp_config: Option<PathBuf>,

    /// Image (PNG/JPEG) to attach; repeatable
    #[arg(long = "image", help_heading = MEDIA)]
    image: Vec<PathBuf>,

    /// Video to attach: a directory of frame images or one image; repeatable
    #[arg(long = "video", help_heading = MEDIA)]
    video: Vec<PathBuf>,

    /// WAV clip (16 kHz, 16-bit PCM or 32-bit float) to attach; repeatable
    #[arg(long = "audio", help_heading = MEDIA)]
    audio: Vec<PathBuf>,

    /// Print only the answer: no thinking, stats or notices
    #[arg(short = 'q', long, help_heading = OUTPUT)]
    quiet: bool,

    /// Also print engine warnings, such as a chat template fallback
    #[arg(short = 'v', long, help_heading = OUTPUT)]
    verbose: bool,

    /// Stats after each answer: `text` or one `json` line on stderr
    #[arg(long = "stats", default_value = "text", value_parser = ["text", "json"], help_heading = OUTPUT)]
    stats: String,

    /// Print the prompt token ids
    #[arg(long = "show-tokens", help_heading = OUTPUT)]
    show_tokens: bool,

    /// Directory of .mcf models
    #[arg(long = "models-path", alias = "path", env = "MANTLE_MODELS_DIR", help_heading = ADVANCED)]
    models_path: Option<String>,

    /// Where to run: `auto` uses CUDA when it can, else the CPU
    #[arg(long = "backend", env = "MANTLE_BACKEND", default_value = "auto", value_parser = ["auto", "cpu", "cuda", "vulkan"], help_heading = ADVANCED)]
    backend: String,

    /// KV cache precision, default q8 (CUDA treats f32 as f16; also `-ct`)
    #[arg(
        long = "cache-type",
        default_value = "q8",
        value_parser = ["f32", "f16", "q8", "fp4"],
        help_heading = ADVANCED
    )]
    cache_type: String,

    /// Print where the weights and KV cache go, and how much memory each takes
    #[arg(long = "show-plan", help_heading = ADVANCED)]
    show_plan: bool,

    /// After each answer, print a table of where inference time went, by operation
    #[arg(long = "profile", help_heading = ADVANCED)]
    profile: bool,

    /// Loop count for a looped model; defaults to the model's value
    #[arg(long = "loops", help_heading = ADVANCED)]
    loops: Option<usize>,

    /// Adaptive per-token loop early-exit rule, e.g. `msg-gate:0.15,0.15`
    #[arg(long = "loop-exit", value_name = "RULE", help_heading = ADVANCED)]
    loop_exit: Option<String>,

    /// KV handling policy for skipped loop visits: `masked` or `unmasked`
    #[arg(
        long = "loop-kv-policy",
        value_name = "POLICY",
        default_value = "masked",
        help_heading = ADVANCED
    )]
    loop_kv_policy: String,

    /// Use full-context KV caches instead of sliding windows
    #[arg(long = "no-swa", help_heading = ADVANCED)]
    no_swa: bool,

    /// Send the prompt as is, without the chat template
    #[arg(long = "no-template", help_heading = ADVANCED)]
    no_template: bool,

    /// Chat template override: template text or a path to a .jinja file
    #[arg(long = "chat-template", help_heading = ADVANCED)]
    chat_template: Option<String>,

    /// Chat messages to start from: a JSON array or {"messages": [...]}
    #[arg(long = "messages-json", help_heading = ADVANCED)]
    messages_json: Option<PathBuf>,

    /// Tool definitions: a JSON array or {"tools": [...]}
    #[arg(long = "tools-json", help_heading = ADVANCED)]
    tools_json: Option<PathBuf>,

    /// Override the tokenizer.json path
    #[arg(long = "tokenizer-json", help_heading = ADVANCED)]
    tokenizer_json: Option<PathBuf>,

    /// Override the tiktoken.model rank file path
    #[arg(long = "tiktoken-model", help_heading = ADVANCED)]
    tiktoken_model: Option<PathBuf>,

    /// Override the tekken.json file path
    #[arg(long = "tekken-json", help_heading = ADVANCED)]
    tekken_json: Option<PathBuf>,

    /// Override the tokenizer_config.json path
    #[arg(long = "tokenizer-config", help_heading = ADVANCED)]
    tokenizer_config: Option<PathBuf>,

    /// DSpark or sidecar (DFlash2/DSpine2) draft MCF; enables speculative decoding against it
    #[arg(long = "draft-model", env = "MANTLE_DRAFT_MODEL", help_heading = ADVANCED)]
    draft_model: Option<PathBuf>,

    /// Draft block length; 0 uses the draft config's block_size
    #[arg(long = "draft-tokens", default_value_t = 0, help_heading = ADVANCED)]
    draft_tokens: usize,

    /// Also accept rejected draft tokens with at least this confidence (0 to
    /// 1); 0 disables
    #[arg(long = "draft-confidence", default_value_t = 0.0, help_heading = ADVANCED)]
    draft_confidence: f64,

    /// Where DFlash 2 selector codebooks are placed on CUDA (`auto`, `host`, or `device`)
    #[arg(
        long = "draft-codebook-placement",
        value_enum,
        default_value_t = DraftCodebookPlacementArg::Auto,
        help_heading = ADVANCED
    )]
    draft_codebook_placement: DraftCodebookPlacementArg,

    /// Enable integrated Multi-Token Prediction (MTP) speculative decoding
    #[arg(long = "mtp", env = "MANTLE_MTP", help_heading = ADVANCED)]
    mtp: bool,

    /// MTP draft tokens per round; unset uses the model's mtp_config block_size
    #[arg(long = "mtp-steps", env = "MANTLE_MTP_STEPS", help_heading = ADVANCED)]
    mtp_steps: Option<usize>,

    /// Hybrid verify-block rollback mode: auto, snapshot, or replay
    #[arg(
        long = "draft-verify-rollback",
        value_enum,
        default_value_t = DraftVerifyRollbackArg::Auto,
        help_heading = ADVANCED
    )]
    draft_verify_rollback: DraftVerifyRollbackArg,

    /// Draft up to N tokens per step by copying from earlier in the context.
    /// Faster when the reply repeats it, as code edits do. 0 turns it off
    #[arg(long = "lookup", default_value_t = 0, help_heading = ADVANCED)]
    lookup: usize,

    /// Directory of workspace files to index for prompt-lookup drafting
    #[arg(long = "lookup-index", value_name = "DIR", help_heading = ADVANCED)]
    lookup_index: Option<PathBuf>,

    /// Remote worker addresses to probe before loading (comma-separated host:port)
    #[arg(
        long = "remote",
        value_delimiter = ',',
        env = "MANTLE_REMOTE",
        help_heading = ADVANCED
    )]
    remote: Vec<String>,

    #[command(flatten, next_help_heading = ADVANCED)]
    specache: SpecacheArgs,

    /// Integrity check on load: `auto` (fast metadata check), `fast`, `full` (all weights), or `off`
    #[arg(
        long = "verify",
        env = "MANTLE_VERIFY",
        default_value = "auto",
        value_parser = ["auto", "fast", "full", "off"],
        help_heading = ADVANCED
    )]
    verify: String,

    /// Trusted Ed25519 public key (path or hex) required to verify the container signature
    #[arg(long = "verify-key", env = "MANTLE_VERIFY_KEY", help_heading = ADVANCED)]
    verify_key: Option<String>,
}

/// Verify-block rollback strategy on hybrid CUDA models.
#[derive(clap::ValueEnum, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum DraftVerifyRollbackArg {
    #[default]
    Auto,
    Snapshot,
    Replay,
}

#[cfg(feature = "cuda")]
impl DraftVerifyRollbackArg {
    pub(crate) fn to_device_policy(self) -> mantle_cuda::VerifyRollbackPolicy {
        match self {
            Self::Auto => mantle_cuda::VerifyRollbackPolicy::Auto,
            Self::Snapshot => mantle_cuda::VerifyRollbackPolicy::Snapshot,
            Self::Replay => mantle_cuda::VerifyRollbackPolicy::Replay,
        }
    }
}

/// Where DFlash 2 selector codebooks are placed on CUDA (`auto`, `host`, or `device`).
#[derive(clap::ValueEnum, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum DraftCodebookPlacementArg {
    #[default]
    Auto,
    Host,
    Device,
}

#[cfg(feature = "cuda")]
impl DraftCodebookPlacementArg {
    pub(crate) fn to_device_placement(self) -> mantle_cuda::DraftCodebookPlacement {
        match self {
            Self::Auto => mantle_cuda::DraftCodebookPlacement::Auto,
            Self::Host => mantle_cuda::DraftCodebookPlacement::Host,
            Self::Device => mantle_cuda::DraftCodebookPlacement::Device,
        }
    }
}

/// Draft-model family resolved from the draft container's `MODEL_INFO`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DraftModelKind {
    DSpark,
    Sidecar(mantle_engine::SidecarArch),
}

impl DraftModelKind {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::DSpark => "DSpark",
            Self::Sidecar(mantle_engine::SidecarArch::DFlash2) => "DFlash2",
            Self::Sidecar(mantle_engine::SidecarArch::DSpine2) => "DSpine2",
        }
    }

    pub(crate) fn supported_backends(self) -> &'static [&'static str] {
        match self {
            Self::DSpark => &["cpu", "cuda"],
            Self::Sidecar(_) => &["cuda"],
        }
    }

    pub(crate) fn preferred_backend(self) -> &'static str {
        match self {
            Self::DSpark | Self::Sidecar(_) => "cuda",
        }
    }

    pub(crate) fn cpu_only_reason(self) -> Option<&'static str> {
        None
    }

    fn incompatible_backend_error(self, backend: &str, context: &str) -> String {
        let kind = self.label();
        match self {
            Self::DSpark => format!(
                "{context}: {kind} (--draft-model / draft_model) supports cpu or cuda only (got backend: {backend}; use backend: cpu or backend: cuda)"
            ),
            Self::Sidecar(_) => format!(
                "{context}: {kind} (--draft-model / draft_model) requires CUDA (got backend: {backend}; use backend: cuda)"
            ),
        }
    }

    /// Resolves the backend for `context`. When `inherited` is true and an
    /// inherited global backend conflicts with this drafter's requirement,
    /// defers to the preferred supported backend and returns a notice.
    pub(crate) fn resolve_backend(
        self,
        backend: &str,
        context: &str,
        inherited: bool,
    ) -> Result<(String, Option<String>), String> {
        let norm = backend.trim().to_ascii_lowercase();
        let supported = self.supported_backends();
        if norm == "auto" || supported.contains(&norm.as_str()) {
            return Ok((norm, None));
        }
        let target = self.preferred_backend();
        if inherited {
            let allowed = supported.join(" or ");
            return Ok((
                target.to_string(),
                Some(format!(
                    "{context}: {} drafter supports {allowed}; overriding inherited backend {norm} with {target}",
                    self.label()
                )),
            ));
        }
        Err(self.incompatible_backend_error(&norm, context))
    }

    pub(crate) fn check_backend(self, backend: &str, context: &str) -> Result<(), String> {
        self.resolve_backend(backend, context, false).map(|_| ())
    }
}

/// Legacy fallback for containers written before `MODEL_INFO` carried a typed
/// role. Exact architecture tags only, no substring matching.
fn legacy_draft_model_kind(file: &File) -> Result<Option<DraftModelKind>, String> {
    let Some(bytes) = file
        .read_metadata_section(SectionType::HF_CONFIG_JSON)
        .map_err(|err| format!("read draft config: {err}"))?
    else {
        return Ok(None);
    };
    if let Some(cfg) = mantle_engine::parse_sidecar_config(&bytes)? {
        return Ok(Some(DraftModelKind::Sidecar(cfg.arch())));
    }
    let Ok(serde_json::Value::Object(root)) = serde_json::from_slice(&bytes) else {
        return Ok(None);
    };
    let is_dspark = root
        .get("architectures")
        .and_then(serde_json::Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(serde_json::Value::as_str)
        .any(|arch| arch == "Qwen3DSparkModel");
    Ok(is_dspark.then_some(DraftModelKind::DSpark))
}

/// Reads the draft MCF `MODEL_INFO` to distinguish DSpark models from sidecars.
pub(crate) fn inspect_draft_model_kind(path: &Path) -> Result<DraftModelKind, String> {
    let file =
        File::open(path).map_err(|err| format!("open draft model {}: {err}", path.display()))?;
    match catalog::model_role(&file) {
        Some(mcf::ModelRole::Target) => Err(format!(
            "{} is a target model, not a draft model",
            path.display()
        )),
        Some(mcf::ModelRole::Drafter) => match catalog::declared_drafter_arch(&file) {
            Some(mcf::DrafterArch::DSpark) => Ok(DraftModelKind::DSpark),
            Some(mcf::DrafterArch::DFlash2) => {
                Ok(DraftModelKind::Sidecar(mantle_engine::SidecarArch::DFlash2))
            }
            Some(mcf::DrafterArch::DSpine2) => {
                Ok(DraftModelKind::Sidecar(mantle_engine::SidecarArch::DSpine2))
            }
            None => Err(format!(
                "{} declares the drafter role but no drafter architecture",
                path.display()
            )),
        },
        None => legacy_draft_model_kind(&file)?.ok_or_else(|| {
            format!(
                "{} is not a recognised draft model; repack it with a current mantle",
                path.display()
            )
        }),
    }
}

/// Working scratch, target verify/tap capture, allocator granule rounding,
/// Stage-1 CUDA graphs, and prefill-batch headroom reserved alongside sidecar
/// weights and KV/logits buffers.
#[cfg(any(feature = "cuda", test))]
const DFLASH2_VRAM_HEADROOM: usize = 176 << 20;
#[cfg(any(feature = "cuda", test))]
const DSPINE2_VRAM_HEADROOM: usize = 112 << 20;
#[cfg(any(feature = "cuda", test))]
const DSPARK_VRAM_HEADROOM: usize = 64 << 20;
#[cfg(any(feature = "cuda", test))]
const DSPARK_DEFAULT_RESERVE_CONTEXT: usize = 4096;
#[cfg(any(feature = "cuda", test))]
const DSPARK_MAX_RESERVE_CONTEXT: usize = 16_384;

/// Estimates device VRAM needed for a draft model (`DFlash2`, `DSpine2`, or
/// `DSpark`) from its tensor index, bounded KV/logits buffers, and runtime
/// headroom. Returns `Ok(None)` when `draft_path` is not a recognised draft
/// container.
#[cfg(any(feature = "cuda", test))]
fn estimate_sidecar_vram_reserve(
    draft_path: &Path,
    include_dflash_codebooks: bool,
    target_max_context: Option<usize>,
) -> Result<Option<usize>, String> {
    let file = File::open(draft_path)
        .map_err(|err| format!("open draft model {}: {err}", draft_path.display()))?;
    let Some(hf_bytes) = file
        .read_metadata_section(SectionType::HF_CONFIG_JSON)
        .map_err(|err| format!("read draft config {}: {err}", draft_path.display()))?
    else {
        return Ok(None);
    };
    let Some(sidecar_cfg) = mantle_engine::parse_sidecar_config(&hf_bytes)? else {
        let Ok(cfg) = mantle_engine::dspark::parse_dspark_config(&hf_bytes) else {
            return Ok(None);
        };
        let weight_bytes = dspark_tensor_vram_bytes(&file)?;
        let layers = usize::try_from(cfg.num_hidden_layers.max(0)).unwrap_or(0);
        // Bound DSpark KV reservation to the target request context rather than
        // `cfg.max_position_embeddings` (which can be 131k on full-attention drafts).
        let reserve_ctx = target_max_context
            .filter(|&c| c > 0)
            .unwrap_or(DSPARK_DEFAULT_RESERVE_CONTEXT)
            .min(DSPARK_MAX_RESERVE_CONTEXT);
        let kv_heads = usize::try_from(cfg.num_key_value_heads.max(0)).unwrap_or(0);
        let hd = usize::try_from(cfg.head_dim.max(0)).unwrap_or(0);
        let kv_bytes = layers
            .saturating_mul(reserve_ctx)
            .saturating_mul(2)
            .saturating_mul(kv_heads)
            .saturating_mul(hd)
            .saturating_mul(2);
        let block_size = usize::try_from(cfg.block_size.max(0)).unwrap_or(0);
        let max_draft = block_size.saturating_sub(1);
        let vocab = usize::try_from(cfg.vocab_size.max(0)).unwrap_or(0);
        let logits_bytes = max_draft.saturating_mul(vocab).saturating_mul(4);
        return Ok(Some(
            weight_bytes
                .saturating_add(kv_bytes)
                .saturating_add(logits_bytes)
                .saturating_add(DSPARK_VRAM_HEADROOM),
        ));
    };
    let weight_bytes =
        sidecar_tensor_vram_bytes(&file, sidecar_cfg.arch(), include_dflash_codebooks)?;
    let extra_bytes = match &sidecar_cfg {
        mantle_engine::SidecarConfig::DFlash2(cfg) => {
            let layers = usize::try_from(cfg.num_hidden_layers.max(0)).unwrap_or(0);
            let cache_len = if cfg.sliding_window > 0 {
                usize::try_from(cfg.sliding_window).unwrap_or(0)
            } else if cfg.max_position_embeddings > 0 {
                usize::try_from(cfg.max_position_embeddings)
                    .unwrap_or(0)
                    .min(4096)
            } else {
                2048
            };
            let kv_heads = usize::try_from(cfg.num_key_value_heads.max(0)).unwrap_or(0);
            let hd = usize::try_from(cfg.head_dim.max(0)).unwrap_or(0);
            let kv_bytes = layers
                .saturating_mul(cache_len)
                .saturating_mul(2)
                .saturating_mul(kv_heads)
                .saturating_mul(hd)
                .saturating_mul(2);
            // Account for DFlash2 `logits` (`max_draft * vocab * f32`), lazy
            // `logits_padded` / `screen_scores_scratch` (`max_draft * vocab * f32`),
            // and target `verify_logits` (`block_size * vocab * f32`).
            let block_size = usize::try_from(cfg.block_size)
                .ok()
                .filter(|&b| b > 0)
                .unwrap_or(8);
            let max_draft = block_size.saturating_sub(1);
            let vocab = usize::try_from(cfg.vocab_size.max(0)).unwrap_or(0);
            let logits_bytes = max_draft
                .saturating_mul(2)
                .saturating_add(block_size)
                .saturating_mul(vocab)
                .saturating_mul(4);
            kv_bytes
                .saturating_add(logits_bytes)
                .saturating_add(DFLASH2_VRAM_HEADROOM)
        }
        mantle_engine::SidecarConfig::DSpine2(cfg) => {
            let emb_core = if cfg.enable_qsp_bridge {
                let k = usize::try_from(cfg.qsp_core_k.max(0)).unwrap_or(0);
                let h = usize::try_from(cfg.hidden_size.max(0)).unwrap_or(0);
                k.saturating_mul(h).saturating_mul(2)
            } else {
                0
            };
            emb_core.saturating_add(DSPINE2_VRAM_HEADROOM)
        }
    };
    Ok(Some(weight_bytes.saturating_add(extra_bytes)))
}

#[cfg(any(feature = "cuda", test))]
fn dspark_tensor_vram_bytes(file: &File) -> Result<usize, String> {
    if let Some(idx_bytes) = file
        .read_metadata_section(SectionType::TENSOR_INDEX)
        .map_err(|err| format!("read draft tensor index: {err}"))?
    {
        let index = mcf::TensorIndex::parse(&idx_bytes)
            .map_err(|err| format!("parse draft tensor index: {err}"))?;
        let mut total = 0usize;
        for i in 0..index.count() {
            let name = index
                .name(i)
                .map_err(|err| format!("read draft tensor name: {err}"))?;
            // Tiny (~10 KiB) confidence head is covered by DSPARK_VRAM_HEADROOM.
            if name.starts_with("confidence_head.") {
                continue;
            }
            let entry = index
                .entry(i)
                .map_err(|err| format!("read draft tensor entry: {err}"))?;
            total = total.saturating_add(usize::try_from(entry.data_size).unwrap_or(usize::MAX));
        }
        return Ok(total);
    }
    Ok(file
        .section(SectionType::TENSOR_DATA)
        .map_or(0, |s| usize::try_from(s.size).unwrap_or(usize::MAX)))
}

#[cfg(any(feature = "cuda", test))]
fn sidecar_tensor_vram_bytes(
    file: &File,
    arch: mantle_engine::SidecarArch,
    include_dflash_codebooks: bool,
) -> Result<usize, String> {
    if let Some(idx_bytes) = file
        .read_metadata_section(SectionType::TENSOR_INDEX)
        .map_err(|err| format!("read draft tensor index: {err}"))?
    {
        let index = mcf::TensorIndex::parse(&idx_bytes)
            .map_err(|err| format!("parse draft tensor index: {err}"))?;
        let mut total = 0usize;
        for i in 0..index.count() {
            let name = index
                .name(i)
                .map_err(|err| format!("read draft tensor name: {err}"))?;
            let entry = index
                .entry(i)
                .map_err(|err| format!("read draft tensor entry: {err}"))?;
            if arch == mantle_engine::SidecarArch::DFlash2 {
                if matches!(name, "embed_tokens.weight" | "model.embed_tokens.weight") {
                    continue;
                }
                if name.starts_with("candidate_selector.predecessor_codebook")
                    || name.starts_with("candidate_selector.successor_codebook")
                {
                    if include_dflash_codebooks {
                        let shape = index
                            .shape(i)
                            .map_err(|err| format!("read draft codebook shape: {err}"))?;
                        let bf16_bytes = (!shape.is_empty())
                            .then(|| {
                                shape.iter().try_fold(2usize, |acc, &d| {
                                    usize::try_from(d).ok().and_then(|v| acc.checked_mul(v))
                                })
                            })
                            .flatten()
                            .unwrap_or_else(|| {
                                usize::try_from(entry.data_size).unwrap_or(usize::MAX)
                            });
                        total = total.saturating_add(bf16_bytes);
                    }
                    continue;
                }
            }
            total = total.saturating_add(usize::try_from(entry.data_size).unwrap_or(usize::MAX));
        }
        return Ok(total);
    }
    Ok(file
        .section(SectionType::TENSOR_DATA)
        .map_or(0, |s| usize::try_from(s.size).unwrap_or(usize::MAX)))
}

/// CLI flags for SpeCache 1-2 bit key-proxy KV with host-RAM exact tiering.
#[derive(Args, Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SpecacheArgs {
    /// Enable SpeCache 1-2 bit key-proxy KV with host-RAM exact tiering
    #[arg(long = "specache", env = "MANTLE_SPECACHE")]
    pub(crate) specache: bool,

    /// Top-K middle positions attended per KV head
    #[arg(
        long = "specache-k",
        value_name = "N",
        default_value_t = SpecacheCliOpts::DEFAULT_TOP_K
    )]
    pub(crate) specache_k: usize,

    /// VRAM CLOCK/LRU exact cache slots per KV head
    #[arg(
        long = "specache-cache",
        value_name = "N",
        default_value_t = SpecacheCliOpts::DEFAULT_HOT_CACHE_SLOTS
    )]
    pub(crate) specache_cache: usize,

    /// Key proxy bit width (1 or 2)
    #[arg(
        long = "specache-bits",
        value_name = "1|2",
        default_value_t = SpecacheCliOpts::DEFAULT_BITS,
        value_parser = clap::value_parser!(u8).range(1..=2)
    )]
    pub(crate) specache_bits: u8,
}

impl SpecacheArgs {
    /// Returns the resolved SpeCache options when `--specache` is active.
    pub(crate) fn options(self) -> Option<SpecacheCliOpts> {
        self.specache.then_some(SpecacheCliOpts {
            top_k: self.specache_k,
            hot_cache_slots: self.specache_cache,
            bits: self.specache_bits,
        })
    }
}

/// Resolved SpeCache options shared by the CUDA and CPU execution paths.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SpecacheCliOpts {
    pub(crate) top_k: usize,
    pub(crate) hot_cache_slots: usize,
    pub(crate) bits: u8,
}

impl SpecacheCliOpts {
    pub(crate) const DEFAULT_TOP_K: usize = 128;
    pub(crate) const DEFAULT_HOT_CACHE_SLOTS: usize = 1024;
    pub(crate) const DEFAULT_BITS: u8 = 2;
    pub(crate) const DEFAULT_SINKS: usize = 4;
    pub(crate) const DEFAULT_RECENT: usize = 128;

    /// Concise banner and notice label (e.g. `specache 2b K=128`).
    pub(crate) fn banner_label(self) -> String {
        format!("specache {}b K={}", self.bits, self.top_k)
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn to_device_options(self) -> mantle_cuda::DeviceSpecacheOptions {
        let bits = if self.bits == 1 {
            mantle_cuda::SpecacheProxyBits::OneBit
        } else {
            mantle_cuda::SpecacheProxyBits::TwoBit
        };
        mantle_cuda::DeviceSpecacheOptions {
            top_k: self.top_k,
            sinks: Self::DEFAULT_SINKS,
            recent: Self::DEFAULT_RECENT,
            hot_cache_slots: self.hot_cache_slots,
            bits,
            calibrate_channels: true,
        }
    }

    pub(crate) fn to_engine_config(self) -> mantle_engine::specache::SpecacheConfig {
        use mantle_engine::specache::{ProxyBits, SpecacheConfig, SpecacheMode};
        let bits = if self.bits == 1 {
            ProxyBits::OneBit
        } else {
            ProxyBits::TwoBit
        };
        SpecacheConfig {
            mode: SpecacheMode::SpeculativePrevQuery {
                bits,
                fetch_misses: true,
            },
            top_k: self.top_k,
            sinks: Self::DEFAULT_SINKS,
            recent: Self::DEFAULT_RECENT,
            calibrate_channels: true,
            hot_cache_mult: (self.hot_cache_slots / self.top_k.max(1)).max(1),
            track_exact_metrics: false,
        }
    }
}

/// The tokenizer as the engine's decoder and encoder. Borrowed by the
/// commands that run one generation, shared by a session.
pub(crate) struct TokenizerDecoder<T>(pub(crate) T);

impl<T: Borrow<Tokenizer>> GenDecoder for TokenizerDecoder<T> {
    fn decode_token_bytes(&self, id: i32) -> Result<Vec<u8>, String> {
        self.0
            .borrow()
            .decode_bytes(&[id as u32])
            .map_err(|err| err.to_string())
    }

    fn decode(&self, ids: &[i32]) -> Result<String, String> {
        let ids: Vec<u32> = ids.iter().map(|&id| id as u32).collect();
        self.0.borrow().decode(&ids).map_err(|err| err.to_string())
    }

    fn vocab_size(&self) -> Option<usize> {
        Some(self.0.borrow().decoder_len())
    }
}

impl<T: Borrow<Tokenizer>> GenEncoder for TokenizerDecoder<T> {
    fn encode(&self, text: &str) -> Result<Vec<i32>, String> {
        self.0
            .borrow()
            .encode(text)
            .map(|ids| ids.into_iter().map(|id| id as i32).collect())
            .map_err(|err| err.to_string())
    }
}

/// Rewrites single-dash multi-letter aliases that clap would otherwise parse
/// as a short-flag cluster (e.g. `-ct` would parse as `-c t`). Stops at `--`
/// so positional arguments after the separator are untouched.
fn normalize_args<I, T>(args: I) -> Vec<OsString>
where
    I: IntoIterator<Item = T>,
    T: Into<OsString>,
{
    let mut out = Vec::new();
    let mut after_sep = false;
    for arg in args {
        let arg = arg.into();
        if after_sep {
            out.push(arg);
            continue;
        }
        if arg == "--" {
            after_sep = true;
            out.push(arg);
            continue;
        }
        if let Some(s) = arg.to_str() {
            if s == "-ct" {
                out.push(OsString::from("--cache-type"));
                continue;
            }
            if let Some(rest) = s.strip_prefix("-ct=") {
                out.push(OsString::from(format!("--cache-type={rest}")));
                continue;
            }
        }
        out.push(arg);
    }
    out
}

fn unhide_command_tree(mut command: clap::Command) -> clap::Command {
    command = command.mut_args(|arg| arg.hide(false));
    let subs: Vec<String> = command
        .get_subcommands()
        .map(|sub| sub.get_name().to_string())
        .collect();
    for name in subs {
        command = command.mut_subcommand(name, |sub| unhide_command_tree(sub).hide(false));
    }
    command
}

/// Rewrites a help invocation carrying `-a`, `--all`, `--verbose` or
/// `--help-all` so every hidden command and argument is visible, stripping the
/// meta flag before clap parses it. Returns `None` for ordinary invocations.
fn help_all_args(args: &[OsString]) -> Option<Vec<OsString>> {
    let sep = args.iter().position(|arg| arg == "--");
    let end = sep.unwrap_or(args.len());
    let mut has_help = false;
    let mut has_meta = false;
    for (index, arg) in args[..end].iter().enumerate() {
        let Some(text) = arg.to_str() else { continue };
        match text {
            "-h" | "--help" => has_help = true,
            "help" if index == 1 => has_help = true,
            "--help-all" => {
                has_help = true;
                has_meta = true;
            }
            "-a" | "--all" | "--verbose" => has_meta = true,
            _ => {}
        }
    }
    if !has_meta || !has_help {
        return None;
    }
    let mut out: Vec<OsString> = Vec::with_capacity(args.len());
    let mut replaced_help_all = false;
    let mut saw_help = false;
    for (index, arg) in args.iter().enumerate() {
        let Some(text) = arg.to_str() else {
            out.push(arg.clone());
            continue;
        };
        if index < end {
            match text {
                "--help-all" => {
                    if !saw_help && !replaced_help_all {
                        out.push(OsString::from("--help"));
                        replaced_help_all = true;
                    }
                }
                "-a" | "--all" | "--verbose" => {
                    if has_help {
                        continue;
                    }
                    out.push(arg.clone());
                }
                "-h" | "--help" => {
                    saw_help = true;
                    out.push(arg.clone());
                }
                "help" if index == 1 => {
                    saw_help = true;
                    out.push(arg.clone());
                }
                "help" => out.push(arg.clone()),
                _ => out.push(arg.clone()),
            }
        } else {
            out.push(arg.clone());
        }
    }
    Some(out)
}

fn main() {
    mantle_kernels::parallel::init();
    let raw: Vec<OsString> = std::env::args_os().collect();
    let (command, args) = match help_all_args(&raw) {
        Some(stripped) => (unhide_command_tree(Cli::command()), stripped),
        None => (Cli::command(), raw),
    };
    let matches = command
        .try_get_matches_from(normalize_args(args))
        .unwrap_or_else(|err| err.exit());
    let cli = Cli::from_arg_matches(&matches).unwrap_or_else(|err| err.exit());
    self_update::cleanup_old_binary();
    if !matches!(
        cli.command,
        Some(
            Commands::SelfUpdate(_)
                | Commands::Completions(_)
                | Commands::Version
                | Commands::Serve(_)
                | Commands::Worker(_)
                | Commands::Pull(_)
                | Commands::Config(_)
        )
    ) {
        self_update::maybe_auto_update();
    }
    let result: Result<(), Box<dyn std::error::Error>> = match cli.command {
        None => start(),
        Some(Commands::Run(args)) => {
            let run_matches = matches.subcommand_matches("run").expect("run matches");
            run(*args, run_matches)
        }
        Some(Commands::Serve(args)) => {
            let serve_matches = matches.subcommand_matches("serve").expect("serve matches");
            serve::run(*args, serve_matches)
        }
        Some(Commands::Worker(args)) => remote::run_worker(remote::WorkerCliArgs {
            bind: args.bind,
            models_path: args.models_path,
            tensor_share: args.tensor_share,
        }),
        Some(Commands::Inspect(args)) => inspect::run(args),
        Some(Commands::Pull(args)) => pull::run(args),
        Some(Commands::Quantize(args)) => quantize::run(args).map_err(Into::into),
        Some(Commands::Probe(args)) => probe::run(args),
        Some(Commands::Allocate(args)) => allocate::run(args),
        Some(Commands::Pack(args)) => pack::run(args).map_err(Into::into),
        Some(Commands::Verify(args)) => verify::run_verify(args),
        Some(Commands::Sign(args)) => verify::run_sign(args),
        Some(Commands::Benchmark(args)) => benchmark::run(args),
        Some(Commands::Compare(args)) => compare::run(args),
        Some(Commands::Show(args)) => show::run_show(args),
        Some(Commands::ListModels(args)) => show::run_list_models(args),
        Some(Commands::Config(args)) => config::run(args),
        Some(Commands::SelfUpdate(args)) => self_update::run(args),
        Some(Commands::Trace(args)) => {
            let trace_matches = matches.subcommand_matches("trace").expect("trace matches");
            trace::run(*args, trace_matches)
        }
        Some(Commands::Version) => {
            show::run_version();
            Ok(())
        }
        Some(Commands::Completions(args)) => {
            let mut command = unhide_command_tree(Cli::command());
            clap_complete::generate(args.shell, &mut command, "mantle", &mut std::io::stdout());
            Ok(())
        }
    };
    if let Err(err) = result {
        let code = if err.is::<paths::Usage>() { 2 } else { 1 };
        eprintln!("{}", error_line(err.as_ref()));
        std::process::exit(code);
    }
}

/// One error line with the `mantle:` prefix. A message already in its final
/// form (`config: …`) prints as it is.
fn error_line(err: &(dyn std::error::Error + 'static)) -> String {
    let text = err.to_string();
    match err.is::<inspect::Exit>() {
        true => match text.strip_prefix("error: ") {
            Some(rest) => format!("mantle: {rest}"),
            None => text,
        },
        false => format!("mantle: {text}"),
    }
}

/// `mantle` with no command: the model menu and a conversation on a
/// terminal, the help otherwise.
fn start() -> Result<(), Box<dyn std::error::Error>> {
    if !(std::io::stdin().is_terminal() && std::io::stdout().is_terminal()) {
        let help = Cli::command().render_help();
        eprintln!("{help}");
        std::process::exit(2);
    }
    let matches = Cli::command().try_get_matches_from(["mantle", "run"])?;
    let run_matches = matches.subcommand_matches("run").expect("run matches");
    let Some(Commands::Run(args)) = Cli::from_arg_matches(&matches)?.command else {
        unreachable!("parsed as run");
    };
    run(*args, run_matches)
}

/// Model loading options shared by `run` and `benchmark`.
pub(crate) struct BackendRequest<'a> {
    pub(crate) model: &'a Path,
    pub(crate) tokenizer_paths: &'a TokenizerPaths,
    pub(crate) backend: &'a str,
    /// Context length; `Some(0)` is the model maximum and `None` the model
    /// maximum lowered to what fits on the device.
    pub(crate) max_context: Option<usize>,
    /// Optional loop pass override for looped decoders (`None` uses the model maximum).
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) loops: Option<usize>,
    /// Ignore `loops` on non-looped models and clamp to `1..=max` on looped models.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) loops_optional: bool,
    /// Optional adaptive loop early-exit rule and KV skip policy.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) loop_exit: Option<(
        mantle_engine::inkling::AdaptiveExitRule,
        mantle_engine::inkling::KvSkipPolicy,
    )>,
    /// Reason the model must run on the CPU, if any.
    pub(crate) cpu_only: Option<&'static str>,
    /// Time each operation on the GPU. Only the CUDA backend has a table.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) profile: bool,
    /// Explicitly enable integrated MTP speculative decoding.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) mtp: bool,
    /// Optional MTP draft steps override.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) mtp_steps: Option<usize>,
    /// Hybrid verify-block rollback policy.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) draft_verify_rollback: DraftVerifyRollbackArg,
    /// Optional draft MCF path (DSpark on CPU or CUDA; DFlash2/DSpine2 sidecar on CUDA).
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) draft_model: Option<&'a Path>,
    /// Draft tokens per speculative round (0 uses the drafter default).
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) draft_tokens: usize,
    /// DSpark sampling-time confidence override (`0.0` disables scoring for
    /// lossless parity).
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) draft_confidence: f64,
    /// Where DFlash 2 selector codebooks live on CUDA.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) draft_codebook_placement: DraftCodebookPlacementArg,
    /// Optional SpeCache 1-2 bit key-proxy KV configuration.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) specache: Option<SpecacheCliOpts>,
    /// True when the caller asked for Hadamard-rotated FP4 KV cache (`--cache-type fp4`).
    pub(crate) fp4_kv: bool,
}

/// The loaded model, tokenizer and config sections.
pub(crate) struct Prepared {
    pub(crate) engine: Engine,
    pub(crate) tokenizer: Tokenizer,
    pub(crate) gen_defaults: GenDefaults,
    pub(crate) tok_cfg: Vec<u8>,
    pub(crate) hf_cfg: Vec<u8>,
    pub(crate) arch: String,
}

/// Loads the model on the requested backend and copies out the tokenizer
/// bytes, the generation defaults and the two config sections from a single
/// opened container mapping (eliminating TOCTOU between load and metadata reads).
pub(crate) fn prepare_model(
    req: BackendRequest<'_>,
    load_opts: &LoadOptions,
) -> Result<Prepared, Box<dyn std::error::Error>> {
    prepare_model_verified(req, load_opts, verify::VerifyPolicy::Auto, None)
}

/// Like [`prepare_model`], with explicit integrity and signature verification
/// policy enforced before loading weights or metadata.
pub(crate) fn prepare_model_verified(
    req: BackendRequest<'_>,
    load_opts: &LoadOptions,
    policy: verify::VerifyPolicy,
    verify_key: Option<&str>,
) -> Result<Prepared, Box<dyn std::error::Error>> {
    let container = ContainerSet::map(req.model)?;
    verify::verify_for_run(&container, req.model, policy, verify_key)?;
    let engine = load_engine(&req, &container, load_opts)?;
    let arch = engine.arch().to_string();
    let primary = container.primary();
    let source = load_tokenizer_source(primary, req.tokenizer_paths)?;
    let tok_cfg = source.tokenizer_config().to_vec();
    let tokenizer = Tokenizer::from_source(&source)?;
    let gen_bytes = primary
        .read_metadata_section(SectionType::HF_GENERATION_CONFIG_JSON)?
        .unwrap_or_default();
    let gen_defaults = parse_hf_generation_defaults(&gen_bytes);
    let hf_cfg = primary
        .read_metadata_section(SectionType::HF_CONFIG_JSON)?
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

/// Splits the arguments into model names and the prompt.
///
/// With `-m` given, a lone positional is the prompt (`run -m x "hi"`). With
/// no model named, a positional with spaces that is not a file is the prompt
/// too (`run "why is the sky blue"`), for the default or chosen model.
fn coalesce_run(cli: &mut RunArgs) -> Vec<String> {
    let mut names = std::mem::take(&mut cli.model);
    let positional = cli.model_pos.take();
    if let Some(prompt) = cli.prompt_pos.take() {
        cli.prompt = prompt;
    }
    if let Some(word) = positional {
        let reads_as_prompt = cli.prompt.is_empty()
            && (!names.is_empty()
                || word == "-"
                || (word.contains(char::is_whitespace) && !Path::new(&word).exists()));
        if reads_as_prompt {
            cli.prompt = word;
        } else {
            names.insert(0, word);
        }
    }
    names
}

/// Where the prompt comes from.
#[derive(Debug, PartialEq)]
enum Mode {
    /// One answer to this prompt (empty with `--messages-json` alone).
    Once(String),
    /// A conversation at the terminal.
    Chat,
}

fn read_prompt_stdin(stdin: &mut dyn Read) -> Result<Mode, paths::Usage> {
    let mut text = String::new();
    stdin
        .read_to_string(&mut text)
        .map_err(|err| paths::Usage(format!("read the prompt from stdin: {err}")))?;
    if text.trim().is_empty() {
        return Err(paths::Usage(
            "no prompt: stdin was empty; pass one as an argument or with -p".to_string(),
        ));
    }
    Ok(Mode::Once(text))
}

/// Decides the mode: a prompt in the arguments (with `-` reading piped stdin),
/// then `--messages-json`, then piped stdin, then a conversation when stdin and
/// stdout are terminals.
fn prompt_mode(
    cli: &mut RunArgs,
    stdin_tty: bool,
    stdout_tty: bool,
    stdin: &mut dyn Read,
) -> Result<Mode, paths::Usage> {
    let trimmed = cli.prompt.trim();
    if trimmed == "-" {
        cli.prompt.clear();
        if stdin_tty {
            return Err(paths::Usage(
                "'-' reads the prompt from stdin, which is a terminal; pipe input or omit '-' to start a conversation"
                    .to_string(),
            ));
        }
        return read_prompt_stdin(stdin);
    }
    if !trimmed.is_empty() {
        return Ok(Mode::Once(std::mem::take(&mut cli.prompt)));
    }
    if cli.messages_json.is_some() && !(stdin_tty && stdout_tty && cli.continue_chat) {
        return Ok(Mode::Once(String::new()));
    }
    if !stdin_tty {
        return read_prompt_stdin(stdin);
    }
    if stdout_tty {
        return Ok(Mode::Chat);
    }
    Err(paths::Usage(
        "no prompt: a conversation needs a terminal for output; pass a prompt as an argument or with -p"
            .to_string(),
    ))
}

/// A seed for runs that did not set one.
pub(crate) fn random_seed() -> i64 {
    use std::hash::{BuildHasher, Hasher};
    let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
    hasher.write_u128(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or_default(),
    );
    // Positive and short enough to retype.
    (hasher.finish() % 1_000_000_000) as i64
}

/// `mantle run`: one answer, a conversation, or one prompt to several models.
fn run(mut cli: RunArgs, matches: &ArgMatches) -> Result<(), Box<dyn std::error::Error>> {
    let (cfg, config_dir) =
        config::load_config_optional(cli.config.as_deref()).map_err(paths::Usage)?;
    config::apply_run_config(&mut cli, &cfg, |id| config::was_set(matches, id));
    style::set_quiet(cli.quiet);
    if cli.verbose {
        mantle_app::template::set_fallback_reporter(|err| {
            style::warning(&format!(
                "could not evaluate the model's chat template ({err}); using the built-in renderer instead"
            ))
        });
    }
    let names = coalesce_run(&mut cli);
    let stdin_tty = std::io::stdin().is_terminal();
    let stdout_tty = std::io::stdout().is_terminal();
    let mode = prompt_mode(&mut cli, stdin_tty, stdout_tty, &mut std::io::stdin())?;
    let seed = cli.seed.unwrap_or_else(random_seed);
    let remote_raw = if !cli.remote.is_empty() {
        cli.remote.clone()
    } else {
        cfg.remote_workers()
    };
    if !remote_raw.is_empty() {
        let addrs = remote::parse_remote_addrs(&remote_raw);
        if !addrs.is_empty() {
            let _cluster = remote::probe_cluster(&addrs);
        }
    }

    let set_flags = config::profile_set_flags(matches);
    let resolved = resolve_run_models(
        &cli,
        &cfg,
        config_dir.as_deref(),
        &names,
        matches!(mode, Mode::Once(_)),
    )?;
    let models = configure_run_targets(resolved, &cli, &set_flags, &cfg, config_dir.as_deref())?;
    let media = load_media(&cli)?;
    if cli.no_template && !media.is_empty() {
        return Err(paths::Usage(
            "media inputs require a chat template; remove --no-template".into(),
        )
        .into());
    }
    let agent_cfg = resolve_agent_config(&cli)?;
    if cli.profile && models.len() != 1 {
        return Err(paths::Usage(
            "--profile reports one model at a time; name one model".to_string(),
        )
        .into());
    }
    match mode {
        Mode::Chat => {
            let [(model, model_cli, model_cfg)] = models.as_slice() else {
                return Err(paths::Usage(
                    "a conversation takes one model; give a prompt to put it to several"
                        .to_string(),
                )
                .into());
            };
            let start = match (model_cli.continue_chat, &model_cli.messages_json) {
                (true, _) => chat::latest(model)?
                    .map(|(path, messages)| (Some(path), messages))
                    .unwrap_or_default(),
                (false, Some(path)) => (None, load_messages_json(path)?),
                (false, None) => (None, Vec::new()),
            };
            chat::run_with_profile_context(
                model,
                model_cli,
                &cli,
                &set_flags,
                model_cfg,
                config_dir.as_deref(),
                seed,
                start,
                media,
                agent_cfg,
            )
        }
        Mode::Once(prompt) if models.len() > 1 => {
            if agent_cfg.enabled() {
                return Err(paths::Usage(
                    "--agent / --tools runs on one model at a time".to_string(),
                )
                .into());
            }
            chat::side_by_side_with(&models, &cli, seed, &prompt, &media)
        }
        Mode::Once(prompt) => {
            let (model, model_cli, model_cfg) = &models[0];
            once(
                model, model_cli, model_cfg, seed, &prompt, &media, &agent_cfg,
            )
        }
    }
}

type ResolvedModelSpec = (PathBuf, Option<String>, picker::DrafterChoice);
type ResolvedRunTarget = (PathBuf, RunArgs, config::Config);

pub(crate) fn apply_drafter_choice(cli: &mut RunArgs, choice: picker::DrafterChoice) {
    match choice {
        Some(Some(draft_path)) => {
            cli.draft_model = Some(draft_path);
            cli.mtp = false;
            cli.mtp_steps = None;
            cli.lookup = 0;
            cli.lookup_index = None;
        }
        Some(None) => {
            cli.draft_model = None;
        }
        None => {}
    }
}

pub(crate) fn configure_single_run_target(
    path: &Path,
    profile_key: Option<&str>,
    drafter_choice: picker::DrafterChoice,
    base_cli: &RunArgs,
    set_flags: &std::collections::BTreeSet<&'static str>,
    cfg: &config::Config,
    config_dir: Option<&Path>,
) -> Result<(RunArgs, config::Config), Box<dyn std::error::Error>> {
    let models_dir = paths::models_dir(base_cli.models_path.as_deref(), &cfg.models_dir);
    let mut model_cli = base_cli.clone();
    let mut model_cfg = config::Config {
        min_p: cfg.min_p,
        models_dir: cfg.models_dir.clone(),
        backend: cfg.backend.clone(),
        remote: cfg.remote.clone(),
        default_model: cfg.default_model.clone(),
        temperature: cfg.temperature,
        top_k: cfg.top_k,
        top_p: cfg.top_p,
        repeat_penalty: cfg.repeat_penalty,
        max_context: cfg.max_context,
        steps: cfg.steps,
        seed: cfg.seed,
        auto_update: cfg.auto_update,
        min_release_age: cfg.min_release_age.clone(),
        models: cfg.models.clone(),
    };
    let matched = profile_key
        .and_then(|key| cfg.find_model_profile(key))
        .or_else(|| cfg.find_model_profile_for_path(path));
    if let Some((prof_name, profile)) = matched {
        profile.validate(prof_name).map_err(paths::Usage)?;
        config::apply_model_profile_to_run(
            &mut model_cli,
            profile,
            models_dir.as_deref(),
            config_dir,
            |id| set_flags.contains(id),
        )
        .map_err(paths::Usage)?;
        if profile.min_p.is_some() {
            model_cfg.min_p = profile.min_p;
        }
    }
    apply_drafter_choice(&mut model_cli, drafter_choice);
    Ok((model_cli, model_cfg))
}

fn configure_run_targets(
    resolved: Vec<ResolvedModelSpec>,
    cli: &RunArgs,
    set_flags: &std::collections::BTreeSet<&'static str>,
    cfg: &config::Config,
    config_dir: Option<&Path>,
) -> Result<Vec<ResolvedRunTarget>, Box<dyn std::error::Error>> {
    let mut out = Vec::with_capacity(resolved.len());
    for (path, profile_key, drafter_choice) in resolved {
        let (model_cli, model_cfg) = configure_single_run_target(
            &path,
            profile_key.as_deref(),
            drafter_choice,
            cli,
            set_flags,
            cfg,
            config_dir,
        )?;
        out.push((path, model_cli, model_cfg));
    }
    Ok(out)
}

/// Resolves every model named, or asks for one when none was.
fn resolve_run_models(
    cli: &RunArgs,
    cfg: &config::Config,
    config_dir: Option<&Path>,
    names: &[String],
    allow_all: bool,
) -> Result<Vec<ResolvedModelSpec>, Box<dyn std::error::Error>> {
    let dir = paths::models_dir(cli.models_path.as_deref(), &cfg.models_dir);
    let mut terminal = paths::Terminal;
    let interactive = paths::interactive();
    let mut lookup = paths::Lookup {
        name: None,
        dir: dir.clone(),
        default_model: cfg.default_model.as_deref(),
        allow_all,
        context: crate::fit::picker_context(cli.max_context),
        exclude_drafters: true,
        allow_drafter: true,
        initial_drafter: cli.draft_model.as_deref(),
    };
    if names.is_empty() {
        if let Some(default_name) = cfg.default_model.as_deref()
            && let Some((key, profile)) = cfg.find_model_profile(default_name)
            && let Some(target) = &profile.model
        {
            let resolved = config::resolve_profile_path(target, dir.as_deref(), config_dir, true);
            if resolved.is_file() {
                return Ok(vec![(resolved, Some(key.to_string()), None)]);
            }
        }
        let chooser: Option<&mut dyn paths::Chooser> = interactive.then_some(&mut terminal as _);
        let picked = paths::resolve_models_with_drafter(&lookup, chooser)?;
        return Ok(picked
            .paths
            .into_iter()
            .map(|p| (p, None, picked.drafter.clone()))
            .collect());
    }
    let mut models = Vec::new();
    for name in names {
        if let Some((key, profile)) = cfg.find_model_profile(name)
            && let Some(target) = &profile.model
        {
            let direct = config::resolve_profile_path(target, dir.as_deref(), config_dir, true);
            if direct.is_file() {
                models.push((direct, Some(key.to_string()), None));
                continue;
            }
            lookup.name = Some(target);
            let chooser: Option<&mut dyn paths::Chooser> =
                interactive.then_some(&mut terminal as _);
            let picked = paths::resolve_models_with_drafter(&lookup, chooser)?;
            for path in picked.paths {
                models.push((path, Some(key.to_string()), picked.drafter.clone()));
            }
            continue;
        }
        lookup.name = Some(name);
        let chooser: Option<&mut dyn paths::Chooser> = interactive.then_some(&mut terminal as _);
        let picked = paths::resolve_models_with_drafter(&lookup, chooser)?;
        for path in picked.paths {
            models.push((path, None, picked.drafter.clone()));
        }
    }
    Ok(models)
}

/// Resolves `--mcp-config` and `--mcp-server` into deduplicated server configs.
fn resolve_mcp_configs(
    cli: &RunArgs,
) -> Result<Vec<mantle_app::tools::mcp::McpServerConfig>, Box<dyn std::error::Error>> {
    use mantle_app::tools::mcp::{load_mcp_config, parse_server_spec};
    use std::collections::BTreeSet;

    let mut configs = Vec::new();
    if let Some(path) = &cli.mcp_config {
        configs.extend(load_mcp_config(path).map_err(paths::Usage)?);
    }
    for spec in &cli.mcp_server {
        configs.push(parse_server_spec(spec).map_err(paths::Usage)?);
    }
    let mut seen = BTreeSet::new();
    for cfg in &configs {
        if !seen.insert(cfg.name.clone()) {
            return Err(paths::Usage(format!("duplicate MCP server name `{}`", cfg.name)).into());
        }
    }
    Ok(configs)
}

/// Resolves `--agent`, `--tools`, `--mcp-*`, `--workdir`, `--confirm` and
/// `--max-tool-turns` into an [`agent::AgentConfig`].
fn resolve_agent_config(cli: &RunArgs) -> Result<agent::AgentConfig, Box<dyn std::error::Error>> {
    let tools = match (&cli.tools, cli.agent) {
        (Some(spec), _) => mantle_app::tools::ToolSet::parse_list(spec).map_err(paths::Usage)?,
        (None, true) => mantle_app::tools::ToolSet::read_only(),
        (None, false) => mantle_app::tools::ToolSet::none(),
    };
    let mcp_configs = resolve_mcp_configs(cli)?;
    let has_tools = !tools.is_empty() || !mcp_configs.is_empty();
    if has_tools && cli.no_template {
        return Err(paths::Usage(
            "--agent / --tools / --mcp-* cannot be combined with --no-template".to_string(),
        )
        .into());
    }
    if has_tools && cli.tools_json.is_some() {
        return Err(paths::Usage(
            "--agent / --tools / --mcp-* cannot be combined with --tools-json".to_string(),
        )
        .into());
    }
    let workdir = match &cli.workdir {
        Some(dir) => {
            if !dir.is_dir() {
                return Err(paths::Usage(format!(
                    "--workdir {} is not an existing directory",
                    dir.display()
                ))
                .into());
            }
            dir.canonicalize().unwrap_or_else(|_| dir.clone())
        }
        None if !has_tools => std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
        None => std::env::current_dir()?,
    };
    if !cli.decide_threshold.is_finite() || !(0.0..=1.0).contains(&cli.decide_threshold) {
        return Err(paths::Usage(format!(
            "--decide-threshold {} must be between 0.0 and 1.0",
            cli.decide_threshold
        ))
        .into());
    }
    let mcp = if mcp_configs.is_empty() {
        None
    } else {
        Some(std::sync::Arc::new(
            mantle_app::tools::mcp::McpRegistry::connect_all(&mcp_configs)?,
        ))
    };
    Ok(agent::AgentConfig {
        tools,
        workdir,
        max_turns: cli.max_tool_turns,
        confirm: cli.confirm,
        mcp,
    })
}

/// One answer: load, render, stream, report. With `--continue` the exchange
/// is appended to the saved conversation.
fn once(
    model: &Path,
    cli: &RunArgs,
    cfg: &config::Config,
    seed: i64,
    prompt: &str,
    media: &MediaInput,
    agent_cfg: &agent::AgentConfig,
) -> Result<(), Box<dyn std::error::Error>> {
    let (path, history) = match cli.continue_chat {
        true => chat::latest(model)?.unzip(),
        false => (None, None),
    };
    let mut messages = prompt_messages(cli, prompt, media, history)?;
    let mut loaded = turn::load(model, cli, cfg, seed)?;
    // One-shot runs without tools never revisit the prompt prefix, so skip the
    // 2-pass `CHECKPOINT_TAIL_MARGIN` prefill split completely.
    if agent_cfg.tools.is_empty() && agent_cfg.mcp.is_none() {
        loaded.turns.set_checkpoint_prefix(false);
    }
    let outcome = agent::run_turn(
        &mut loaded,
        &mut messages,
        media,
        cli,
        seed,
        agent_cfg,
        stats_form(cli, style::Stats::Full),
    )?;
    if cli.verbose
        && let Some(reason) = loaded.turns.prefill_fallback()
    {
        style::warning(&format!("prompt ran one token at a time: {reason}"));
    }
    if cli.profile {
        print_profile(loaded.profile.as_deref(), outcome.summary.gen_tokens);
    } else if mantle_engine::profile::enabled() || mantle_engine::profile::host_moe::enabled() {
        mantle_engine::profile::dump(outcome.summary.gen_tokens as u64);
    }
    if let Some(path) = path
        && outcome.stop_reason != turn::Stop::Cancelled.label()
    {
        chat::save(&path, &loaded.name, &messages)?;
    }
    #[cfg(not(test))]
    loaded.leak_for_process_exit();
    Ok(())
}

fn prompt_messages(
    cli: &RunArgs,
    prompt: &str,
    media: &MediaInput,
    history: Option<Vec<Message>>,
) -> Result<Vec<Message>, Box<dyn std::error::Error>> {
    let mut messages = match (history, &cli.messages_json) {
        (Some(messages), _) => messages,
        (None, Some(path)) => load_messages_json(path)?,
        (None, None) => Vec::new(),
    };
    add_system(&mut messages, cli.system.as_deref());
    if !prompt.trim().is_empty() || !media.is_empty() {
        messages.push(user_message(prompt, media));
    }
    if !messages.iter().any(|m| m.role.eq_ignore_ascii_case("user")) {
        return Err(paths::Usage("no prompt: the messages have no user turn".to_string()).into());
    }
    Ok(messages)
}

/// Prints the `--profile` report for a completed turn: GPU table (if present)
/// plus CPU / host-MoE phase timings when any samples were recorded.
pub(crate) fn print_profile(report: Option<&dyn Fn() -> String>, gen_tokens: usize) {
    let mut printed = false;
    if let Some(report) = report {
        let text = report();
        if !text.is_empty() {
            eprintln!("\n{text}");
            printed = true;
        }
    }
    if mantle_engine::profile::has_samples() {
        if mantle_engine::profile::has_phase_samples() {
            println!();
        }
        mantle_engine::profile::dump(gen_tokens as u64);
        printed = true;
    }
    if !printed {
        style::notice("--profile recorded no samples for this turn");
    }
}

/// The stats form: JSON when asked for, else `default`.
fn stats_form(cli: &RunArgs, default: style::Stats) -> style::Stats {
    match cli.stats.as_str() {
        "json" => style::Stats::Json,
        _ => default,
    }
}

/// Renders the conversation for the model, or takes the last user text as is
/// with `--no-template`.
fn render_conversation(
    loaded: &turn::Loaded,
    messages: &[Message],
    cli: &RunArgs,
) -> Result<RenderedPrompt, Box<dyn std::error::Error>> {
    let tools = match &cli.tools_json {
        Some(path) => load_tools_json(path)?,
        None => Vec::new(),
    };
    render_conversation_with_tools(loaded, messages, &tools, cli, true)
}

/// Renders the conversation with an explicit tool definition list.
pub(crate) fn render_conversation_with_tools(
    loaded: &turn::Loaded,
    messages: &[Message],
    tools: &[Value],
    cli: &RunArgs,
    emit_warning: bool,
) -> Result<RenderedPrompt, Box<dyn std::error::Error>> {
    if cli.no_template {
        let text = last_user_text(messages)?.to_owned();
        let warning = no_template_bos_warning(
            &text,
            &loaded.tokenizer,
            &loaded.tok_cfg,
            &loaded.hf_cfg,
            &loaded.arch,
            cli.chat_template.as_deref(),
        );
        if emit_warning && let Some(warning) = &warning {
            style::warning(warning);
        }
        return Ok(RenderedPrompt {
            text,
            warning,
            display: Default::default(),
        });
    }
    let rendered = render_messages_prompt(
        messages,
        tools,
        last_user_text(messages).unwrap_or_default(),
        &loaded.tokenizer,
        &loaded.tok_cfg,
        &loaded.hf_cfg,
        &loaded.arch,
        cli.chat_template.as_deref(),
        cli.reasoning_effort.as_deref(),
        cli.no_thinking,
    )?;
    if emit_warning && let Some(warning) = &rendered.warning {
        style::warning(warning);
    }
    Ok(rendered)
}

fn cpu_only(draft_model: Option<&Path>) -> Result<Option<&'static str>, String> {
    let Some(path) = draft_model else {
        return Ok(None);
    };
    Ok(inspect_draft_model_kind(path)?.cpu_only_reason())
}

/// Reads the --image, --video and --audio files.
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

/// Sampling parameter overrides layered over a model's `generation_config`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct SamplerOverrides {
    pub temperature: Option<f32>,
    pub top_k: Option<i32>,
    pub top_p: Option<f32>,
    pub min_p: Option<f32>,
    pub repeat_penalty: Option<f32>,
    pub seed: Option<i64>,
}

impl SamplerOverrides {
    /// Fills any unset field in `self` from `fallback`.
    pub(crate) fn or(self, fallback: Self) -> Self {
        Self {
            temperature: self.temperature.or(fallback.temperature),
            top_k: self.top_k.or(fallback.top_k),
            top_p: self.top_p.or(fallback.top_p),
            min_p: self.min_p.or(fallback.min_p),
            repeat_penalty: self.repeat_penalty.or(fallback.repeat_penalty),
            seed: self.seed.or(fallback.seed),
        }
    }
}

/// Builds sampler settings from per-request/CLI overrides, falling back to
/// the model's `generation_config` and then built-in defaults.
pub(crate) fn build_sampler_config(
    overrides: SamplerOverrides,
    gen_defaults: &GenDefaults,
    default_seed: i64,
) -> SamplerConfig {
    SamplerConfig {
        seed: overrides.seed.unwrap_or(default_seed),
        temperature: overrides
            .temperature
            .or(gen_defaults.temperature.map(|v| v as f32))
            .unwrap_or(0.8),
        top_k: overrides
            .top_k
            .or(gen_defaults.top_k.map(|v| v as i32))
            .unwrap_or(40),
        top_p: overrides
            .top_p
            .or(gen_defaults.top_p.map(|v| v as f32))
            .unwrap_or(0.95),
        min_p: overrides.min_p.unwrap_or_default(),
        repeat_penalty: overrides
            .repeat_penalty
            .or(gen_defaults.repetition_penalty.map(|v| v as f32))
            .unwrap_or(1.1),
        ..Default::default()
    }
}

/// Builds the sampler settings from the flags (already merged with the config
/// file), then the model's `generation_config`, then defaults.
#[cfg(test)]
fn sampler_config(
    cli: &RunArgs,
    cfg: &config::Config,
    gen_defaults: &GenDefaults,
    seed: i64,
) -> SamplerConfig {
    build_sampler_config(
        SamplerOverrides {
            temperature: cli.temperature,
            top_k: cli.top_k,
            top_p: cli.top_p,
            min_p: cfg.min_p.map(|v| v as f32),
            repeat_penalty: cli.repeat_penalty,
            seed: Some(seed),
        },
        gen_defaults,
        seed,
    )
}

/// The loaded model and the backend it runs on.
pub(crate) enum Engine {
    Cpu(Box<mantle_engine::runtime::Instance>),
    #[cfg(feature = "cuda")]
    Cuda(Box<mantle_cuda::DeviceModel>),
    #[cfg(feature = "vulkan")]
    Vulkan(Box<mantle_vulkan::VulkanModel>),
}

impl Engine {
    fn arch(&self) -> &str {
        match self {
            Engine::Cpu(instance) => &instance.config.arch,
            #[cfg(feature = "cuda")]
            Engine::Cuda(device) => device.arch(),
            #[cfg(feature = "vulkan")]
            Engine::Vulkan(device) => device.arch(),
        }
    }
}

enum CudaLoadError {
    /// The model architecture or layer features have no device path.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    Unsupported(String),
    /// Shared container/model loading failed before any CUDA device work.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    Load(Box<dyn std::error::Error>),
    /// Binary built without CUDA, no GPU/driver, VRAM exhausted, or CUDA failure.
    Failed(Box<dyn std::error::Error>),
}

/// Decides whether a CUDA load failure falls back to the CPU or is an error.
///
/// `Unsupported` always falls back (ADR-015). `Load` always errors because CPU
/// loading runs the same container validation. `Failed` falls back under `auto`
/// and is an error under `cuda`.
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
        CudaLoadError::Load(error) => Err(error),
        CudaLoadError::Failed(error) if backend == "cuda" => Err(error),
        CudaLoadError::Failed(error) => Ok(Some(match cuda_built {
            true => format!("backend {label}: using CPU ({error})"),
            // Warn, or CPU results get mistaken for GPU results.
            false => format!(
                "backend {label}: this build has no CUDA (just build-cuda); \
                 running on the CPU"
            ),
        })),
    }
}

/// Loads the model on the `--backend` backend. See [`resolve_cuda_fallback`]
/// for when CUDA falls back to the CPU.
fn load_engine(
    req: &BackendRequest<'_>,
    container: &ContainerSet,
    load_opts: &LoadOptions,
) -> Result<Engine, Box<dyn std::error::Error>> {
    let backend = req.backend.trim().to_ascii_lowercase();
    let draft_kind = req
        .draft_model
        .map(inspect_draft_model_kind)
        .transpose()
        .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
    if let Some(kind) = draft_kind {
        kind.check_backend(&backend, "load")
            .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
    }
    if matches!(backend.as_str(), "cuda" | "vulkan")
        && let Some(why) = req.cpu_only
    {
        return Err(why.into());
    }
    if req.mtp && backend == "vulkan" {
        return Err(
            "--mtp is not supported on the Vulkan backend (use --backend cpu or --backend cuda)"
                .into(),
        );
    }
    if req.fp4_kv && matches!(backend.as_str(), "cpu" | "vulkan") {
        return Err(format!("--cache-type fp4 is only supported on CUDA, not {backend}").into());
    }
    let force_cuda = matches!(draft_kind, Some(DraftModelKind::Sidecar(_)));
    let try_cuda = match backend.as_str() {
        "cpu" | "vulkan" => false,
        "cuda" => true,
        _ => force_cuda || req.cpu_only.is_none(),
    };
    let try_vulkan = if draft_kind.is_some() {
        false
    } else {
        match backend.as_str() {
            "cpu" | "cuda" => false,
            "vulkan" => true,
            _ => req.cpu_only.is_none() && cfg!(feature = "vulkan"),
        }
    };
    if try_cuda {
        match load_cuda(req, container, load_opts) {
            Ok(engine) => return Ok(engine),
            Err(error) => {
                if force_cuda {
                    return match error {
                        CudaLoadError::Unsupported(reason) => Err(reason.into()),
                        CudaLoadError::Load(err) | CudaLoadError::Failed(err) => Err(err),
                    };
                }
                if backend == "cuda" || !try_vulkan {
                    if let Some(notice) =
                        resolve_cuda_fallback(&backend, cfg!(feature = "cuda"), error)?
                    {
                        style::notice(&notice);
                    }
                } else if let CudaLoadError::Load(err) = error {
                    return Err(err);
                }
            }
        }
    }
    if try_vulkan {
        match load_vulkan(req, container, load_opts) {
            Ok(engine) => {
                if req.mtp {
                    style::notice(
                        "backend auto: --mtp is not supported on Vulkan; running without MTP",
                    );
                }
                return Ok(engine);
            }
            Err(error) => {
                if let Some(notice) = resolve_vulkan_fallback(&backend, error)? {
                    style::notice(&notice);
                }
            }
        }
    }
    if req.fp4_kv {
        return Err("--cache-type fp4 requires CUDA (no CPU fallback)".into());
    }
    let label = req.model.display().to_string();
    let instance = load_model_from_set(container, &label, req.max_context.unwrap_or(0), load_opts)?;
    Ok(Engine::Cpu(Box::new(instance)))
}

fn resolve_vulkan_fallback(
    backend: &str,
    error: CudaLoadError,
) -> Result<Option<String>, Box<dyn std::error::Error>> {
    let label = if backend == "vulkan" {
        "vulkan"
    } else {
        "auto"
    };
    match error {
        CudaLoadError::Unsupported(reason) => {
            Ok(Some(format!("backend {label}: using CPU ({reason})")))
        }
        CudaLoadError::Load(error) => Err(error),
        CudaLoadError::Failed(error) if backend == "vulkan" => Err(error),
        CudaLoadError::Failed(error) => Ok(Some(format!("backend {label}: using CPU ({error})"))),
    }
}

#[cfg(feature = "vulkan")]
fn load_vulkan(
    req: &BackendRequest<'_>,
    container: &ContainerSet,
    load_opts: &LoadOptions,
) -> Result<Engine, CudaLoadError> {
    use mantle_vulkan::{VulkanDeviceOptions, VulkanError, VulkanKvType, VulkanModel};
    let kv_type = match load_opts.cache_type {
        KvDtype::Q8 => VulkanKvType::Q8,
        KvDtype::F16 | KvDtype::F32 => VulkanKvType::F16,
    };
    let mut options = VulkanDeviceOptions {
        max_context: match req.max_context {
            None | Some(0) => usize::MAX,
            Some(context) => context,
        },
        kv_type,
        disable_swa: load_opts.disable_swa,
        fit_context: req
            .max_context
            .is_none()
            .then_some(crate::fit::MIN_FITTED_CONTEXT),
        profile: req.profile,
        ..VulkanDeviceOptions::default()
    };
    let label = req.model.display().to_string();
    let mut loaded = VulkanModel::load_from_set(container, &label, &options);
    if matches!(
        &loaded,
        Err(VulkanError::Unsupported(reason))
            if options.kv_type == VulkanKvType::Q8 && reason.contains("Q8")
    ) {
        eprintln!("mantle: model geometry is not 32-aligned for Q8 KV; using F16 KV on Vulkan");
        options.kv_type = VulkanKvType::F16;
        loaded = VulkanModel::load_from_set(container, &label, &options);
    }
    match loaded {
        Ok(device) => Ok(Engine::Vulkan(Box::new(device))),
        Err(VulkanError::Unsupported(reason)) => Err(CudaLoadError::Unsupported(reason)),
        Err(VulkanError::Load(err)) => Err(CudaLoadError::Load(Box::new(err))),
        Err(err) => Err(CudaLoadError::Failed(Box::new(err))),
    }
}

#[cfg(not(feature = "vulkan"))]
fn load_vulkan(
    _req: &BackendRequest<'_>,
    _container: &ContainerSet,
    _load_opts: &LoadOptions,
) -> Result<Engine, CudaLoadError> {
    Err(CudaLoadError::Failed(
        "this binary was built without Vulkan (cargo build --features vulkan)".into(),
    ))
}

/// The `--cache-type` spellings, shared by `run` and `trace`.
fn kv_dtype(name: &str) -> KvDtype {
    match name {
        "f32" => KvDtype::F32,
        "f16" => KvDtype::F16,
        "q8" => KvDtype::Q8,
        _ => KvDtype::Q8,
    }
}

#[cfg(feature = "cuda")]
fn device_kv_type(cache_type: KvDtype, fp4_kv: bool) -> mantle_cuda::DeviceKvType {
    if fp4_kv {
        return mantle_cuda::DeviceKvType::Fp4;
    }
    match cache_type {
        KvDtype::Q8 => mantle_cuda::DeviceKvType::Q8,
        // CUDA has no f32 KV cache.
        KvDtype::F16 | KvDtype::F32 => mantle_cuda::DeviceKvType::F16,
    }
}

pub(crate) fn parse_loop_exit_args(
    rule: Option<&str>,
    policy: &str,
) -> Result<
    Option<(
        mantle_engine::inkling::AdaptiveExitRule,
        mantle_engine::inkling::KvSkipPolicy,
    )>,
    String,
> {
    let Some(raw) = rule else {
        return Ok(None);
    };
    let parsed_rule = mantle_engine::inkling::AdaptiveExitRule::parse(raw)?;
    let parsed_policy = mantle_engine::inkling::KvSkipPolicy::parse(policy)?;
    Ok(Some((parsed_rule, parsed_policy)))
}

#[cfg(feature = "cuda")]
fn load_cuda(
    req: &BackendRequest<'_>,
    container: &ContainerSet,
    load_opts: &LoadOptions,
) -> Result<Engine, CudaLoadError> {
    use mantle_cuda::{
        Cuda, DeviceError, DeviceKvType, DeviceModel, DeviceOptions, MmaTerms, MoePlacement,
    };
    let cuda = Cuda::new().map_err(|err| CudaLoadError::Failed(Box::new(err)))?;
    let draft_kind = req
        .draft_model
        .map(inspect_draft_model_kind)
        .transpose()
        .map_err(|err| CudaLoadError::Load(err.into()))?;
    let sidecar_vram_reserve = if let Some(draft_path) = req.draft_model {
        let include_codebooks = matches!(
            req.draft_codebook_placement,
            DraftCodebookPlacementArg::Device
        );
        match estimate_sidecar_vram_reserve(draft_path, include_codebooks, req.max_context) {
            Ok(Some(reserve)) => reserve,
            Ok(None) => 0,
            Err(err) => return Err(CudaLoadError::Load(err.into())),
        }
    } else {
        0
    };
    let host_only = std::env::var("MANTLE_HOST_EXPERTS").ok().is_some_and(|v| {
        let trimmed = v.trim();
        trimmed == "1"
            || trimmed.eq_ignore_ascii_case("true")
            || trimmed.eq_ignore_ascii_case("yes")
    });
    let sidecar_arch = match draft_kind {
        Some(DraftModelKind::Sidecar(arch)) => Some(arch),
        _ => None,
    };
    let mut options = DeviceOptions {
        // 0 means the model maximum, as on the CPU; the loader clamps to it.
        max_context: match req.max_context {
            None | Some(0) => usize::MAX,
            Some(context) => context,
        },
        sidecar_vram_reserve,
        sidecar_arch,
        kv_type: device_kv_type(load_opts.cache_type, req.fp4_kv),
        disable_swa: load_opts.disable_swa,
        fit_context: req
            .max_context
            .is_none()
            .then_some(crate::fit::MIN_FITTED_CONTEXT),
        moe_placement: Some(if host_only {
            MoePlacement::HostOnly
        } else {
            MoePlacement::Auto
        }),
        loop_passes: req.loops,
        loop_passes_optional: req.loops_optional,
        mma_terms: MmaTerms::from_env_value(std::env::var("MANTLE_CUDA_MMA_TERMS").ok().as_deref()),
        profile: req.profile,
        mtp: req.mtp,
        mtp_steps: req.mtp_steps,
        specache: req.specache.map(SpecacheCliOpts::to_device_options),
        draft_verify_rollback: req.draft_verify_rollback.to_device_policy(),
        ..DeviceOptions::default()
    };
    let label = req.model.display().to_string();
    let mut loaded = DeviceModel::load_from_set(cuda, container, &label, &options);
    if matches!(
        &loaded,
        Err(DeviceError::Unsupported(reason))
            if options.kv_type == DeviceKvType::Q8 && reason.contains("Q8 KV cache requires")
    ) {
        eprintln!("mantle: model geometry is not 32-aligned for Q8 KV; using F16 KV on CUDA");
        let retry_cuda = Cuda::new().map_err(|err| CudaLoadError::Failed(Box::new(err)))?;
        options.kv_type = DeviceKvType::F16;
        loaded = DeviceModel::load_from_set(retry_cuda, container, &label, &options);
    }
    let retry_host_only = matches!(
        &loaded,
        Err(err) if is_cuda_oom(err) && options.moe_placement != Some(MoePlacement::HostOnly)
    );
    if retry_host_only {
        eprintln!(
            "mantle: CUDA out of memory while loading; retrying with MoE experts on host memory"
        );
        let retry_cuda = Cuda::new().map_err(|err| CudaLoadError::Failed(Box::new(err)))?;
        options.moe_placement = Some(MoePlacement::HostOnly);
        loaded = DeviceModel::load_from_set(retry_cuda, container, &label, &options);
    }
    match loaded {
        Ok(mut device) => {
            if let Some(cfg) = req.loop_exit {
                device
                    .set_adaptive_loop(Some(cfg))
                    .map_err(|err| CudaLoadError::Failed(Box::new(err)))?;
            }
            if let Some(draft_path) = req.draft_model {
                if req.mtp {
                    return Err(CudaLoadError::Failed(
                        "--mtp and --draft-model cannot be combined".into(),
                    ));
                }
                let hf_bytes = container
                    .primary()
                    .read_metadata_section(SectionType::HF_CONFIG_JSON)
                    .map_err(|err| CudaLoadError::Load(Box::new(err)))?
                    .ok_or_else(|| {
                        CudaLoadError::Load(
                            "target container is missing HF_CONFIG_JSON for sidecar validation"
                                .into(),
                        )
                    })?;
                let target_hf_cfg = mantle_engine::load_hf_config_bytes(&hf_bytes)
                    .map_err(|err| CudaLoadError::Load(Box::new(err)))?;
                let attach_res = match draft_kind {
                    Some(DraftModelKind::DSpark) => {
                        device.attach_dspark(draft_path, &target_hf_cfg)
                    }
                    _ => device
                        .attach_sidecar(
                            draft_path,
                            &target_hf_cfg,
                            req.draft_codebook_placement.to_device_placement(),
                        )
                        .map(|_| ()),
                };
                attach_res.map_err(|err| match err {
                    DeviceError::Unsupported(reason) => CudaLoadError::Unsupported(reason),
                    DeviceError::Load(e) => CudaLoadError::Load(Box::new(e)),
                    other => CudaLoadError::Failed(Box::new(other)),
                })?;
                if req.draft_tokens > 0 {
                    device
                        .set_sidecar_draft_tokens(Some(req.draft_tokens))
                        .map_err(|err| CudaLoadError::Failed(Box::new(err)))?;
                }
                if matches!(draft_kind, Some(DraftModelKind::DSpark)) || req.draft_confidence != 0.0
                {
                    device
                        .set_sidecar_confidence(req.draft_confidence)
                        .map_err(|err| CudaLoadError::Failed(Box::new(err)))?;
                }
            }
            Ok(Engine::Cuda(Box::new(device)))
        }
        Err(DeviceError::Unsupported(reason)) => Err(CudaLoadError::Unsupported(reason)),
        Err(DeviceError::Load(err)) => Err(CudaLoadError::Load(Box::new(err))),
        Err(err) if is_cuda_oom(&err) => Err(CudaLoadError::Failed(Box::new(
            std::io::Error::other(format!(
                "{err}\n  hint: retry with --cache-type fp4 (-ct fp4), a smaller context (-c <smaller context>), or --backend cpu"
            )),
        ))),
        Err(err) => Err(CudaLoadError::Failed(Box::new(err))),
    }
}

/// True when a device load failed because CUDA could not allocate memory
/// (cudaErrorMemoryAllocation, code 2, or an equivalent out-of-memory message).
#[cfg(feature = "cuda")]
fn is_cuda_oom(err: &mantle_cuda::DeviceError) -> bool {
    match err {
        mantle_cuda::DeviceError::Cuda(error) => {
            error.code() == 2
                || error
                    .to_string()
                    .to_ascii_lowercase()
                    .contains("out of memory")
        }
        _ => false,
    }
}

#[cfg(not(feature = "cuda"))]
fn load_cuda(
    _req: &BackendRequest<'_>,
    _container: &ContainerSet,
    _load_opts: &LoadOptions,
) -> Result<Engine, CudaLoadError> {
    Err(CudaLoadError::Failed(
        "this binary was built without CUDA (cargo build --features cuda)".into(),
    ))
}

/// Adds or replaces the system message at the start.
fn add_system(messages: &mut Vec<Message>, system: Option<&str>) {
    let Some(system) = system else {
        return;
    };
    let message = Message {
        role: "system".to_string(),
        content: Some(Value::String(system.to_string())),
        ..Default::default()
    };
    match messages.first_mut() {
        Some(first) if first.role.eq_ignore_ascii_case("system") => *first = message,
        _ => messages.insert(0, message),
    }
}

/// A user turn: the prompt, with one block per media item before it.
fn user_message(prompt: &str, media: &MediaInput) -> Message {
    Message {
        role: "user".to_string(),
        content: Some(media_content(prompt, media)),
        ..Default::default()
    }
}

/// An assistant turn.
fn assistant_message(text: impl Into<String>) -> Message {
    Message {
        role: "assistant".to_string(),
        content: Some(Value::String(text.into())),
        ..Default::default()
    }
}

fn last_user_text(messages: &[Message]) -> Result<&str, &'static str> {
    for msg in messages.iter().rev() {
        if msg.role.eq_ignore_ascii_case("user")
            && let Some(text) = msg.text()
        {
            return Ok(text);
        }
    }
    Err("no user text message found for --no-template")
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
pub(crate) fn render_messages_prompt(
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
    let resolved = prompt_template(template_override, tok_cfg, hf_cfg, arch);

    let bos = tokenizer
        .bos_id()
        .map(|id| tokenizer.token_string(id))
        .unwrap_or_default();
    let eos = tokenizer
        .eos_id()
        .map(|id| tokenizer.token_string(id))
        .unwrap_or_default();

    // Convert the effort to the form the template expects.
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
        bos_token: bos,
        eos_token: eos,
        add_bos: tokenizer.add_bos(),
        add_generation_prompt: true,
        disable_thinking: no_thinking,
        messages,
        tools,
        today: None,
        reasoning_effort: effort_value,
        // A caller-supplied template must not silently become an architecture
        // default. Embedded templates retain the engine's compatibility fallback.
        engine: if template_override.is_some_and(|s| !s.trim().is_empty()) {
            TemplateEngine::Jinja
        } else {
            TemplateEngine::Auto
        },
    })?;
    let text = if rendered.matched {
        rendered.output
    } else {
        fallback_prompt.to_owned()
    };
    Ok(RenderedPrompt {
        text,
        warning: effort_warning,
        // From the template, not the architecture name.
        display: resolved.display.clone(),
    })
}

/// Warns when `--no-template` leaves off a leading BOS token that the model's
/// template emits because the tokenizer sets `add_bos=false`.
pub(crate) fn no_template_bos_warning(
    text: &str,
    tokenizer: &Tokenizer,
    tok_cfg: &[u8],
    hf_cfg: &[u8],
    arch: &str,
    template_override: Option<&str>,
) -> Option<String> {
    if tokenizer.add_bos() {
        return None;
    }
    let bos = tokenizer.bos_id().map(|id| tokenizer.token_string(id))?;
    if bos.is_empty() || text.starts_with(bos) {
        return None;
    }
    let resolved = prompt_template(template_override, tok_cfg, hf_cfg, arch);
    let probe = [Message {
        role: "user".to_string(),
        content: Some(Value::String(String::new())),
        ..Message::default()
    }];
    let rendered = mantle_app::template::render(&TemplateOptions {
        template: &resolved.template,
        arch,
        bos_token: bos,
        eos_token: tokenizer
            .eos_id()
            .map(|id| tokenizer.token_string(id))
            .unwrap_or_default(),
        add_bos: false,
        add_generation_prompt: false,
        disable_thinking: false,
        messages: &probe,
        tools: &[],
        today: None,
        reasoning_effort: None,
        engine: if template_override.is_some_and(|s| !s.trim().is_empty()) {
            TemplateEngine::Jinja
        } else {
            TemplateEngine::Auto
        },
    })
    .ok()?;
    if !rendered.matched || !rendered.output.starts_with(bos) {
        return None;
    }
    Some(format!(
        "--no-template omits {bos} (tokenizer has add_bos=false, template emits {bos}); \
         prefix the prompt with {bos} if the model expects a BOS sink"
    ))
}

/// A rendered prompt and the tags used to display the reply.
#[derive(Debug)]
pub(crate) struct RenderedPrompt {
    pub(crate) text: String,
    pub(crate) warning: Option<String>,
    pub(crate) display: mantle_app::template::DisplayTags,
}

/// Builds the user message: the prompt alone, or one block per media item
/// followed by the text. The template turns each media block into a
/// placeholder, which the engine replaces with embeddings.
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
        let mut short = parse_run(&["-m", "m.mcf", "-p", "hello"]);
        for cli in [&mut positional, &mut flagged, &mut short] {
            assert_eq!(coalesce_run(cli), ["m.mcf"]);
            assert_eq!(cli.prompt, "hello");
        }
    }

    /// With `-m` given, a lone positional is the prompt; with no model named,
    /// a positional with spaces is the prompt for the chosen model.
    #[test]
    fn a_lone_positional_is_the_prompt_when_it_cannot_be_the_model() {
        let mut cli = parse_run(&["-m", "a", "-m", "b", "hello"]);
        assert_eq!(coalesce_run(&mut cli), ["a", "b"]);
        assert_eq!(cli.prompt, "hello");

        let mut cli = parse_run(&["why is the sky blue"]);
        assert!(coalesce_run(&mut cli).is_empty());
        assert_eq!(cli.prompt, "why is the sky blue");

        let mut cli = parse_run(&["granite"]);
        assert_eq!(coalesce_run(&mut cli), ["granite"]);
        assert_eq!(cli.prompt, "");

        let mut cli = parse_run(&[]);
        assert!(
            coalesce_run(&mut cli).is_empty(),
            "no model: the menu decides"
        );
    }

    /// Where the prompt comes from, given what is a terminal.
    #[test]
    fn the_prompt_comes_from_the_arguments_then_stdin_then_a_conversation() {
        let mode = |argv: &[&str], stdin_tty: bool, stdout_tty: bool, piped: &str| {
            let mut cli = parse_run(argv);
            coalesce_run(&mut cli);
            prompt_mode(&mut cli, stdin_tty, stdout_tty, &mut piped.as_bytes())
        };
        assert_eq!(
            mode(&["m", "hi"], false, false, "ignored").unwrap(),
            Mode::Once("hi".into())
        );
        assert_eq!(
            mode(&["m"], false, false, "from a pipe\n").unwrap(),
            Mode::Once("from a pipe\n".into())
        );
        assert_eq!(mode(&["m"], true, true, "").unwrap(), Mode::Chat);
        let empty = mode(&["m"], false, true, "  \n").expect_err("empty stdin");
        assert!(empty.0.contains("stdin was empty"), "{empty}");
        let piped_out = mode(&["m"], true, false, "").expect_err("nowhere to talk");
        assert!(piped_out.0.contains("needs a terminal"), "{piped_out}");
        assert_eq!(
            mode(&["m", "--messages-json", "x.json"], true, true, "").unwrap(),
            Mode::Once(String::new()),
            "messages without --continue answer once"
        );
        assert_eq!(
            mode(
                &["m", "--messages-json", "x.json", "--continue"],
                true,
                true,
                ""
            )
            .unwrap(),
            Mode::Chat
        );
        assert_eq!(
            mode(&["m", "-"], false, true, "from dash\n").unwrap(),
            Mode::Once("from dash\n".into())
        );
        assert_eq!(
            mode(&["-m", "m", "-"], false, true, "from flag model dash\n").unwrap(),
            Mode::Once("from flag model dash\n".into())
        );
        assert_eq!(
            mode(&["-m", "m", "-p", "-"], false, true, "from -p dash\n").unwrap(),
            Mode::Once("from -p dash\n".into())
        );
        let mut lone_dash = parse_run(&["-"]);
        assert!(coalesce_run(&mut lone_dash).is_empty());
        assert_eq!(lone_dash.prompt, "-");
        assert_eq!(
            mode(&["-"], false, true, "default model dash\n").unwrap(),
            Mode::Once("default model dash\n".into())
        );
        let dash_tty = mode(&["-m", "m", "-"], true, true, "").expect_err("dash on tty");
        assert!(
            dash_tty.0.contains("reads the prompt from stdin"),
            "{dash_tty}"
        );
        let dash_empty = mode(&["-m", "m", "-"], false, true, "  \n").expect_err("empty dash");
        assert!(dash_empty.0.contains("stdin was empty"), "{dash_empty}");
    }

    #[test]
    fn steps_run_until_the_model_stops_unless_capped() {
        assert_eq!(parse_run(&["m", "p"]).steps, -1);
        assert_eq!(parse_run(&["m", "p", "-n", "5"]).steps, 5);
    }

    #[test]
    fn a_system_message_goes_first_and_replaces_an_old_one() {
        let mut messages = vec![user_message("hi", &MediaInput::default())];
        add_system(&mut messages, Some("one"));
        add_system(&mut messages, Some("two"));
        let roles: Vec<(&str, Option<&str>)> = messages
            .iter()
            .map(|m| (m.role.as_str(), m.text()))
            .collect();
        assert_eq!(roles, [("system", Some("two")), ("user", Some("hi"))]);
    }

    #[test]
    fn raw_prompt_fallback_is_only_for_unmatched_renderers() {
        let (mut loaded, _) = agent::tests::mock_loaded_steps(Vec::new());
        let mut cli = run_args(&[]);
        let media = MediaInput::default();
        let mut messages = vec![user_message("question", &media)];
        loaded.arch = "unmatched".into();
        assert_eq!(
            render_conversation(&loaded, &messages, &cli).unwrap().text,
            "question"
        );

        loaded.arch = "qwen3".into();
        cli.chat_template = Some("{{ raise_exception('bad request') }}".into());
        let error = render_conversation(&loaded, &messages, &cli).expect_err("Jinja error");
        assert!(error.to_string().contains("bad request"), "{error}");

        cli.chat_template = None;
        loaded.arch = "mistral3".into();
        messages.push(user_message("second user", &media));
        let error = render_conversation(&loaded, &messages, &cli).expect_err("invalid roles");
        assert!(error.to_string().contains("must alternate"), "{error}");
    }

    #[test]
    fn errors_carry_one_prefix_and_usage_errors_are_marked() {
        let usage: Box<dyn std::error::Error> = Box::new(paths::Usage("bad".into()));
        assert_eq!(error_line(usage.as_ref()), "mantle: bad");
        assert!(usage.is::<paths::Usage>());
        let exit: Box<dyn std::error::Error> = Box::new(inspect::Exit("error: gone".into()));
        assert_eq!(error_line(exit.as_ref()), "mantle: gone");
        let exit: Box<dyn std::error::Error> = Box::new(inspect::Exit("config: exists".into()));
        assert_eq!(error_line(exit.as_ref()), "config: exists");
    }

    /// Clap rejects arguments that use both forms or omit a required argument.
    /// Commands with more than one slot resolve theirs with `Positionals`
    /// instead; `app/tests/positionals.rs` covers them.
    #[test]
    fn positional_and_flag_pairs_are_checked_by_clap() {
        use clap::error::ErrorKind::{ArgumentConflict, MissingRequiredArgument};
        let cases: &[(&[&str], clap::error::ErrorKind)] = &[
            (
                &["benchmark", "--model", "m.mcf", "m.mcf"],
                ArgumentConflict,
            ),
            (&["benchmark"], MissingRequiredArgument),
            (&["inspect", "--model", "m.mcf", "m.mcf"], ArgumentConflict),
            (&["inspect"], MissingRequiredArgument),
            (&["trace", "m.mcf"], MissingRequiredArgument),
            (
                &["trace", "m.mcf", "hi", "--prompt", "hi"],
                ArgumentConflict,
            ),
            (&["show", "m.mcf", "--model", "m.mcf"], ArgumentConflict),
            (
                &["list-models", "d", "--models-path", "d"],
                ArgumentConflict,
            ),
        ];
        for (argv, kind) in cases {
            let full = std::iter::once("mantle").chain(argv.iter().copied());
            let error = Cli::try_parse_from(full).expect_err(&format!("{argv:?} must fail"));
            assert_eq!(error.kind(), *kind, "{argv:?}: {error}");
        }
        for argv in [
            &["run"][..],
            &["run", "-m", "m.mcf", "hello"],
            &["show"],
            &["list-models"],
            &["quantize", "a.mcf"],
            &["pack", "dir"],
        ] {
            let full = std::iter::once("mantle").chain(argv.iter().copied());
            if let Err(error) = Cli::try_parse_from(full) {
                panic!("{argv:?} is optional and must parse: {error}");
            }
        }
    }

    /// Parses `mantle run` with these arguments.
    fn parse_run(argv: &[&str]) -> RunArgs {
        let mut full = vec!["mantle", "run"];
        full.extend_from_slice(argv);
        let matches = Cli::command()
            .try_get_matches_from(normalize_args(full))
            .unwrap_or_else(|err| panic!("parse {argv:?}: {err}"));
        match Commands::from_arg_matches(&matches).expect("args") {
            Commands::Run(args) => *args,
            other => panic!("expected run, got {other:?}"),
        }
    }

    /// Parses `mantle run --model m.mcf --prompt p` plus `extra`, then applies
    /// `cfg`.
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
            min_p: Some(0.02),
            max_context: Some(2048),
            steps: Some(64),
            seed: Some(7),
            backend: "cpu".to_string(),
            ..config::Config::default()
        }
    }

    #[test]
    fn a_build_without_cuda_says_so_under_auto() {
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
        // `MANTLE_MODELS_DIR` overrides the config file, and `just` sets it from
        // `.env`.
        match std::env::var("MANTLE_MODELS_DIR") {
            Ok(from_env) => assert_eq!(args.models_path.as_deref(), Some(from_env.as_str())),
            Err(_) => assert_eq!(args.models_path.as_deref(), Some("/cfg/models")),
        }
        assert_eq!(args.max_context, Some(2048));
        assert_eq!(args.steps, 64);
        assert_eq!(args.seed, Some(7));
        assert_eq!(args.backend, "cpu");
    }

    /// `min_p` comes from the config file when it has one.
    #[test]
    fn config_min_p_reaches_the_sampler() {
        let cfg = config_file();
        let args = applied(&[], &cfg);
        let defaults = GenDefaults::default();
        assert_eq!(sampler_config(&args, &cfg, &defaults, 0).min_p, 0.02);
        assert_eq!(
            sampler_config(&args, &config::Config::default(), &defaults, 0).min_p,
            0.0
        );
    }

    /// Config sampling keys beat the model's `generation_config`, and a flag
    /// beats both.
    #[test]
    fn config_sampling_keys_sit_between_flags_and_the_model() {
        let cfg = config::Config {
            temperature: Some(0.5),
            top_k: Some(20),
            top_p: Some(0.7),
            repeat_penalty: Some(1.3),
            ..config::Config::default()
        };
        let model = GenDefaults {
            temperature: Some(0.6),
            top_k: Some(30),
            top_p: Some(0.9),
            repetition_penalty: Some(1.05),
            ..GenDefaults::default()
        };
        let from_cfg = sampler_config(&applied(&[], &cfg), &cfg, &model, 0);
        assert_eq!(
            (
                from_cfg.temperature,
                from_cfg.top_k,
                from_cfg.top_p,
                from_cfg.repeat_penalty
            ),
            (0.5, 20, 0.7, 1.3)
        );
        let args = applied(
            &[
                "--temp",
                "0.1",
                "--top-k",
                "2",
                "--top-p",
                "0.3",
                "--repeat-penalty",
                "1.0",
            ],
            &cfg,
        );
        let from_flags = sampler_config(&args, &cfg, &model, 0);
        assert_eq!(
            (
                from_flags.temperature,
                from_flags.top_k,
                from_flags.top_p,
                from_flags.repeat_penalty
            ),
            (0.1, 2, 0.3, 1.0)
        );
        let empty = config::Config::default();
        let from_model = sampler_config(&applied(&[], &empty), &empty, &model, 0);
        assert_eq!(
            (
                from_model.temperature,
                from_model.top_k,
                from_model.top_p,
                from_model.repeat_penalty
            ),
            (0.6, 30, 0.9, 1.05)
        );
    }

    /// A flag overrides the config file even when it has a default.
    #[test]
    fn an_explicit_flag_beats_the_config_file() {
        let cfg = config_file();
        assert_eq!(applied(&["-c", "512"], &cfg).max_context, Some(512));
        assert_eq!(applied(&["-n", "5"], &cfg).steps, 5);
        assert_eq!(applied(&["--seed", "3"], &cfg).seed, Some(3));
        assert_eq!(applied(&["--backend", "auto"], &cfg).backend, "auto");
        assert_eq!(
            applied(&["--models-path", "/flag/models"], &cfg)
                .models_path
                .as_deref(),
            Some("/flag/models")
        );
    }

    /// Every alias of a sampling flag sets its value.
    #[test]
    fn sampling_flags_and_their_aliases_reach_the_sampler() {
        let cfg = config_file();
        let defaults = GenDefaults::default();
        for flag in ["--temp", "--temperature"] {
            let args = applied(&[flag, "0.9"], &cfg);
            assert_eq!(
                sampler_config(&args, &cfg, &defaults, 0).temperature,
                0.9,
                "{flag}"
            );
        }
        for flag in ["--top-k", "--top_k"] {
            let args = applied(&[flag, "9"], &cfg);
            assert_eq!(sampler_config(&args, &cfg, &defaults, 0).top_k, 9, "{flag}");
        }
        for flag in ["--top-p", "--top_p"] {
            let args = applied(&[flag, "0.8"], &cfg);
            assert_eq!(
                sampler_config(&args, &cfg, &defaults, 0).top_p,
                0.8,
                "{flag}"
            );
        }
        for flag in ["--repeat-penalty", "--repeat_penalty"] {
            let args = applied(&[flag, "1.9"], &cfg);
            assert_eq!(
                sampler_config(&args, &cfg, &defaults, 0).repeat_penalty,
                1.9,
                "{flag}"
            );
        }
    }

    #[test]
    fn lookup_index_is_an_optional_run_directory() {
        let args = run_args(&["--lookup", "4", "--lookup-index", "/tmp/workspace"]);
        assert_eq!(args.lookup, 4);
        assert_eq!(
            args.lookup_index.as_deref(),
            Some(Path::new("/tmp/workspace"))
        );
        assert!(run_args(&[]).lookup_index.is_none());
    }

    #[test]
    fn max_context_is_unset_by_default_and_takes_its_aliases() {
        // Unset asks for the model maximum fitted to memory.
        assert_eq!(run_args(&[]).max_context, None);
        assert_eq!(run_args(&["-c", "0"]).max_context, Some(0));
        for flag in ["-c", "--max-context", "--max-ctx", "--ctx"] {
            assert_eq!(run_args(&[flag, "512"]).max_context, Some(512), "{flag}");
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

    fn dummy_container() -> ContainerSet {
        let mut w = mcf::Writer::new(std::io::Cursor::new(Vec::new())).expect("writer");
        w.write_section(SectionType::HF_CONFIG_JSON, 1, b"{}")
            .expect("cfg");
        w.finalise().expect("finalise");
        let file = File::from_bytes(w.into_inner().into_inner()).expect("parse");
        ContainerSet::from_file(file).expect("set")
    }

    fn write_stub_mcf(name: &str, hf_json: &[u8]) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("mantle-draft-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("mkdir temp draft dir");
        let path = dir.join(name);
        let mut w = mcf::Writer::new(std::io::Cursor::new(Vec::new())).expect("writer");
        w.write_section(SectionType::HF_CONFIG_JSON, 1, hf_json)
            .expect("cfg");
        w.finalise().expect("finalise");
        std::fs::write(&path, w.into_inner().into_inner()).expect("write temp mcf");
        path
    }

    #[test]
    fn draft_model_rejects_vulkan_for_dspark_and_cpu_for_dflash2() {
        unsafe {
            std::env::remove_var("MANTLE_BACKEND");
            std::env::remove_var("MANTLE_DRAFT_MODEL");
        }
        let dspark = write_stub_mcf(
            "dspark_stub.mcf",
            br#"{"architectures":["Qwen3DSparkModel"]}"#,
        );
        let dspark_str = dspark.to_str().expect("utf8 path");
        let load_opts = LoadOptions::default();
        let paths = TokenizerPaths::default();
        let container = dummy_container();

        assert_eq!(cpu_only(Some(dspark.as_path())), Ok(None));
        let vulkan_args = run_args(&["--backend", "vulkan", "--draft-model", dspark_str]);
        let error = load_engine(&bench_request(&vulkan_args, &paths), &container, &load_opts)
            .err()
            .expect("must refuse DSpark on Vulkan");
        assert!(error.to_string().contains("DSpark"), "{error}");
        assert!(error.to_string().contains("cpu or cuda only"), "{error}");

        let dflash = write_stub_mcf(
            "dflash2_stub.mcf",
            br#"{"architectures":["DFlash2DraftModel"]}"#,
        );
        let dflash_str = dflash.to_str().expect("utf8 path");
        let sidecar_args = run_args(&["--backend", "cuda", "--draft-model", dflash_str]);
        assert_eq!(cpu_only(sidecar_args.draft_model.as_deref()), Ok(None));
        assert_eq!(
            inspect_draft_model_kind(&dflash),
            Ok(DraftModelKind::Sidecar(mantle_engine::SidecarArch::DFlash2))
        );
        let dflash_cpu_args = run_args(&["--backend", "cpu", "--draft-model", dflash_str]);
        let dflash_cpu_err = load_engine(
            &bench_request(&dflash_cpu_args, &paths),
            &container,
            &load_opts,
        )
        .err()
        .expect("must refuse DFlash2 on CPU");
        assert!(
            dflash_cpu_err.to_string().contains("DFlash2"),
            "{dflash_cpu_err}"
        );
        assert!(
            dflash_cpu_err.to_string().contains("backend: cuda"),
            "{dflash_cpu_err}"
        );

        let dspine = write_stub_mcf(
            "dspine2_stub.mcf",
            br#"{"architectures":["Qwen4DSpine2DraftModel"]}"#,
        );
        let dspine_str = dspine.to_str().expect("utf8 path");
        let dspine_vulkan_args = run_args(&["--backend", "vulkan", "--draft-model", dspine_str]);
        let dspine_err = load_engine(
            &bench_request(&dspine_vulkan_args, &paths),
            &container,
            &load_opts,
        )
        .err()
        .expect("must refuse DSpine2 on Vulkan");
        assert!(dspine_err.to_string().contains("DSpine2"), "{dspine_err}");
        assert!(
            dspine_err.to_string().contains("backend: cuda"),
            "{dspine_err}"
        );

        let vulkan_mtp_args = run_args(&["--backend", "vulkan", "--mtp"]);
        let vulkan_mtp_err = load_engine(
            &bench_request(&vulkan_mtp_args, &paths),
            &container,
            &load_opts,
        )
        .err()
        .expect("must refuse --mtp on Vulkan");
        assert!(
            vulkan_mtp_err.to_string().contains("Vulkan"),
            "{vulkan_mtp_err}"
        );
        assert!(
            vulkan_mtp_err.to_string().contains("--mtp"),
            "{vulkan_mtp_err}"
        );
    }

    #[test]
    fn draft_model_kind_resolve_backend_handles_inherited_and_explicit_conflicts() {
        let dspark = DraftModelKind::DSpark;
        assert_eq!(dspark.label(), "DSpark");
        assert_eq!(dspark.supported_backends(), &["cpu", "cuda"]);
        assert_eq!(
            dspark.resolve_backend("cpu", "models.ds", false),
            Ok(("cpu".into(), None))
        );
        assert_eq!(
            dspark.resolve_backend("cuda", "models.ds", false),
            Ok(("cuda".into(), None))
        );
        assert_eq!(
            dspark.resolve_backend("auto", "models.ds", false),
            Ok(("auto".into(), None))
        );
        let (backend, notice) = dspark.resolve_backend("vulkan", "models.ds", true).unwrap();
        assert_eq!(backend, "cuda");
        assert!(
            notice
                .unwrap()
                .contains("overriding inherited backend vulkan")
        );
        let err = dspark
            .resolve_backend("vulkan", "models.ds", false)
            .unwrap_err();
        assert!(err.contains("DSpark"), "{err}");
        assert!(err.contains("cpu or cuda only"), "{err}");

        let dflash = DraftModelKind::Sidecar(mantle_engine::SidecarArch::DFlash2);
        assert_eq!(dflash.label(), "DFlash2");
        assert_eq!(dflash.supported_backends(), &["cuda"]);
        let (backend, notice) = dflash.resolve_backend("cpu", "models.df", true).unwrap();
        assert_eq!(backend, "cuda");
        assert!(notice.unwrap().contains("overriding inherited backend cpu"));
        let err = dflash
            .resolve_backend("cpu", "models.df", false)
            .unwrap_err();
        assert!(err.contains("DFlash2"), "{err}");
        assert!(err.contains("backend: cuda"), "{err}");
    }

    #[test]
    fn sidecar_vram_reserve_accounts_for_weights_codebooks_and_headroom() {
        let write_indexed_mcf =
            |name: &str, hf_json: &[u8], records: &[mcf::TensorIndexRecord]| -> PathBuf {
                let dir =
                    std::env::temp_dir().join(format!("mantle-sidecar-res-{}", std::process::id()));
                std::fs::create_dir_all(&dir).expect("mkdir temp dir");
                let path = dir.join(name);
                let idx_bytes =
                    mcf::encode_tensor_index_section(records).expect("encode tensor index");
                let mut w = mcf::Writer::new(std::io::Cursor::new(Vec::new())).expect("writer");
                w.write_section(SectionType::HF_CONFIG_JSON, 1, hf_json)
                    .expect("cfg");
                w.write_section(
                    SectionType::TENSOR_INDEX,
                    mcf::TENSOR_INDEX_VERSION,
                    &idx_bytes,
                )
                .expect("index");
                w.finalise().expect("finalise");
                std::fs::write(&path, w.into_inner().into_inner()).expect("write mcf");
                path
            };

        let dflash_records = vec![
            mcf::TensorIndexRecord {
                name: "fc.weight".to_string(),
                dtype: mcf::DType::BF16,
                shape: vec![512, 1024],
                shard_index: 0,
                data_off: 0,
                data_size: 1_048_576,
            },
            mcf::TensorIndexRecord {
                name: "embed_tokens.weight".to_string(),
                dtype: mcf::DType::BF16,
                shape: vec![1000, 512],
                shard_index: 0,
                data_off: 1_048_576,
                data_size: 1_024_000,
            },
            mcf::TensorIndexRecord {
                name: "candidate_selector.predecessor_codebook".to_string(),
                dtype: mcf::DType::Q8,
                shape: vec![1000, 64],
                shard_index: 0,
                data_off: 2_072_576,
                data_size: 70_000,
            },
            mcf::TensorIndexRecord {
                name: "candidate_selector.successor_codebook".to_string(),
                dtype: mcf::DType::Q8,
                shape: vec![1000, 64],
                shard_index: 0,
                data_off: 2_142_576,
                data_size: 70_000,
            },
        ];
        let dflash = write_indexed_mcf(
            "dflash2_res.mcf",
            br#"{"architectures":["DFlash2DraftModel"],"num_hidden_layers":5,"sliding_window":2048,"num_key_value_heads":2,"head_dim":128,"vocab_size":201024,"dflash_config":{"block_size":8}}"#,
            &dflash_records,
        );
        let dflash_kv = 5 * 2048 * 2 * 2 * 128 * 2;
        let dflash_logits = (2 * 7 + 8) * 201024 * 4;
        assert_eq!(
            estimate_sidecar_vram_reserve(&dflash, false, None),
            Ok(Some(
                1_048_576 + dflash_kv + dflash_logits + DFLASH2_VRAM_HEADROOM
            ))
        );
        let codebook_bf16 = 2 * 1000 * 64 * 2;
        assert_eq!(
            estimate_sidecar_vram_reserve(&dflash, true, None),
            Ok(Some(
                1_048_576 + codebook_bf16 + dflash_kv + dflash_logits + DFLASH2_VRAM_HEADROOM
            ))
        );

        let dflash_no_swa = write_indexed_mcf(
            "dflash2_noswa_res.mcf",
            br#"{"architectures":["DFlash2DraftModel"],"num_hidden_layers":5,"max_position_embeddings":8192,"num_key_value_heads":2,"head_dim":128}"#,
            &dflash_records,
        );
        let dflash_noswa_kv = 5 * 4096 * 2 * 2 * 128 * 2;
        assert_eq!(
            estimate_sidecar_vram_reserve(&dflash_no_swa, false, None),
            Ok(Some(1_048_576 + dflash_noswa_kv + DFLASH2_VRAM_HEADROOM))
        );

        let dspine_records = vec![mcf::TensorIndexRecord {
            name: "layers.0.mlp_gate.weight".to_string(),
            dtype: mcf::DType::BF16,
            shape: vec![512, 512],
            shard_index: 0,
            data_off: 0,
            data_size: 524_288,
        }];
        let dspine = write_indexed_mcf(
            "dspine2_res.mcf",
            br#"{"architectures":["Qwen4DSpine2DraftModel"],"hidden_size":2048,"dspine2_config":{"enable_qsp_bridge":true,"qsp_core_k":8192}}"#,
            &dspine_records,
        );
        let dspine_emb_core = 8192 * 2048 * 2;
        assert_eq!(
            estimate_sidecar_vram_reserve(&dspine, false, None),
            Ok(Some(524_288 + dspine_emb_core + DSPINE2_VRAM_HEADROOM))
        );

        let dspark_records = vec![
            mcf::TensorIndexRecord {
                name: "fc.weight".to_string(),
                dtype: mcf::DType::BF16,
                shape: vec![2048, 10240],
                shard_index: 0,
                data_off: 0,
                data_size: 1_048_576,
            },
            mcf::TensorIndexRecord {
                name: "confidence_head.proj.weight".to_string(),
                dtype: mcf::DType::BF16,
                shape: vec![1, 2304],
                shard_index: 0,
                data_off: 1_048_576,
                data_size: 4_608,
            },
        ];
        let dspark = write_indexed_mcf(
            "dspark_res.mcf",
            br#"{"architectures":["Qwen3DSparkModel"],"hidden_size":2048,"intermediate_size":6144,"num_hidden_layers":5,"num_attention_heads":16,"num_key_value_heads":2,"head_dim":128,"vocab_size":130560,"block_size":7,"mask_token_id":75982,"target_layer_ids":[1,10,20,30,39],"markov_rank":256,"max_position_embeddings":131072}"#,
            &dspark_records,
        );
        let dspark_kv_4k = 5 * 4096 * 2 * 2 * 128 * 2;
        let dspark_logits = 6 * 130_560 * 4;
        assert_eq!(
            estimate_sidecar_vram_reserve(&dspark, false, None),
            Ok(Some(
                1_048_576 + dspark_kv_4k + dspark_logits + DSPARK_VRAM_HEADROOM
            ))
        );
        let dspark_kv_8k = 5 * 8192 * 2 * 2 * 128 * 2;
        assert_eq!(
            estimate_sidecar_vram_reserve(&dspark, false, Some(8192)),
            Ok(Some(
                1_048_576 + dspark_kv_8k + dspark_logits + DSPARK_VRAM_HEADROOM
            ))
        );
    }

    fn bench_request<'a>(args: &'a RunArgs, paths: &'a TokenizerPaths) -> BackendRequest<'a> {
        BackendRequest {
            model: Path::new(args.model.first().expect("the test argv sets --model")),
            tokenizer_paths: paths,
            backend: &args.backend,
            max_context: args.max_context,
            loops: args.loops,
            loops_optional: false,
            loop_exit: None,
            cpu_only: cpu_only(args.draft_model.as_deref()).expect("valid draft model"),
            profile: false,
            mtp: args.mtp,
            mtp_steps: args.mtp_steps,
            draft_verify_rollback: args.draft_verify_rollback,
            draft_model: args.draft_model.as_deref(),
            draft_tokens: args.draft_tokens,
            draft_confidence: args.draft_confidence,
            draft_codebook_placement: args.draft_codebook_placement,
            specache: args.specache.options(),
            fp4_kv: args.cache_type == "fp4",
        }
    }

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn explicit_cuda_without_the_feature_says_how_to_build_it() {
        let args = run_args(&["--backend", "cuda"]);
        let paths = TokenizerPaths::default();
        let container = dummy_container();
        let error = load_engine(
            &bench_request(&args, &paths),
            &container,
            &LoadOptions::default(),
        )
        .err()
        .expect("must refuse");
        assert!(error.to_string().contains("--features cuda"), "{error}");
    }

    #[test]
    fn no_draft_model_forces_the_cpu_backend() {
        unsafe {
            std::env::remove_var("MANTLE_BACKEND");
            std::env::remove_var("MANTLE_DRAFT_MODEL");
        }
        let audio = run_args(&["--backend", "cuda", "--audio", "a.wav"]);
        assert_eq!(cpu_only(audio.draft_model.as_deref()), Ok(None));
        let image = run_args(&["--backend", "cuda", "--image", "a.png"]);
        assert_eq!(cpu_only(image.draft_model.as_deref()), Ok(None));
        let video = run_args(&["--backend", "cuda", "--video", "clips"]);
        assert_eq!(cpu_only(video.draft_model.as_deref()), Ok(None));

        let missing = cpu_only(Some(Path::new("/nonexistent/mantle-missing-draft.mcf")));
        assert!(missing.is_err(), "cpu_only must propagate inspect errors");

        let dspark = write_stub_mcf(
            "dspark_only_cpu.mcf",
            br#"{"architectures":["Qwen3DSparkModel"]}"#,
        );
        let dspark_str = dspark.to_str().expect("utf8 path");
        let draft = run_args(&["--backend", "cuda", "--draft-model", dspark_str]);
        assert_eq!(cpu_only(draft.draft_model.as_deref()), Ok(None));
        let vulkan_draft = run_args(&["--backend", "vulkan", "--draft-model", dspark_str]);
        let container = dummy_container();
        let error = load_engine(
            &bench_request(&vulkan_draft, &TokenizerPaths::default()),
            &container,
            &LoadOptions::default(),
        )
        .err()
        .expect("must refuse DSpark on Vulkan");
        assert!(error.to_string().contains("cpu or cuda only"), "{error}");
        assert!(error.to_string().contains("DSpark"), "{error}");
    }

    /// The media flags make the user message one block per item, then the text.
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
        // Unsupported models fall back under both `cuda` and `auto`.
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

        // Other failures are errors under `cuda`.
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

        // Under `auto`, other failures fall back.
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

        // A build without CUDA warns and says how to build with CUDA.
        let notice = resolve_cuda_fallback(
            "auto",
            false,
            CudaLoadError::Failed("this binary was built without CUDA".into()),
        )
        .expect("auto without the cuda feature still runs")
        .expect("and warns");
        assert!(notice.contains("no CUDA"), "{notice}");
        assert!(notice.contains("just build-cuda"), "{notice}");

        // Shared container load errors never retry on CPU under `auto`.
        let err = resolve_cuda_fallback(
            "auto",
            true,
            CudaLoadError::Load("unsupported: this model has no MTP head".into()),
        )
        .expect_err("shared load errors must not fall back to CPU");
        assert!(err.to_string().contains("no MTP head"), "{err}");
    }

    #[test]
    fn kv_dtype_maps_cache_type_spellings() {
        assert!(matches!(kv_dtype("f32"), KvDtype::F32));
        assert!(matches!(kv_dtype("f16"), KvDtype::F16));
        assert!(matches!(kv_dtype("q8"), KvDtype::Q8));
    }

    #[test]
    fn cache_type_takes_single_dash_ct_alias() {
        for flag in ["-ct", "--cache-type"] {
            assert_eq!(parse_run(&[flag, "q8"]).cache_type, "q8", "{flag}");
        }
        for flag in ["-ct=q8", "--cache-type=q8"] {
            assert_eq!(parse_run(&[flag]).cache_type, "q8", "{flag}");
        }
        assert!(
            Cli::command()
                .try_get_matches_from(normalize_args(["mantle", "run", "--ct", "q8"]))
                .is_err()
        );
        let combined = parse_run(&["-c", "4096", "-ct", "q8"]);
        assert_eq!(combined.max_context, Some(4096));
        assert_eq!(combined.cache_type, "q8");

        let sep = parse_run(&["m.mcf", "--", "-ct"]);
        assert_eq!(sep.cache_type, "q8");
        assert_eq!(sep.prompt_pos.as_deref(), Some("-ct"));

        let serve_matches = Cli::command()
            .try_get_matches_from(normalize_args(["mantle", "serve", "-ct", "q8"]))
            .expect("serve -ct q8");
        match Commands::from_arg_matches(&serve_matches).expect("serve args") {
            Commands::Serve(args) => assert_eq!(args.cache_type.as_deref(), Some("q8")),
            other => panic!("expected serve, got {other:?}"),
        }

        let bench_matches = Cli::command()
            .try_get_matches_from(normalize_args([
                "mantle",
                "benchmark",
                "m.mcf",
                "-ct",
                "q8",
            ]))
            .expect("benchmark -ct q8");
        match Commands::from_arg_matches(&bench_matches).expect("benchmark args") {
            Commands::Benchmark(args) => assert_eq!(args.cache_type, "q8"),
            other => panic!("expected benchmark, got {other:?}"),
        }

        let trace_matches = Cli::command()
            .try_get_matches_from(normalize_args([
                "mantle", "trace", "m.mcf", "hi", "-ct", "q8",
            ]))
            .expect("trace -ct q8");
        let sub = trace_matches
            .subcommand_matches("trace")
            .expect("trace matches");
        assert_eq!(
            sub.get_one::<String>("cache_type").map(String::as_str),
            Some("q8")
        );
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

        let messages = prompt_messages(&args, "", &MediaInput::default(), None).expect("messages");
        assert_eq!(messages.len(), 3);
        assert_eq!(last_user_text(&messages).expect("last user"), "second");

        let media = MediaInput {
            images: vec![vec![1]],
            ..Default::default()
        };
        let messages = prompt_messages(&args, "describe", &media, None).expect("messages + media");
        assert_eq!(messages.len(), 4);
        assert_eq!(messages[2].text(), Some("second"));
        assert_eq!(messages[3].content, Some(media_content("describe", &media)));

        let tools = load_tools_json(&tools_path).expect("tools");
        assert_eq!(tools.len(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn agent_and_tools_flags_resolve_and_validate() {
        use mantle_app::tools::{ToolName, ToolSet};

        let cli = parse_run(&["--agent", "m.mcf", "hi"]);
        let cfg = resolve_agent_config(&cli).expect("agent config");
        assert_eq!(cfg.tools, ToolSet::read_only());
        assert_eq!(cfg.max_turns, 0);
        assert!(!cfg.confirm);

        let cli = parse_run(&[
            "--tools",
            "read,grep",
            "--confirm",
            "--max-tool-turns",
            "5",
            "m.mcf",
            "hi",
        ]);
        let cfg = resolve_agent_config(&cli).expect("subset config");
        assert_eq!(cfg.tools.names(), &[ToolName::Read, ToolName::Grep]);
        assert_eq!(cfg.max_turns, 5);
        assert!(cfg.confirm);

        let conflict = parse_run(&["--agent", "--no-template", "m.mcf", "hi"]);
        let err = resolve_agent_config(&conflict).unwrap_err().to_string();
        assert!(err.contains("--no-template"), "{err}");

        let bad_tool = parse_run(&["--tools", "bogus", "m.mcf", "hi"]);
        let err = resolve_agent_config(&bad_tool).unwrap_err().to_string();
        assert!(err.contains("unknown tool"), "{err}");

        let conflict_tools_json =
            parse_run(&["--agent", "--tools-json", "tools.json", "m.mcf", "hi"]);
        let err = resolve_agent_config(&conflict_tools_json)
            .unwrap_err()
            .to_string();
        assert!(err.contains("--tools-json"), "{err}");

        let disabled = parse_run(&["m.mcf", "hi"]);
        let cfg = resolve_agent_config(&disabled).expect("tools disabled config");
        assert!(cfg.tools.is_empty());
        assert_eq!(disabled.max_tool_turns, 0);
        assert_eq!(disabled.max_agent_secs, 0);
        assert_eq!(disabled.max_agent_tokens, 0);
        assert_eq!(disabled.max_repeated_tool_calls, 0);

        let bad_dir = parse_run(&["--workdir", "/nonexistent-mantle-dir-xyz", "m.mcf", "hi"]);
        let err = resolve_agent_config(&bad_dir).unwrap_err().to_string();
        assert!(err.contains("--workdir"), "{err}");

        let rw = parse_run(&[
            "--tools",
            "rw",
            "--yes",
            "--max-agent-secs",
            "120",
            "--max-agent-tokens",
            "4096",
            "--max-repeated-tool-calls",
            "4",
            "m.mcf",
            "hi",
        ]);
        let cfg = resolve_agent_config(&rw).expect("rw config");
        assert_eq!(cfg.tools, ToolSet::read_write());
        assert!(rw.yes);
        assert_eq!(rw.max_agent_secs, 120);
        assert_eq!(rw.max_agent_tokens, 4096);
        assert_eq!(rw.max_repeated_tool_calls, 4);

        let no_confirm = parse_run(&["--tools", "coding", "--no-confirm", "m.mcf", "hi"]);
        assert!(no_confirm.yes);
        assert_eq!(
            resolve_agent_config(&no_confirm).expect("coding").tools,
            ToolSet::read_write()
        );
    }

    #[test]
    fn decide_gate_flags_parse_and_validate() {
        let defaults = parse_run(&["--tools", "coding", "m.mcf", "hi"]);
        let _cfg = resolve_agent_config(&defaults).expect("default decide config");
        assert!(defaults.decide_url.is_none());
        assert!((defaults.decide_threshold - 0.8).abs() < 1e-6);

        let custom = parse_run(&[
            "--tools",
            "coding",
            "--decide-url",
            "http://127.0.0.1:6268/v1/decisions",
            "--decide-threshold",
            "0.65",
            "m.mcf",
            "hi",
        ]);
        let _cfg = resolve_agent_config(&custom).expect("custom decide config");
        assert_eq!(
            custom.decide_url.as_deref(),
            Some("http://127.0.0.1:6268/v1/decisions")
        );
        assert!((custom.decide_threshold - 0.65).abs() < 1e-6);

        let bad_high = parse_run(&["--decide-threshold", "1.5", "m.mcf", "hi"]);
        let err = resolve_agent_config(&bad_high).unwrap_err().to_string();
        assert!(err.contains("--decide-threshold"), "{err}");

        let bad_low = parse_run(&["--decide-threshold", "-0.1", "m.mcf", "hi"]);
        let err = resolve_agent_config(&bad_low).unwrap_err().to_string();
        assert!(err.contains("--decide-threshold"), "{err}");
    }

    #[test]
    fn mcp_flags_parse_combine_and_activate_agent_loop() {
        let dir = std::env::temp_dir().join(format!("mantle-mcp-cli-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("mkdir");
        let cfg_path = dir.join("mcp.json");
        let py_script = r#"
import json, sys
for line in sys.stdin:
    req = json.loads(line)
    m = req.get("method")
    if m == "initialize":
        print(json.dumps({"jsonrpc":"2.0","id":req["id"],"result":{"protocolVersion":"2024-11-05","capabilities":{}}}), flush=True)
    elif m == "tools/list":
        print(json.dumps({"jsonrpc":"2.0","id":req["id"],"result":{"tools":[{"name":"ping","description":"Ping","inputSchema":{"type":"object","properties":{}}}]}}), flush=True)
    elif m == "tools/call":
        print(json.dumps({"jsonrpc":"2.0","id":req["id"],"result":{"content":[{"type":"text","text":"pong"}],"isError":False}}), flush=True)
"#;
        let json_cfg = serde_json::json!({
            "mcpServers": {
                "fromcfg": {
                    "command": if cfg!(windows) { "python" } else { "python3" },
                    "args": ["-u", "-c", py_script],
                    "env": {"TEST_ENV": "1"}
                }
            }
        });
        std::fs::write(&cfg_path, serde_json::to_string(&json_cfg).unwrap()).expect("write cfg");

        // 1. `--mcp-config` alone activates the agent loop without `--tools`.
        let cli = parse_run(&["--mcp-config", cfg_path.to_str().unwrap(), "m.mcf", "hi"]);
        let agent = resolve_agent_config(&cli).expect("mcp-config agent");
        assert!(agent.tools.is_empty());
        assert!(agent.enabled());
        assert!(
            agent
                .mcp
                .as_ref()
                .is_some_and(|m| m.contains("mcp__fromcfg__ping"))
        );

        // 2. `--mcp-server` combines cleanly with `--tools`.
        let cli = parse_run(&[
            "--tools",
            "read",
            "--mcp-server",
            "inline=python3 -u -c 'import sys'",
            "m.mcf",
            "hi",
        ]);
        let parsed = resolve_mcp_configs(&cli).expect("parse mcp-server");
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].name, "inline");
        assert_eq!(parsed[0].command, "python3");

        // 3. Duplicate server names are rejected.
        let dup = parse_run(&[
            "--mcp-config",
            cfg_path.to_str().unwrap(),
            "--mcp-server",
            "fromcfg=python3 -V",
            "m.mcf",
            "hi",
        ]);
        let err = resolve_mcp_configs(&dup).unwrap_err().to_string();
        assert!(err.contains("duplicate MCP server"), "{err}");

        // 4. `--no-template` and `--tools-json` conflict with `--mcp-*`.
        let no_tpl = parse_run(&[
            "--mcp-server",
            "s=python3 -V",
            "--no-template",
            "m.mcf",
            "hi",
        ]);
        let err = resolve_agent_config(&no_tpl).unwrap_err().to_string();
        assert!(err.contains("--no-template"), "{err}");

        let tools_json = parse_run(&[
            "--mcp-server",
            "s=python3 -V",
            "--tools-json",
            "tools.json",
            "m.mcf",
            "hi",
        ]);
        let err = resolve_agent_config(&tools_json).unwrap_err().to_string();
        assert!(err.contains("--tools-json"), "{err}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn device_kv_type_maps_cache_types_for_cuda() {
        assert!(matches!(
            device_kv_type(KvDtype::Q8, false),
            mantle_cuda::DeviceKvType::Q8
        ));
        assert!(matches!(
            device_kv_type(KvDtype::F16, false),
            mantle_cuda::DeviceKvType::F16
        ));
        assert!(matches!(
            device_kv_type(KvDtype::F32, false),
            mantle_cuda::DeviceKvType::F16
        ));
        assert!(matches!(
            device_kv_type(KvDtype::F32, true),
            mantle_cuda::DeviceKvType::Fp4
        ));
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn explicit_cuda_loads_looped_block_residual_checkpoint_and_forwards_loops() {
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
            max_context: Some(64),
            loops: Some(1),
            loops_optional: false,
            loop_exit: None,
            cpu_only: None,
            profile: false,
            mtp: false,
            mtp_steps: None,
            draft_verify_rollback: DraftVerifyRollbackArg::Auto,
            draft_model: None,
            draft_tokens: 0,
            draft_confidence: 0.0,
            draft_codebook_placement: DraftCodebookPlacementArg::Auto,
            specache: None,
            fp4_kv: false,
        };
        let container = ContainerSet::map(&model).expect("map");
        let engine = load_engine(&req, &container, &LoadOptions::default())
            .expect("looped block-residual checkpoint must load on CUDA");
        assert!(
            matches!(engine, Engine::Cuda(_)),
            "expected CUDA engine for looped checkpoint"
        );
        assert_eq!(engine.arch(), "inkling2_loop");
    }

    #[test]
    fn top_level_version_uses_lowercase_v_without_breaking_run_verbose() {
        for flag in ["-v", "--version"] {
            let err = Cli::try_parse_from(["mantle", flag]).expect_err("version exits");
            assert_eq!(err.kind(), clap::error::ErrorKind::DisplayVersion);
            assert_eq!(
                err.to_string().trim(),
                format!("mantle {}", mantle_app::VERSION)
            );
        }
        let err = Cli::try_parse_from(["mantle", "-V"]).expect_err("-V removed");
        assert_eq!(err.kind(), clap::error::ErrorKind::UnknownArgument);

        let cli = Cli::try_parse_from(["mantle", "run", "-v", "demo", "hi"]).expect("run -v");
        let Some(Commands::Run(run_args)) = cli.command else {
            panic!("expected Run");
        };
        assert!(run_args.verbose);
    }

    #[test]
    fn completions_prints_a_script_including_hidden_tools() {
        let cli = parse_cli_no_env(&["mantle", "completions", "fish"]).expect("completions");
        let Some(Commands::Completions(args)) = cli.command else {
            panic!("expected Completions");
        };
        let mut command = unhide_command_tree(Cli::command());
        let mut out = Vec::new();
        clap_complete::generate(args.shell, &mut command, "mantle", &mut out);
        let script = String::from_utf8(out).expect("utf8");
        assert!(script.contains("list-models"));
        assert!(script.contains("trace"));
        assert!(parse_cli_no_env(&["mantle", "completions", "nosuchshell"]).is_err());
    }

    fn strip_clap_env(cmd: clap::Command) -> clap::Command {
        let arg_ids: Vec<clap::Id> = cmd.get_arguments().map(|a| a.get_id().clone()).collect();
        let mut cmd = arg_ids
            .into_iter()
            .fold(cmd, |c, id| c.mut_arg(id, |a| a.env(None)));
        let sub_names: Vec<String> = cmd
            .get_subcommands()
            .map(|s| s.get_name().to_string())
            .collect();
        for name in sub_names {
            cmd = cmd.mut_subcommand(name, strip_clap_env);
        }
        cmd
    }

    fn parse_cli_no_env(argv: &[&str]) -> Result<Cli, clap::Error> {
        let matches = strip_clap_env(Cli::command()).try_get_matches_from(normalize_args(argv))?;
        Cli::from_arg_matches(&matches)
    }

    #[test]
    fn specache_cli_flags_parse_and_validate_without_ambient_env() {
        let cmd = Cli::command();
        for sub in ["run", "benchmark", "serve"] {
            let arg = cmd
                .find_subcommand(sub)
                .expect("subcommand")
                .get_arguments()
                .find(|a| a.get_id() == "specache")
                .expect("specache arg");
            assert_eq!(
                arg.get_env(),
                Some(std::ffi::OsStr::new("MANTLE_SPECACHE")),
                "{sub} must bind MANTLE_SPECACHE"
            );
        }

        // Default: disabled, defaults populated.
        let Commands::Run(defaults) = parse_cli_no_env(&["mantle", "run", "m.mcf", "hi"])
            .expect("defaults")
            .command
            .unwrap()
        else {
            panic!("expected Run");
        };
        assert!(!defaults.specache.specache);
        assert_eq!(defaults.specache.specache_k, 128);
        assert_eq!(defaults.specache.specache_cache, 1024);
        assert_eq!(defaults.specache.specache_bits, 2);
        assert_eq!(defaults.specache.options(), None);
        assert_eq!(defaults.draft_verify_rollback, DraftVerifyRollbackArg::Auto);

        for (raw, expected) in [
            ("auto", DraftVerifyRollbackArg::Auto),
            ("snapshot", DraftVerifyRollbackArg::Snapshot),
            ("replay", DraftVerifyRollbackArg::Replay),
        ] {
            let Commands::Run(run) = parse_cli_no_env(&[
                "mantle",
                "run",
                "--draft-verify-rollback",
                raw,
                "m.mcf",
                "hi",
            ])
            .expect("run rollback")
            .command
            .unwrap() else {
                panic!("expected Run");
            };
            assert_eq!(run.draft_verify_rollback, expected);
            let Commands::Benchmark(bench) = parse_cli_no_env(&[
                "mantle",
                "benchmark",
                "--draft-verify-rollback",
                raw,
                "m.mcf",
            ])
            .expect("bench rollback")
            .command
            .unwrap() else {
                panic!("expected Benchmark");
            };
            assert_eq!(bench.draft_verify_rollback, expected);
            let Commands::Serve(serve) =
                parse_cli_no_env(&["mantle", "serve", "--draft-verify-rollback", raw])
                    .expect("serve rollback")
                    .command
                    .unwrap()
            else {
                panic!("expected Serve");
            };
            assert_eq!(serve.draft_verify_rollback, expected);
        }
        assert!(
            parse_cli_no_env(&[
                "mantle",
                "run",
                "--draft-verify-rollback",
                "bogus",
                "m.mcf",
                "hi"
            ])
            .is_err()
        );

        assert_eq!(
            defaults.draft_codebook_placement,
            DraftCodebookPlacementArg::Auto
        );
        for (raw, expected) in [
            ("auto", DraftCodebookPlacementArg::Auto),
            ("host", DraftCodebookPlacementArg::Host),
            ("device", DraftCodebookPlacementArg::Device),
        ] {
            let Commands::Run(run) = parse_cli_no_env(&[
                "mantle",
                "run",
                "--draft-codebook-placement",
                raw,
                "m.mcf",
                "hi",
            ])
            .expect("run codebook placement")
            .command
            .unwrap() else {
                panic!("expected Run");
            };
            assert_eq!(run.draft_codebook_placement, expected);
            let Commands::Benchmark(bench) = parse_cli_no_env(&[
                "mantle",
                "benchmark",
                "--draft-codebook-placement",
                raw,
                "m.mcf",
            ])
            .expect("bench codebook placement")
            .command
            .unwrap() else {
                panic!("expected Benchmark");
            };
            assert_eq!(bench.draft_codebook_placement, expected);
            let Commands::Serve(serve) =
                parse_cli_no_env(&["mantle", "serve", "--draft-codebook-placement", raw])
                    .expect("serve codebook placement")
                    .command
                    .unwrap()
            else {
                panic!("expected Serve");
            };
            assert_eq!(serve.draft_codebook_placement, expected);
        }
        assert!(
            parse_cli_no_env(&[
                "mantle",
                "run",
                "--draft-codebook-placement",
                "bogus",
                "m.mcf",
                "hi"
            ])
            .is_err()
        );

        // Enabled + custom values + orthogonal --cache-type q8.
        let Commands::Run(custom) = parse_cli_no_env(&[
            "mantle",
            "run",
            "-ct",
            "q8",
            "--specache",
            "--specache-k",
            "64",
            "--specache-cache",
            "512",
            "--specache-bits",
            "1",
            "m.mcf",
            "hi",
        ])
        .expect("custom specache")
        .command
        .unwrap() else {
            panic!("expected Run");
        };
        assert_eq!(custom.cache_type, "q8");
        assert_eq!(
            custom.specache.options(),
            Some(SpecacheCliOpts {
                top_k: 64,
                hot_cache_slots: 512,
                bits: 1,
            })
        );

        // 2-bit explicitly accepted.
        let Commands::Run(two_bit) = parse_cli_no_env(&[
            "mantle",
            "run",
            "--specache",
            "--specache-bits",
            "2",
            "m.mcf",
            "hi",
        ])
        .expect("2-bit")
        .command
        .unwrap() else {
            panic!("expected Run");
        };
        assert_eq!(two_bit.specache.options().unwrap().bits, 2);

        // Invalid bit widths rejected cleanly on run, benchmark and serve.
        for bad in ["0", "3", "4"] {
            assert!(
                parse_cli_no_env(&["mantle", "run", "--specache", "--specache-bits", bad]).is_err(),
                "run must reject --specache-bits {bad}"
            );
            assert!(
                parse_cli_no_env(&[
                    "mantle",
                    "benchmark",
                    "m.mcf",
                    "--specache",
                    "--specache-bits",
                    bad,
                ])
                .is_err(),
                "benchmark must reject --specache-bits {bad}"
            );
            assert!(
                parse_cli_no_env(&["mantle", "serve", "--specache", "--specache-bits", bad])
                    .is_err(),
                "serve must reject --specache-bits {bad}"
            );
        }

        // Serve parses SpeCache flags cleanly.
        let Commands::Serve(serve) = parse_cli_no_env(&[
            "mantle",
            "serve",
            "--specache",
            "--specache-k",
            "96",
            "--specache-cache",
            "2048",
            "--specache-bits",
            "2",
        ])
        .expect("serve specache")
        .command
        .unwrap() else {
            panic!("expected Serve");
        };
        assert_eq!(
            serve.specache.options(),
            Some(SpecacheCliOpts {
                top_k: 96,
                hot_cache_slots: 2048,
                bits: 2,
            })
        );
    }

    #[test]
    fn pull_and_visible_diagnostic_subcommands_parse() {
        let cmd = Cli::command();
        for name in ["pull", "compare", "inspect"] {
            let sub = cmd.find_subcommand(name).expect("subcommand");
            assert!(!sub.is_hide_set(), "{name} must be visible");
        }
        for hidden in ["probe", "allocate", "trace"] {
            let sub = cmd.find_subcommand(hidden).expect("subcommand");
            assert!(sub.is_hide_set(), "{hidden} must stay hidden");
        }

        let cli = parse_cli_no_env(&[
            "mantle",
            "pull",
            "samcharles93/LFM3-1.7B-MCF",
            "--file",
            "nq4",
            "-y",
        ])
        .expect("pull parse");
        let Some(Commands::Pull(args)) = cli.command else {
            panic!("expected Pull");
        };
        assert_eq!(args.model.as_deref(), Some("samcharles93/LFM3-1.7B-MCF"));
        assert_eq!(args.file.as_deref(), Some("nq4"));
        assert!(args.yes);

        let alias = parse_cli_no_env(&["mantle", "download", "samcharles93/LFM3-1.7B-MCF"])
            .expect("download alias");
        assert!(matches!(alias.command, Some(Commands::Pull(_))));
    }

    #[test]
    fn specache_cli_opts_convert_to_engine_config() {
        use mantle_engine::specache::{ProxyBits, SpecacheMode};

        let two_bit = SpecacheCliOpts {
            top_k: 128,
            hot_cache_slots: 1024,
            bits: 2,
        };
        assert_eq!(two_bit.banner_label(), "specache 2b K=128");
        let cfg = two_bit.to_engine_config();
        assert_eq!(
            cfg.mode,
            SpecacheMode::SpeculativePrevQuery {
                bits: ProxyBits::TwoBit,
                fetch_misses: true,
            }
        );
        assert_eq!(cfg.top_k, 128);
        assert_eq!(cfg.sinks, 4);
        assert_eq!(cfg.recent, 128);
        assert!(cfg.calibrate_channels);
        assert_eq!(cfg.hot_cache_mult, 8);
        assert!(!cfg.track_exact_metrics);

        let one_bit_small_cache = SpecacheCliOpts {
            top_k: 128,
            hot_cache_slots: 64,
            bits: 1,
        };
        assert_eq!(one_bit_small_cache.banner_label(), "specache 1b K=128");
        let cfg1 = one_bit_small_cache.to_engine_config();
        assert_eq!(
            cfg1.mode,
            SpecacheMode::SpeculativePrevQuery {
                bits: ProxyBits::OneBit,
                fetch_misses: true,
            }
        );
        assert_eq!(cfg1.hot_cache_mult, 1, "clamped to at least 1");
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn specache_cli_opts_convert_to_device_options() {
        let two_bit = SpecacheCliOpts {
            top_k: 128,
            hot_cache_slots: 1024,
            bits: 2,
        };
        let dev = two_bit.to_device_options();
        assert_eq!(dev.top_k, 128);
        assert_eq!(dev.sinks, 4);
        assert_eq!(dev.recent, 128);
        assert_eq!(dev.hot_cache_slots, 1024);
        assert_eq!(dev.bits, mantle_cuda::SpecacheProxyBits::TwoBit);
        assert!(dev.calibrate_channels);

        let one_bit = SpecacheCliOpts {
            top_k: 64,
            hot_cache_slots: 512,
            bits: 1,
        };
        let dev1 = one_bit.to_device_options();
        assert_eq!(dev1.top_k, 64);
        assert_eq!(dev1.hot_cache_slots, 512);
        assert_eq!(dev1.bits, mantle_cuda::SpecacheProxyBits::OneBit);
        assert!(dev1.calibrate_channels);
    }

    #[test]
    fn byte_sizes_parse_decimal_binary_and_plain_bytes() {
        assert_eq!(parse_byte_size("4096"), Ok(4096));
        assert_eq!(parse_byte_size("12.5G"), Ok(12_500_000_000));
        assert_eq!(parse_byte_size("20GiB"), Ok(20 * 1024 * 1024 * 1024));
        assert_eq!(parse_byte_size("64KiB"), Ok(65_536));
        assert_eq!(parse_byte_size("1M"), Ok(1_000_000));
        assert!(parse_byte_size("").is_err());
        assert!(parse_byte_size("-5M").is_err());
        assert!(parse_byte_size("5XB").is_err());
    }

    #[test]
    fn help_all_rewrites_only_actual_help_requests() {
        let args = |items: &[&str]| -> Vec<OsString> { items.iter().map(OsString::from).collect() };
        assert!(help_all_args(&args(&["mantle", "run", "m.mcf", "help", "--verbose"])).is_none());
        assert!(
            help_all_args(&args(&[
                "mantle",
                "run",
                "m.mcf",
                "--",
                "help",
                "--verbose"
            ]))
            .is_none()
        );
        assert_eq!(
            help_all_args(&args(&["mantle", "--help-all"])).unwrap(),
            args(&["mantle", "--help"])
        );
        assert_eq!(
            help_all_args(&args(&["mantle", "--help", "--verbose"])).unwrap(),
            args(&["mantle", "--help"])
        );
        assert_eq!(
            help_all_args(&args(&["mantle", "q", "--help", "-a"])).unwrap(),
            args(&["mantle", "q", "--help"])
        );
        assert_eq!(
            help_all_args(&args(&["mantle", "help", "--all"])).unwrap(),
            args(&["mantle", "help"])
        );
    }

    #[test]
    fn no_template_bos_warning_checks_add_bos_and_template() {
        let tok_json = br#"{
            "model": {"type": "BPE", "vocab": {"<bos>": 0, "<eos>": 1, "h": 2, "i": 3}, "merges": []},
            "added_tokens": [
                {"id": 0, "content": "<bos>", "special": true},
                {"id": 1, "content": "<eos>", "special": true}
            ]
        }"#;
        let cfg_no_add_bos = br#"{"bos_token":"<bos>","eos_token":"<eos>","add_bos_token":false}"#;
        let tok = Tokenizer::from_slices(tok_json, cfg_no_add_bos).unwrap();
        let gemma_tpl = Some(
            "{{- bos_token }}{%- for m in messages %}<|turn>{{ m.role }}\n{{ m.content }}<turn|>\n{%- endfor %}",
        );
        let w = no_template_bos_warning(
            "The capital of France is",
            &tok,
            cfg_no_add_bos,
            b"{}",
            "gemma4",
            gemma_tpl,
        );
        assert!(w.is_some_and(|s| s.contains("<bos>")));
        assert!(
            no_template_bos_warning(
                "<bos>The capital of France is",
                &tok,
                cfg_no_add_bos,
                b"{}",
                "gemma4",
                gemma_tpl,
            )
            .is_none()
        );
        let no_bos_tpl =
            Some("{%- for m in messages %}{{ m.role }}: {{ m.content }}\n{%- endfor %}");
        assert!(
            no_template_bos_warning(
                "The capital of France is",
                &tok,
                cfg_no_add_bos,
                b"{}",
                "qwen3",
                no_bos_tpl,
            )
            .is_none()
        );
        let cfg_add_bos = br#"{"bos_token":"<bos>","eos_token":"<eos>","add_bos_token":true}"#;
        let tok_add = Tokenizer::from_slices(tok_json, cfg_add_bos).unwrap();
        assert!(
            no_template_bos_warning(
                "The capital of France is",
                &tok_add,
                cfg_add_bos,
                b"{}",
                "gemma4",
                gemma_tpl,
            )
            .is_none()
        );
    }
}
