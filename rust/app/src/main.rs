//! The `mantle` binary.
//!
//! Today it owns `run`: load an MCF container, resolve and render the chat
//! template, tokenize, generate, and stream the text out. The other commands
//! (inspect, pack, quantize, trace) are separate units.

use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use clap::{Args, Parser, Subcommand};
use mantle_decoding::gen_config::{build_stop_tokens, parse_hf_generation_defaults};
use mantle_decoding::reasoning::Splitter;
use mantle_decoding::sampler::{Sampler, SamplerConfig};
use mantle_engine::diffusion::{
    GammaBounds, LastStep, SampleConfig, Sampler as DiffSampler, Sigma, SpecConfig,
    SplitMix64Noise, TimeSchedule,
};
use mantle_engine::dspark::load_dspark_for_target;
use mantle_engine::forward::Model as ForwardModel;
use mantle_engine::generate::{Decoder as GenDecoder, Generator, Model as GenModel};
use mantle_engine::kv::KvDtype;
use mantle_engine::loader::{LoadOptions, load_model};
use mantle_tokenizer::Tokenizer;
use mantle_tokenizer::from_mcf::{TokenizerPaths, load_tokenizer_bytes};
use mcf::{File, SectionType};
use tplparser::resolve::resolve_chat_template;

mod inspect;
mod quantize;
use tplparser::{Message, Value, render_prompt_template};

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

#[derive(Subcommand, Debug)]
enum Commands {
    /// Run a model from an MCF container
    Run(Box<RunArgs>),
    /// Inspect the contents of an .mcf container
    Inspect(inspect::InspectArgs),
    /// Quantise an existing .mcf
    Quantize(quantize::QuantizeArgs),
}

/// Arguments for `mantle run`.
#[derive(Args, Debug)]
struct RunArgs {
    /// Path to the .mcf model
    #[arg(short = 'm', long = "model")]
    model: PathBuf,

    /// User prompt
    #[arg(long, default_value = "")]
    prompt: String,

    /// Optional system message
    #[arg(long)]
    system: Option<String>,

    /// Maximum tokens to generate; -1 means until a stop token
    #[arg(short = 'n', long = "max-tokens", default_value_t = 128)]
    max_tokens: i64,

    /// Decoder: ar, diffusion or spec (default: diffusion for a diffusion
    /// checkpoint, ar otherwise)
    #[arg(long = "mode", default_value = "auto", value_parser = ["auto", "ar", "diffusion", "spec"])]
    mode: String,

    /// Denoising steps per block; NFE per block is steps + 1, doubled with CFG
    #[arg(long = "steps")]
    diffusion_steps: Option<usize>,

    /// Tokens decoded per block (also the speculative draft width)
    #[arg(long = "block-length")]
    block_length: Option<usize>,

    /// Diffusion transition: ddpm, ddim or fresh_x0
    #[arg(long = "sampler", value_parser = ["ddpm", "ddim", "fresh_x0"])]
    sampler: Option<String>,

    /// Gamma grid: log_snr or edm_sigma
    #[arg(long = "time-schedule", value_parser = ["log_snr", "edm_sigma"])]
    time_schedule: Option<String>,

    /// Classifier-free guidance weight; 1 disables the second pass
    #[arg(long = "cfg")]
    cfg: Option<f64>,

    /// Score temperature: divides epsilon; 1 is off
    #[arg(long = "score-temp")]
    score_temp: Option<f64>,

    /// Final readout: argmax or softmax
    #[arg(long = "last-step", value_parser = ["argmax", "softmax"])]
    last_step: Option<String>,

    /// Gamma endpoints: checkpoint (the stored values) or legacy (-3, 6)
    #[arg(long = "gamma-bounds", value_parser = ["checkpoint", "legacy"])]
    gamma_bounds: Option<String>,

    /// Stop when the decoded text contains this string (repeatable)
    #[arg(long = "stop-string")]
    stop_string: Vec<String>,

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
    #[arg(long = "max-context", default_value_t = 0)]
    max_context: usize,

    /// KV cache type
    #[arg(long = "cache-type", default_value = "f32", value_parser = ["f32", "f16", "q8"])]
    cache_type: String,

    /// Send the prompt to the model without a chat template
    #[arg(long = "no-template")]
    no_template: bool,

    /// Print the prompt token ids
    #[arg(long = "show-tokens")]
    show_tokens: bool,

    /// Reasoning budget: -1 unrestricted, 0 suppresses reasoning, N caps it
    #[arg(long = "reasoning-budget", default_value_t = -1)]
    reasoning_budget: i32,

    /// Reasoning format: "auto" splits <think> blocks, "none" prints raw text
    #[arg(long = "reasoning-format", default_value = "auto")]
    reasoning_format: String,

    /// Override the tokenizer.json path
    #[arg(long = "tokenizer-json")]
    tokenizer_json: Option<PathBuf>,

    /// Override the tokenizer_config.json path
    #[arg(long = "tokenizer-config")]
    tokenizer_config: Option<PathBuf>,

    /// DSpark draft MCF; enables speculative decoding against it
    #[arg(long = "draft-model", env = "MANTLE_DRAFT_MODEL")]
    draft_model: Option<PathBuf>,

    /// Draft block length; 0 uses the draft config's block_size
    #[arg(long = "draft-tokens", default_value_t = 0)]
    draft_tokens: usize,

    /// Confidence threshold for accepting a drafted token the target rejects; 0 is exact rejection sampling
    #[arg(long = "draft-confidence", default_value_t = 0.0)]
    draft_confidence: f64,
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
    let cli = Cli::parse();
    let result: Result<(), Box<dyn std::error::Error>> = match cli.command {
        Commands::Run(args) => run(*args),
        Commands::Inspect(args) => inspect::run(args),
        Commands::Quantize(args) => quantize::run(args).map_err(Into::into),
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

fn run(cli: RunArgs) -> Result<(), Box<dyn std::error::Error>> {
    let cache_type = match cli.cache_type.as_str() {
        "f16" => KvDtype::F16,
        "q8" => KvDtype::Q8,
        _ => KvDtype::F32,
    };
    let load_opts = LoadOptions {
        build_quant_cache: true,
        cache_q8: false,
        cache_type,
    };
    let instance = load_model(&cli.model, cli.max_context, &load_opts)?;
    let arch = instance.config.arch.clone();

    let container = File::map(&cli.model)?;
    let paths = TokenizerPaths {
        tokenizer_json: cli.tokenizer_json.clone(),
        tokenizer_config: cli.tokenizer_config.clone(),
    };
    let (tok_json, tok_cfg) = load_tokenizer_bytes(&container, &paths)?;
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
    let hf_cfg: serde_json::Value = serde_json::from_slice(&hf_cfg).unwrap_or_default();

    let prompt_text = if cli.no_template {
        cli.prompt.clone()
    } else {
        let hf_cfg_bytes = serde_json::to_vec(&hf_cfg).unwrap_or_default();
        render_prompt(&cli, &tokenizer, &tok_cfg, &hf_cfg_bytes, &arch)?
    };

    let token_ids: Vec<u32> = tokenizer.encode(&prompt_text)?;
    if cli.show_tokens {
        println!("Input tokens ({}): {token_ids:?}", token_ids.len());
    }
    let tokens: Vec<i32> = token_ids.iter().map(|&id| id as i32).collect();

    let temperature = cli
        .temperature
        .or(gen_defaults.temperature.map(|v| v as f32))
        .unwrap_or(0.8);
    let top_k = cli
        .top_k
        .or(gen_defaults.top_k.map(|v| v as i32))
        .unwrap_or(40);
    let top_p = cli
        .top_p
        .or(gen_defaults.top_p.map(|v| v as f32))
        .unwrap_or(0.95);
    let repeat_penalty = cli
        .repeat_penalty
        .or(gen_defaults.repetition_penalty.map(|v| v as f32))
        .unwrap_or(1.1);
    let sampler = Sampler::new(SamplerConfig {
        seed: cli.seed,
        temperature,
        top_k,
        top_p,
        repeat_penalty,
        ..Default::default()
    });

    let stop = build_stop_tokens(
        tokenizer.eos_id().map(|id| id as i32).unwrap_or(-1),
        &gen_defaults.eos_token_ids,
    );

    // A continuous-diffusion checkpoint runs its own sampler; every other
    // architecture (and `--mode ar`) keeps the token loop.
    let mode = parse_mode(&cli.mode)?;
    let sigma_model = hf_cfg
        .get("model_type")
        .and_then(|value| value.as_str())
        .is_some_and(is_sigma);
    let mode = match mode {
        None if sigma_model => Mode::Diffusion,
        None => Mode::Ar,
        Some(mode) => mode,
    };
    if mode != Mode::Ar {
        if !sigma_model {
            return Err("--mode diffusion and --mode spec need a nemotron_labs_sigma model".into());
        }
        return diffusion_run(&cli, &tokenizer, &tokens, mode);
    }

    let decoder = TokenizerDecoder(&tokenizer);
    match &cli.draft_model {
        Some(draft) => {
            let model = load_dspark_for_target(
                instance,
                draft,
                &load_opts,
                cli.draft_tokens,
                cli.draft_confidence,
            )?;
            generate(&cli, Generator::new(model, sampler, decoder, stop), &tokens)
        }
        None => {
            let model = ForwardModel::new(instance)?;
            generate(&cli, Generator::new(model, sampler, decoder, stop), &tokens)
        }
    }
}

fn generate<M: GenModel, D: GenDecoder>(
    cli: &RunArgs,
    mut generator: Generator<M, D>,
    tokens: &[i32],
) -> Result<(), Box<dyn std::error::Error>> {
    let started = Instant::now();
    let mut stdout = std::io::stdout();
    let reasoning_enabled = !cli.reasoning_format.eq_ignore_ascii_case("none");
    let mut splitter = Splitter::new();
    if reasoning_enabled && cli.reasoning_budget >= 0 {
        splitter.set_reasoning_budget(cli.reasoning_budget);
    }
    let (all_tokens, stats) = {
        let mut stream = |text: &str| {
            if reasoning_enabled {
                for delta in splitter.push(text) {
                    print!("{}", delta.text);
                }
            } else {
                print!("{text}");
            }
            let _ = stdout.flush();
        };
        generator.run(tokens, cli.max_tokens, Some(&mut stream))?
    };
    if reasoning_enabled {
        for delta in splitter.flush() {
            print!("{}", delta.text);
        }
    }
    println!();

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
    println!(
        "Stats: {tps:.2} gen TPS ({generated} tokens in {gen_secs:.2}s), {prompt_tps:.2} prompt TPS ({} tokens in {prompt_secs:.2}s), total {total:.2}s, context {}",
        stats.prompt_tokens,
        all_tokens.len()
    );
    Ok(())
}

fn render_prompt(
    cli: &RunArgs,
    tokenizer: &Tokenizer,
    tok_cfg: &[u8],
    hf_cfg: &[u8],
    arch: &str,
) -> Result<String, Box<dyn std::error::Error>> {
    // The HF tokenizer config carries the template as a plain string on every
    // model in the corpus; a missing or non-string value means no template.
    let cfg_value: serde_json::Value = serde_json::from_slice(tok_cfg).unwrap_or_default();
    let tokenizer_template = cfg_value
        .get("chat_template")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let resolved = resolve_chat_template("", tokenizer_template, arch, hf_cfg);

    let bos = tokenizer
        .bos_id()
        .map(|id| tokenizer.token_string(id).to_string())
        .unwrap_or_default();
    let eos = tokenizer
        .eos_id()
        .map(|id| tokenizer.token_string(id).to_string())
        .unwrap_or_default();

    let mut messages = Vec::new();
    if let Some(system) = &cli.system {
        messages.push(Message {
            role: "system".to_string(),
            content: Some(Value::String(system.clone())),
            ..Default::default()
        });
    }
    messages.push(Message {
        role: "user".to_string(),
        content: Some(Value::String(cli.prompt.clone())),
        ..Default::default()
    });

    let rendered = render_prompt_template(
        &resolved.template,
        &bos,
        &eos,
        tokenizer.add_bos(),
        &messages,
        &[],
        true,
        false,
        arch,
    );
    match rendered {
        Ok(r) if r.matched => Ok(r.output),
        _ => Ok(cli.prompt.clone()),
    }
}

/// Which decoder `mantle run` drives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    /// The dense autoregressive token loop. On a diffusion checkpoint this is
    /// the `ar_head` readout.
    Ar,
    /// Block-diffusion sampling: DDIM, DDPM or the native `fresh_x0`.
    Diffusion,
    /// Self-speculative decoding: the diffusion head drafts, the AR head
    /// verifies.
    Spec,
}

fn parse_mode(text: &str) -> Result<Option<Mode>, Box<dyn std::error::Error>> {
    match text.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(None),
        "ar" => Ok(Some(Mode::Ar)),
        "diffusion" => Ok(Some(Mode::Diffusion)),
        "spec" => Ok(Some(Mode::Spec)),
        other => Err(format!("mode must be auto, ar, diffusion or spec, not {other}").into()),
    }
}

fn is_sigma(model_type: &str) -> bool {
    model_type
        .trim()
        .to_ascii_lowercase()
        .contains("nemotron_labs_sigma")
}

/// The block sampler and the speculative decoder.
///
/// Flags override the checkpoint's own defaults; anything left unset follows the
/// native contract of a `phased_dmd` checkpoint (2 NFE, 32-token blocks,
/// `fresh_x0`, no CFG, no score temperature, `log_snr`) or the reference
/// defaults for the base and instruct models.
fn diffusion_run(
    cli: &RunArgs,
    tokenizer: &Tokenizer,
    prompt_tokens: &[i32],
    mode: Mode,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut sigma = Sigma::load(&cli.model, cli.max_context)?;
    let native = sigma.config.native_family == "phased_dmd";
    let steps = cli.diffusion_steps.unwrap_or(if native {
        sigma.config.native_nfe.saturating_sub(1).max(1)
    } else {
        32
    });
    let block_length = cli.block_length.unwrap_or(if native {
        sigma.config.block_size.max(2)
    } else {
        64
    });
    let sampler = match cli.sampler.as_deref() {
        None if native => DiffSampler::FreshX0,
        None => DiffSampler::Ddpm,
        Some(text) => DiffSampler::parse(text).ok_or("sampler must be ddpm, ddim or fresh_x0")?,
    };
    let time_schedule = match cli.time_schedule.as_deref() {
        None if native => TimeSchedule::LogSnr,
        None => TimeSchedule::EdmSigma,
        Some(text) => {
            TimeSchedule::parse(text).ok_or("time-schedule must be log_snr or edm_sigma")?
        }
    };
    let last_step = match cli.last_step.as_deref() {
        None => LastStep::Argmax,
        Some(text) => LastStep::parse(text).ok_or("last-step must be argmax or softmax")?,
    };
    let gamma_bounds = match cli.gamma_bounds.as_deref() {
        None => GammaBounds::Checkpoint,
        Some(text) => {
            GammaBounds::parse(text).ok_or("gamma-bounds must be checkpoint or legacy")?
        }
    };
    let score_temp = cli.score_temp.unwrap_or(if native { 1.0 } else { 0.75 });
    let cfg = cli.cfg.unwrap_or(1.0);
    let bounds = match gamma_bounds {
        GammaBounds::Checkpoint => sigma.gamma_bounds,
        GammaBounds::Legacy => [-3.0, 6.0],
    };

    let mut noise = SplitMix64Noise::new(cli.seed as u64);
    let mut stdout = std::io::stdout();
    let mut text = String::new();
    let mut stopped = false;
    let stops = cli.stop_string.clone();
    let mut stream = |block: &[i32]| {
        let ids: Vec<u32> = block.iter().map(|&id| id as u32).collect();
        if let Ok(piece) = tokenizer.decode(&ids) {
            text.push_str(&piece);
            print!("{piece}");
            let _ = stdout.flush();
        }
        if stops.iter().any(|needle| text.contains(needle)) {
            stopped = true;
            return false;
        }
        true
    };
    let started = Instant::now();
    let max_new = cli.max_tokens.max(0) as usize;
    match mode {
        Mode::Diffusion => {
            let config = SampleConfig {
                steps,
                block_length,
                sampler,
                time_schedule,
                cfg,
                score_temp,
                last_step,
                gamma_bounds,
                time_rho: 7.0,
            };
            println!(
                "mode=diffusion sampler={} schedule={} steps={} block={} cfg={cfg} \
                 score-temp={score_temp} gamma-bounds={:?} ({:.6}, {:.6})",
                sampler.name(),
                time_schedule.name(),
                steps,
                block_length,
                gamma_bounds,
                bounds[0],
                bounds[1]
            );
            let (tokens, stats) =
                sigma.generate(prompt_tokens, max_new, &config, &mut noise, &mut stream)?;
            let elapsed = started.elapsed().as_secs_f64();
            println!();
            println!(
                "stats: {} tokens in {:.2}s ({:.2} gen TPS), {} blocks, {} NFE ({:.1} per block), \
                 denoise {:.2}s, commit {:.2}s{}",
                tokens.len(),
                elapsed,
                tokens.len() as f64 / elapsed.max(1e-9),
                stats.blocks,
                stats.nfe,
                stats.nfe as f64 / stats.blocks.max(1) as f64,
                stats.denoise.as_secs_f64(),
                stats.commit.as_secs_f64(),
                if stopped {
                    ", stopped on a stop string"
                } else {
                    ""
                }
            );
        }
        Mode::Spec => {
            let config = SpecConfig {
                draft_width: block_length,
                diffusion_calls: steps,
                gamma_bounds,
            };
            println!(
                "mode=spec draft-width={} diffusion-calls={} gamma-bounds={:?} \
                 ({:.6}, {:.6})",
                block_length, steps, gamma_bounds, bounds[0], bounds[1]
            );
            let (tokens, stats) = sigma.generate_speculative(
                prompt_tokens,
                max_new,
                &config,
                &mut noise,
                &mut stream,
            )?;
            let elapsed = started.elapsed().as_secs_f64();
            println!();
            println!(
                "stats: {} tokens in {:.2}s ({:.2} gen TPS), {} rounds, {} draft tokens accepted \
                 (AL {:.2}), {} NFE, draft {:.2}s, verify {:.2}s{}",
                tokens.len(),
                elapsed,
                tokens.len() as f64 / elapsed.max(1e-9),
                stats.rounds,
                stats.accepted,
                stats.mean_accepted_length,
                stats.nfe,
                stats.draft.as_secs_f64(),
                stats.verify.as_secs_f64(),
                if stopped {
                    ", stopped on a stop string"
                } else {
                    ""
                }
            );
        }
        Mode::Ar => unreachable!("ar mode runs the token loop"),
    }
    Ok(())
}
