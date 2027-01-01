//! `mantle benchmark`: generation speed over a fixed prompt.
//!
//! Loads the model once, runs `--warmup` discarded generations, then `--runs`
//! measured ones. The prompt is one user turn through the chat template.

use std::time::{Duration, Instant};

use clap::Args;
use mantle_decoding::gen_config::build_stop_tokens;
use mantle_decoding::sampler::{Sampler, SamplerConfig};
use mantle_engine::batch_decode::{ContinuousBatcher, SequenceState};
use mantle_engine::generate::Stats;
use mantle_engine::generate::{Decoder as GenDecoder, Generator, Model as GenModel};
use mantle_engine::inkling::InklingMtpModel;
use mantle_engine::loader::LoadOptions;
use mantle_engine::nextn_mtp::NextnMtpModel;
use mantle_engine::runner::Runner;
use mantle_tokenizer::from_mcf::TokenizerPaths;

use crate::benchmark_conv::{
    load_conversation_file, preset_messages, preset_tools, split_turn_boundary,
    turn_split_probe_messages,
};
use crate::turn::ProfileReport;
use crate::{
    BackendRequest, Engine, TokenizerDecoder, prepare_model, render_messages_prompt, render_prompt,
};

/// Fixed seed, so runs compare.
const SEED: i64 = 42;

/// Arguments for `mantle benchmark`.
#[derive(Args, Debug)]
#[command(group(clap::ArgGroup::new("model-arg").args(["model_pos", "model"]).required(true)))]
pub struct BenchmarkArgs {
    /// A model name from `mantle ls`, the start of one, or an .mcf path
    #[arg(index = 1, value_name = "MODEL")]
    pub model_pos: Option<std::path::PathBuf>,

    /// Prompt text for benchmarking
    #[arg(index = 2, value_name = "PROMPT")]
    pub prompt_pos: Option<String>,

    /// Model name from `mantle ls`, prefix, or .mcf path
    #[arg(short = 'm', long = "model", help_heading = "Model")]
    pub model: Option<std::path::PathBuf>,

    /// Directory of .mcf models
    #[arg(
        long = "models-path",
        alias = "path",
        value_name = "DIR",
        env = "MANTLE_MODELS_DIR",
        help_heading = "Model"
    )]
    pub models_path: Option<String>,

    /// Execution backend
    #[arg(
        long = "backend",
        env = "MANTLE_BACKEND",
        default_value = "auto",
        value_parser = ["auto", "cpu", "cuda", "metal", "vulkan"],
        help_heading = "Model"
    )]
    pub backend: String,

    /// KV cache precision, default q8 (CUDA treats f32 as f16; also `-ct`)
    #[arg(
        long = "cache-type",
        value_name = "TYPE",
        default_value = "q8",
        value_parser = ["f32", "f16", "q8", "fp4"],
        help_heading = "Model"
    )]
    pub cache_type: String,

    /// Maximum context in tokens (0 uses model maximum; defaults to 8192 for
    /// `chat-4k`, 4096 otherwise)
    #[arg(
        short = 'c',
        long = "max-context",
        value_name = "TOKENS",
        visible_aliases = ["max-ctx", "ctx"],
        env = "MANTLE_MAX_CONTEXT",
        help_heading = "Model"
    )]
    pub max_context: Option<usize>,

    /// Loop count for a looped model (unset uses model default)
    #[arg(long = "loops", value_name = "N", help_heading = "Model")]
    pub loops: Option<usize>,

    /// Adaptive per-token loop early-exit rule, e.g. `msg-gate:0.15,0.15`
    #[arg(long = "loop-exit", value_name = "RULE", help_heading = "Model")]
    pub loop_exit: Option<String>,

    /// KV handling policy for skipped loop visits: `masked` or `unmasked`
    #[arg(
        long = "loop-kv-policy",
        value_name = "POLICY",
        default_value = "masked",
        help_heading = "Model"
    )]
    pub loop_kv_policy: String,

    /// Prompt text for benchmarking
    #[arg(
        short = 'p',
        long,
        default_value = "Explain the theory of relativity in simple terms.",
        help_heading = "Workload"
    )]
    pub prompt: String,

    /// Multi-turn conversation JSON file (`[messages...]` or `{"messages": [...]}`)
    #[arg(
        long = "conversation",
        value_name = "PATH",
        conflicts_with = "preset",
        help_heading = "Workload"
    )]
    pub conversation: Option<std::path::PathBuf>,

    /// Built-in conversation preset
    ///
    /// `chat-2k` and `chat-4k` run chat turns; `agent-2k` runs a read-only
    /// tool-calling loop with tool schemas.
    #[arg(
        long = "preset",
        value_parser = ["chat-2k", "chat-4k", "agent-2k"],
        conflicts_with = "conversation",
        help_heading = "Workload"
    )]
    pub preset: Option<String>,

    /// Reset KV cache before every conversation run (disable prefix reuse)
    #[arg(long = "cold", help_heading = "Workload")]
    pub cold: bool,

    /// Tokens per sequence (0 = prefill only, negative = unbounded)
    #[arg(
        short = 'n',
        long = "steps",
        value_name = "N",
        default_value_t = 128,
        allow_hyphen_values = true,
        help_heading = "Measurement"
    )]
    pub steps: i64,

    /// Warmup runs before timing
    #[arg(
        long,
        value_name = "N",
        default_value_t = 1,
        help_heading = "Measurement"
    )]
    pub warmup: usize,

    /// Measured benchmark runs
    #[arg(
        long,
        value_name = "N",
        default_value_t = 3,
        help_heading = "Measurement"
    )]
    pub runs: usize,

    /// Concurrent greedy sequences (batched conversations require --cold)
    #[arg(
        short = 'b',
        long = "batch",
        value_name = "N",
        default_value_t = 1,
        help_heading = "Measurement"
    )]
    pub batch: usize,

    /// Print per-operation GPU timing breakdown after the runs
    #[arg(long, help_heading = "Measurement")]
    pub profile: bool,

    /// Enable Multi-Token Prediction (MTP) speculative decoding
    #[arg(long = "mtp", env = "MANTLE_MTP", help_heading = "Acceleration")]
    pub mtp: bool,

    /// MTP draft tokens per round (unset uses checkpoint block_size)
    #[arg(
        long = "mtp-steps",
        value_name = "N",
        env = "MANTLE_MTP_STEPS",
        help_heading = "Acceleration"
    )]
    pub mtp_steps: Option<usize>,

    /// DSpark or sidecar draft MCF; enables speculative decoding against it
    #[arg(
        long = "draft-model",
        env = "MANTLE_DRAFT_MODEL",
        help_heading = "Acceleration"
    )]
    pub draft_model: Option<std::path::PathBuf>,

    /// Draft block length; 0 uses the draft config's default
    #[arg(
        long = "draft-tokens",
        default_value_t = 0,
        help_heading = "Acceleration"
    )]
    pub draft_tokens: usize,

    /// Also accept rejected draft tokens with at least this confidence
    #[arg(
        long = "draft-confidence",
        default_value_t = 0.0,
        help_heading = "Acceleration"
    )]
    pub draft_confidence: f64,

    /// Where DFlash 2 selector codebooks are placed on CUDA (`auto`, `host`, or `device`)
    #[arg(
        long = "draft-codebook-placement",
        value_enum,
        default_value_t = crate::DraftCodebookPlacementArg::Auto,
        help_heading = "Acceleration"
    )]
    pub draft_codebook_placement: crate::DraftCodebookPlacementArg,

    /// Hybrid verify-block rollback mode: auto, snapshot, or replay
    #[arg(
        long = "draft-verify-rollback",
        value_enum,
        default_value_t = crate::DraftVerifyRollbackArg::Auto,
        help_heading = "Acceleration"
    )]
    pub draft_verify_rollback: crate::DraftVerifyRollbackArg,

    #[command(flatten, next_help_heading = "Acceleration")]
    pub specache: crate::SpecacheArgs,

    #[command(flatten, next_help_heading = "Diffusion")]
    pub sigma: crate::sigma::SigmaArgs,
}

fn effective_max_context(max_context: Option<usize>, preset: Option<&str>) -> usize {
    match max_context {
        Some(ctx) => ctx,
        None if preset == Some("chat-4k") => 8192,
        None => 4096,
    }
}

impl BenchmarkArgs {
    fn batch_steps(&self) -> Result<Option<usize>, crate::paths::Usage> {
        use crate::paths::Usage;
        match self.batch {
            0 => return Err(Usage("benchmark: --batch must be at least 1".into())),
            1 => return Ok(None),
            _ => {}
        }
        if !self.cold && (self.conversation.is_some() || self.preset.is_some()) {
            return Err(Usage(
                "benchmark: --batch > 1 cannot reuse a warm prefix; pass --cold or --batch 1"
                    .into(),
            ));
        }
        if self.mtp
            || self.mtp_steps.is_some()
            || self.draft_model.is_some()
            || self.loops.is_some()
            || self.specache.specache
        {
            return Err(Usage(
                "benchmark: --batch > 1 does not support --mtp, --mtp-steps, --draft-model, --loops or --specache"
                    .into(),
            ));
        }
        let steps = usize::try_from(self.steps).map_err(|_| {
            Usage("benchmark: --batch > 1 requires a non-negative --steps count".into())
        })?;
        Ok(Some(steps))
    }
}

/// One measured run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RunResult {
    pub prompt_tps: f64,
    pub gen_tps: f64,
    pub total_tps: f64,
    /// Prompt plus generation time.
    pub duration: Duration,
    pub prompt_duration: Duration,
    pub prompt_tokens: usize,
    pub tokens: usize,
    pub spec_rounds: usize,
    pub spec_drafted: usize,
    pub spec_accepted: usize,
}

impl RunResult {
    fn from_stats(stats: &Stats) -> Self {
        let prompt = stats.prompt_duration.as_secs_f64();
        let generation = stats.generation_duration.as_secs_f64();
        let duration = stats.prompt_duration + stats.generation_duration;
        let total = duration.as_secs_f64();
        Self {
            prompt_tps: if prompt > 0.0 {
                stats.prompt_tokens as f64 / prompt
            } else {
                0.0
            },
            gen_tps: if generation > 0.0 {
                stats.tokens_generated as f64 / generation
            } else {
                0.0
            },
            total_tps: if total > 0.0 {
                stats.tokens_generated as f64 / total
            } else {
                0.0
            },
            duration,
            prompt_duration: stats.prompt_duration,
            prompt_tokens: stats.prompt_tokens,
            tokens: stats.tokens_generated,
            spec_rounds: stats.spec_rounds,
            spec_drafted: stats.spec_drafted,
            spec_accepted: stats.spec_accepted,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct ConversationMeta {
    seed_len: usize,
    full_len: usize,
    seed_duration: Option<Duration>,
    cold: bool,
}

/// The results table with an average row.
fn results_table(rows: &[RunResult]) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    out.push_str("=== Results ===\n");
    let _ = writeln!(
        out,
        "{:<6} {:>10} {:>10} {:>10} {:>10} {:>8}",
        "Run", "Prompt", "Gen", "Total", "Duration", "Tokens"
    );
    let _ = writeln!(
        out,
        "{:<6} {:>10} {:>10} {:>10} {:>10} {:>8}",
        "---", "tok/s", "tok/s", "tok/s", "", "tok"
    );
    let (mut sum_prompt, mut sum_gen, mut sum_total) = (0.0, 0.0, 0.0);
    for (i, r) in rows.iter().enumerate() {
        let _ = writeln!(
            out,
            "{:<6} {:>10} {:>10} {:>10} {:>10} {:>8}",
            i + 1,
            crate::human::rate_bare(r.prompt_tps),
            crate::human::rate_bare(r.gen_tps),
            crate::human::rate_bare(r.total_tps),
            crate::human::duration(r.duration.as_secs_f64()),
            crate::human::count(r.tokens)
        );
        sum_prompt += r.prompt_tps;
        sum_gen += r.gen_tps;
        sum_total += r.total_tps;
    }
    if !rows.is_empty() {
        let n = rows.len() as f64;
        let _ = writeln!(
            out,
            "\n{:<6} {:>10} {:>10} {:>10}",
            "Avg",
            crate::human::rate_bare(sum_prompt / n),
            crate::human::rate_bare(sum_gen / n),
            crate::human::rate_bare(sum_total / n)
        );
    }
    out
}

/// Resident set size in MiB, from `/proc/self/status` on Linux.
#[cfg(target_os = "linux")]
fn resident_mib() -> Option<f64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|l| l.starts_with("VmRSS:"))?;
    let kib: f64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kib / 1024.0)
}

#[cfg(windows)]
fn resident_mib() -> Option<f64> {
    use windows_sys::Win32::System::ProcessStatus::{
        GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let size = size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
    let mut counters = PROCESS_MEMORY_COUNTERS {
        cb: size,
        ..Default::default()
    };
    // SAFETY: the pseudo-handle needs no close; the output buffer is `size` bytes.
    let ok = unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, size) };
    (ok != 0).then_some(counters.WorkingSetSize as f64 / 1048576.0)
}

#[cfg(not(any(target_os = "linux", windows)))]
fn resident_mib() -> Option<f64> {
    None
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct VramReport {
    used_bytes: usize,
    total_bytes: usize,
    weight_bytes: usize,
    kv_bytes: usize,
    scratch_bytes: usize,
    host_weight_bytes: usize,
    device_expert_layers: usize,
    host_expert_layers: usize,
    device_dense_ffn_layers: usize,
    host_dense_ffn_layers: usize,
}

fn vram_line(vram: &VramReport) -> String {
    let bytes = |n: usize| crate::human::bytes(n as u64);
    let total_moe = vram.device_expert_layers + vram.host_expert_layers;
    let total_dense = vram.device_dense_ffn_layers + vram.host_dense_ffn_layers;
    let device_moe = if vram.device_expert_layers > 0 {
        format!(", {}/{total_moe} MoE on device", vram.device_expert_layers)
    } else if vram.host_dense_ffn_layers > 0 && vram.device_dense_ffn_layers > 0 {
        format!(
            ", {}/{total_dense} FFN on device",
            vram.device_dense_ffn_layers
        )
    } else {
        String::new()
    };
    let host = if vram.host_weight_bytes > 0
        || vram.host_expert_layers > 0
        || vram.host_dense_ffn_layers > 0
    {
        if vram.host_expert_layers > 0 && vram.host_dense_ffn_layers > 0 {
            format!(
                "; host {} (experts {}/{total_moe} MoE, FFN {}/{total_dense} layers)",
                bytes(vram.host_weight_bytes),
                vram.host_expert_layers,
                vram.host_dense_ffn_layers,
            )
        } else if vram.host_dense_ffn_layers > 0 {
            format!(
                "; host FFN {} ({}/{total_dense} layers)",
                bytes(vram.host_weight_bytes),
                vram.host_dense_ffn_layers,
            )
        } else if total_moe > 0 {
            format!(
                "; host experts {} ({}/{total_moe} MoE)",
                bytes(vram.host_weight_bytes),
                vram.host_expert_layers,
            )
        } else {
            format!("; host experts {}", bytes(vram.host_weight_bytes))
        }
    } else {
        String::new()
    };
    format!(
        "VRAM:   {} / {} (weights {}{device_moe}, KV {}, scratch {}{host})",
        bytes(vram.used_bytes),
        bytes(vram.total_bytes),
        bytes(vram.weight_bytes),
        bytes(vram.kv_bytes),
        bytes(vram.scratch_bytes),
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SpecacheTelemetry {
    proxy_steps: u64,
    lru_hits: u64,
    lru_total: u64,
    bytes_fetched_h2d: u64,
    host_kv_bytes_allocated: usize,
}

impl SpecacheTelemetry {
    fn from_cpu(
        stats: &mantle_engine::specache::SpecacheStats,
        host_kv_bytes_allocated: usize,
    ) -> Self {
        Self {
            proxy_steps: stats.head_steps,
            lru_hits: stats.vram_cache_hits,
            lru_total: stats.vram_cache_total,
            bytes_fetched_h2d: 0,
            host_kv_bytes_allocated,
        }
    }

    #[cfg(feature = "cuda")]
    fn from_cuda(stats: mantle_cuda::DeviceSpecacheStats) -> Self {
        Self {
            proxy_steps: stats.proxy_steps,
            lru_hits: stats.lru_hits,
            lru_total: stats.lru_hits.saturating_add(stats.lru_misses),
            bytes_fetched_h2d: stats.bytes_fetched_h2d,
            host_kv_bytes_allocated: stats.host_kv_bytes_allocated,
        }
    }
}

fn specache_line(stats: &SpecacheTelemetry) -> String {
    let hit_pct = if stats.lru_total > 0 {
        100.0 * stats.lru_hits as f64 / stats.lru_total as f64
    } else {
        0.0
    };
    let h2d_mib = stats.bytes_fetched_h2d as f64 / 1_048_576.0;
    let host_mib = stats.host_kv_bytes_allocated as f64 / 1_048_576.0;
    format!(
        "SpeCache: proxy_steps={}, LRU hit {hit_pct:.1}% ({}/{}), H2D {h2d_mib:.2} MiB, host KV {host_mib:.2} MiB",
        stats.proxy_steps, stats.lru_hits, stats.lru_total,
    )
}

/// Runs `mantle benchmark`.
pub fn run(mut args: BenchmarkArgs) -> Result<(), Box<dyn std::error::Error>> {
    crate::turn::validate_speculative_flags(
        args.mtp,
        args.mtp_steps,
        args.draft_model.as_deref(),
        0,
        None,
    )?;
    let batch_steps = args.batch_steps()?;
    args.prompt = args
        .prompt_pos
        .take()
        .unwrap_or_else(|| std::mem::take(&mut args.prompt));
    let model = crate::required(args.model_pos.take(), args.model.take());
    let model = crate::paths::resolve_model_arg(
        Some(&model.to_string_lossy()),
        args.models_path.as_deref(),
    )?;
    let stat = std::fs::metadata(&model)
        .map_err(|e| format!("benchmark: stat model path {:?}: {e}", model.display()))?;
    let is_mcf = model
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("mcf"));
    if stat.is_dir() || !is_mcf {
        return Err("benchmark only supports .mcf files".into());
    }
    let (conv_messages, conv_tools) = match (&args.conversation, &args.preset) {
        (Some(path), _) => (Some(load_conversation_file(path)?), Vec::new()),
        (_, Some(preset)) => (Some(preset_messages(preset)?), preset_tools(preset)),
        (None, None) => (None, Vec::new()),
    };
    let effective_max_context = effective_max_context(args.max_context, args.preset.as_deref());

    let sigma_ar_mode = args.sigma.mode.trim().eq_ignore_ascii_case("ar");
    if !sigma_ar_mode
        && mantle_engine::loader::open_container(&model)
            .is_ok_and(|info| info.spec.name == "nemotron_labs_sigma")
    {
        return run_sigma_benchmark(
            &model,
            &args,
            stat.len(),
            effective_max_context,
            conv_messages.as_deref(),
            &conv_tools,
            batch_steps,
        );
    }

    let cache_type = crate::kv_dtype(&args.cache_type);
    let specache = args.specache.options();
    let mtp_steps = crate::turn::resolve_mtp_steps(args.mtp, args.mtp_steps, args.draft_tokens);
    let load_opts = LoadOptions {
        build_quant_cache: true,
        cache_q8: false,
        cache_type,
        load_mtp: args.mtp,
        ..LoadOptions::default()
    };
    let loop_exit = crate::parse_loop_exit_args(args.loop_exit.as_deref(), &args.loop_kv_policy)?;
    let tokenizer_paths = TokenizerPaths::default();
    let load_start = Instant::now();
    let prepared = prepare_model(
        BackendRequest {
            model: &model,
            tokenizer_paths: &tokenizer_paths,
            backend: &args.backend,
            max_context: Some(effective_max_context),
            loops: args.loops,
            loops_optional: false,
            loop_exit,
            cpu_only: None,
            profile: args.profile,
            mtp: args.mtp,
            mtp_steps,
            draft_verify_rollback: args.draft_verify_rollback,
            draft_model: args.draft_model.as_deref(),
            draft_tokens: args.draft_tokens,
            draft_confidence: args.draft_confidence,
            draft_codebook_placement: args.draft_codebook_placement,
            specache,
            fp4_kv: args.cache_type == "fp4",
        },
        &load_opts,
    )?;
    let load_time = load_start.elapsed();

    let crate::Prepared {
        engine,
        tokenizer,
        gen_defaults,
        tok_cfg,
        hf_cfg,
        arch,
    } = prepared;
    let (tokens, seed_len) = render_benchmark_tokens(
        &args,
        effective_max_context,
        conv_messages.as_deref(),
        &conv_tools,
        &tokenizer,
        &tok_cfg,
        &hf_cfg,
        &arch,
    )?;
    let sampler = Sampler::new(SamplerConfig {
        seed: SEED,
        temperature: gen_defaults.temperature.map(|v| v as f32).unwrap_or(0.8),
        top_k: gen_defaults.top_k.map(|v| v as i32).unwrap_or(40),
        top_p: gen_defaults.top_p.map(|v| v as f32).unwrap_or(0.95),
        repeat_penalty: gen_defaults
            .repetition_penalty
            .map(|v| v as f32)
            .unwrap_or(1.1),
        ..Default::default()
    });
    let stop = build_stop_tokens(
        tokenizer.eos_id().map(|id| id as i32).unwrap_or(-1),
        &gen_defaults.eos_token_ids,
    );

    let size = crate::human::bytes(stat.len());
    let cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
    let backend = match &engine {
        Engine::Cpu(_) => "cpu",
        #[cfg(feature = "cuda")]
        Engine::Cuda(_) => "cuda",
        #[cfg(feature = "metal")]
        Engine::Metal(_) => "metal",
        #[cfg(feature = "vulkan")]
        Engine::Vulkan(_) => "vulkan",
    };
    println!("=== Mantle Benchmark ===");
    println!("Model:    {} ({size})", model.display());
    println!("Backend:  {backend}");
    println!("Batch:    {}", args.batch);
    println!("CPUs:     {cpus}");
    println!(
        "Load:     {}",
        crate::human::duration(load_time.as_secs_f64())
    );
    println!("Steps:    {} tokens", args.steps);
    println!("Warmup:   {} runs", args.warmup);
    println!("Runs:     {}", args.runs);
    if args.mtp {
        match mtp_steps {
            Some(steps) => println!("MTP:      enabled (steps={steps})"),
            None => println!("MTP:      enabled"),
        }
    }
    if let Some(sc) = specache {
        println!(
            "SpeCache: {} (cache={})",
            sc.banner_label(),
            sc.hot_cache_slots
        );
    }
    if let Some(split) = seed_len {
        let mode_label = if args.cold {
            "conversation (cold)"
        } else {
            "conversation (warm prefix)"
        };
        let label = args
            .preset
            .as_deref()
            .or_else(|| args.conversation.as_ref().and_then(|p| p.to_str()))
            .unwrap_or("custom");
        println!("Mode:     {mode_label} [{label}]");
        println!(
            "Context:  {} total ({split} history + {} turn)",
            tokens.len(),
            tokens.len().saturating_sub(split)
        );
    }
    println!();

    let decoder = TokenizerDecoder(&tokenizer);
    // Without the `cuda` feature this match has a single arm.
    #[allow(clippy::infallible_destructuring_match)]
    let (results, conv_meta, rss_mib, vram, specache_telemetry, profile): (
        _,
        Option<ConversationMeta>,
        _,
        Option<VramReport>,
        Option<SpecacheTelemetry>,
        Option<ProfileReport>,
    ) = match engine {
        Engine::Cpu(instance) => {
            let passes = args
                .loops
                .unwrap_or_else(|| instance.config.default_loop_passes());
            let (results, conv_meta, rss_mib, sc_stats) = if let Some(steps) = batch_steps {
                let Runner::Dense(model) = Runner::load_with_passes(*instance, passes)? else {
                    return Err("benchmark: this CPU model does not support --batch > 1".into());
                };
                let mut batcher = ContinuousBatcher::new(*model)?;
                if args.batch > batcher.max_batch() {
                    return Err(format!(
                        "benchmark: --batch {} exceeds the CPU batch limit {}",
                        args.batch,
                        batcher.max_batch()
                    )
                    .into());
                }
                let results = bench_continuous_batch(
                    &mut batcher,
                    &tokens,
                    args.batch,
                    steps,
                    args.warmup,
                    args.runs,
                )?;
                (results, None, resident_mib(), None)
            } else if args.mtp {
                if specache.is_some() {
                    crate::style::notice(
                        "--specache is not available with --mtp; benchmarking without it",
                    );
                }
                let (results, meta) = if instance.nextn_mtp.is_some() {
                    let model = NextnMtpModel::new(*instance, mtp_steps)?;
                    let mut generator = Generator::new(model, sampler, decoder, stop);
                    bench_execute(&mut generator, &tokens, seed_len, &args, || {})?
                } else {
                    let model = InklingMtpModel::new(*instance, passes, mtp_steps)?;
                    let mut generator = Generator::new(model, sampler, decoder, stop);
                    bench_execute(&mut generator, &tokens, seed_len, &args, || {})?
                };
                (results, meta, resident_mib(), None)
            } else if let Some(draft) = &args.draft_model {
                if specache.is_some() {
                    crate::style::notice(
                        "--specache is not available with --draft-model; benchmarking without it",
                    );
                }
                let model = mantle_engine::dspark::load_dspark_for_target(
                    *instance,
                    draft,
                    &load_opts,
                    args.draft_tokens,
                    args.draft_confidence,
                )?;
                let mut generator = Generator::new(model, sampler, decoder, stop);
                let (results, meta) =
                    bench_execute(&mut generator, &tokens, seed_len, &args, || {})?;
                (results, meta, resident_mib(), None)
            } else {
                let mut model = Runner::load_with_passes(*instance, passes)?;
                if let Some(sc) = specache {
                    let arch_name = model.instance().config.arch.clone();
                    if model.supports_specache()
                        && let Some(dense) = model.dense_mut()
                    {
                        dense.enable_specache(sc.to_engine_config());
                    } else {
                        crate::style::notice(&format!(
                            "--specache is not available for {arch_name}; benchmarking without it"
                        ));
                    }
                }
                let mut generator = Generator::new(model, sampler, decoder, stop);
                let (results, meta) =
                    bench_execute(&mut generator, &tokens, seed_len, &args, || {})?;
                let sc_stats = match generator.model() {
                    Runner::Dense(dense) => dense.specache_stats().map(|stats| {
                        let host_kv = dense.kv_cache_bytes(dense.position()).unwrap_or(0);
                        SpecacheTelemetry::from_cpu(stats, host_kv)
                    }),
                    Runner::Inkling(_) => None,
                };
                (results, meta, resident_mib(), sc_stats)
            };
            (results, conv_meta, rss_mib, None, sc_stats, None)
        }
        #[cfg(feature = "cuda")]
        Engine::Cuda(mut device) => {
            let handle = device.profile_handle();
            let (results, conv_meta, rss_mib, vram, sc_stats, adaptive_summary) =
                if let Some(steps) = batch_steps {
                    let after_warmup = || {
                        if let Some(handle) = &handle {
                            handle.reset();
                        }
                        mantle_engine::profile::host_moe::reset();
                    };
                    if !device.supports_continuous_batch() {
                        return Err(
                            "benchmark: this CUDA model does not support --batch > 1".into()
                        );
                    }
                    let u32_tokens: Vec<u32> = tokens.iter().map(|&t| t as u32).collect();
                    let results = bench_cuda_continuous_batch(
                        &mut device,
                        &u32_tokens,
                        args.batch,
                        steps,
                        args.warmup,
                        args.runs,
                        after_warmup,
                    )?;
                    let rss_mib = resident_mib();
                    let vram = cuda_vram_report(&device);
                    (results, None, rss_mib, vram, None, None)
                } else {
                    let mut generator = Generator::new(*device, sampler, decoder, stop);
                    // The warm-up passes are not part of the table.
                    let (results, conv_meta) =
                        bench_execute(&mut generator, &tokens, seed_len, &args, || {
                            if let Some(handle) = &handle {
                                handle.reset();
                            }
                            mantle_engine::profile::host_moe::reset();
                        })?;
                    let rss_mib = resident_mib();
                    let vram = cuda_vram_report(generator.model());
                    let sc_stats = generator
                        .model()
                        .specache_stats()
                        .map(SpecacheTelemetry::from_cuda);
                    let adaptive_summary = generator
                        .model()
                        .adaptive_loop_stats()
                        .map(mantle_engine::inkling::AdaptiveLoopStats::format_summary);
                    (
                        results,
                        conv_meta,
                        rss_mib,
                        vram,
                        sc_stats,
                        adaptive_summary,
                    )
                };
            if let Some(summary) = adaptive_summary {
                println!("Adaptive: {summary}");
            }
            let report = handle.map(|handle| Box::new(move || handle.report()) as ProfileReport);
            (results, conv_meta, rss_mib, vram, sc_stats, report)
        }
        #[cfg(feature = "metal")]
        Engine::Metal(device) => {
            if batch_steps.is_some() {
                return Err("benchmark: the Metal backend does not support --batch > 1 yet".into());
            }
            let handle = device.profiler_handle();
            let mut generator = Generator::new(*device, sampler, decoder, stop);
            let (results, conv_meta) =
                bench_execute(&mut generator, &tokens, seed_len, &args, || {})?;
            let rss_mib = resident_mib();
            let res = generator.model().residency();
            let vram = Some(VramReport {
                used_bytes: res.weights_bytes + res.kv_bytes + res.scratch_bytes,
                total_bytes: res.total_memory_bytes,
                weight_bytes: res.weights_bytes,
                kv_bytes: res.kv_bytes,
                scratch_bytes: res.scratch_bytes,
                host_weight_bytes: 0,
                device_expert_layers: 0,
                host_expert_layers: 0,
                device_dense_ffn_layers: 0,
                host_dense_ffn_layers: 0,
            });
            let report = handle.map(|handle| {
                Box::new(move || handle.lock().map(|g| g.clone()).unwrap_or_default())
                    as ProfileReport
            });
            (results, conv_meta, rss_mib, vram, None, report)
        }
        #[cfg(feature = "vulkan")]
        Engine::Vulkan(device) => {
            if batch_steps.is_some() {
                return Err(
                    "benchmark: the Vulkan backend does not support --batch > 1 yet".into(),
                );
            }
            let handle = device.profiler_handle();
            let mut generator = Generator::new(*device, sampler, decoder, stop);
            let (results, conv_meta) =
                bench_execute(&mut generator, &tokens, seed_len, &args, || {})?;
            let rss_mib = resident_mib();
            let res = generator.model().residency();
            let vram = Some(VramReport {
                used_bytes: res.weights_bytes + res.kv_bytes + res.scratch_bytes,
                total_bytes: res.total_vram_bytes,
                weight_bytes: res.weights_bytes,
                kv_bytes: res.kv_bytes,
                scratch_bytes: res.scratch_bytes,
                host_weight_bytes: 0,
                device_expert_layers: 0,
                host_expert_layers: 0,
                device_dense_ffn_layers: 0,
                host_dense_ffn_layers: 0,
            });
            let report = handle.map(|handle| {
                Box::new(move || handle.lock().map(|g| g.clone()).unwrap_or_default())
                    as ProfileReport
            });
            (results, conv_meta, rss_mib, vram, None, report)
        }
    };
    print_report(
        &results,
        conv_meta.as_ref(),
        rss_mib,
        vram.as_ref(),
        specache_telemetry.as_ref(),
    );
    if mantle_engine::profile::host_moe::enabled() {
        mantle_engine::profile::host_moe::dump();
    }
    if args.profile {
        println!();
        match &profile {
            Some(report) => println!("{}", report()),
            None => crate::style::notice("--profile has a table only on the CUDA backend"),
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn cuda_vram_report(dev: &mantle_cuda::DeviceModel) -> Option<VramReport> {
    let residency = dev.residency();
    dev.vram_usage()
        .ok()
        .map(|(used_bytes, total_bytes)| VramReport {
            used_bytes,
            total_bytes,
            weight_bytes: residency.weight_bytes,
            kv_bytes: residency.kv_bytes,
            scratch_bytes: residency.scratch_bytes,
            host_weight_bytes: residency.host_weight_bytes,
            device_expert_layers: residency.device_expert_layers,
            host_expert_layers: residency.host_expert_layers,
            device_dense_ffn_layers: residency.device_dense_ffn_layers,
            host_dense_ffn_layers: residency.host_dense_ffn_layers,
        })
}

#[allow(clippy::too_many_arguments)]
fn render_benchmark_tokens(
    args: &BenchmarkArgs,
    effective_max_context: usize,
    conv_messages: Option<&[mantle_app::template::Message]>,
    conv_tools: &[mantle_app::template::Value],
    tokenizer: &mantle_tokenizer::Tokenizer,
    tok_cfg: &[u8],
    hf_cfg: &[u8],
    arch: &str,
) -> Result<(Vec<i32>, Option<usize>), Box<dyn std::error::Error>> {
    let encode_prompt = |text: &str| -> Result<Vec<i32>, Box<dyn std::error::Error>> {
        Ok(tokenizer
            .encode(text)?
            .iter()
            .map(|&id| id as i32)
            .collect())
    };
    if let Some(messages) = conv_messages {
        let fallback = messages
            .last()
            .and_then(|m| m.text())
            .unwrap_or(&args.prompt);
        let full_text = render_messages_prompt(
            messages, conv_tools, fallback, tokenizer, tok_cfg, hf_cfg, arch, None, None, false,
        )?
        .text;
        let full_tokens = encode_prompt(&full_text)?;
        let probe_msgs = turn_split_probe_messages(messages);
        let probe_text = render_messages_prompt(
            &probe_msgs,
            conv_tools,
            fallback,
            tokenizer,
            tok_cfg,
            hf_cfg,
            arch,
            None,
            None,
            false,
        )?
        .text;
        let probe_tokens = encode_prompt(&probe_text)?;
        let split = split_turn_boundary(&full_tokens, &probe_tokens);
        if full_tokens.is_empty() || (!args.cold && (split == 0 || split == full_tokens.len())) {
            return Err("benchmark: no distinct conversation prefix and final turn; check the template or pass --cold".into());
        }
        let need = full_tokens
            .len()
            .saturating_add(usize::try_from(args.steps.max(0)).unwrap_or(usize::MAX));
        if effective_max_context > 0 && need > effective_max_context {
            return Err(format!(
                "benchmark: conversation + steps needs {need} tokens, exceeding --max-context {effective_max_context} (pass `-c {}`)",
                need.checked_next_power_of_two().unwrap_or(need)
            )
            .into());
        }
        Ok((full_tokens, Some(split)))
    } else {
        // Fixed prompt and sampling, and the model's default effort, so runs
        // compare.
        let prompt_text = render_prompt(
            None,
            &args.prompt,
            tokenizer,
            tok_cfg,
            hf_cfg,
            arch,
            None,
            &mantle_engine::multimodal::MediaInput::default(),
            None,
            false,
        )?
        .text;
        Ok((encode_prompt(&prompt_text)?, None))
    }
}

struct SigmaBenchParams<'a> {
    mode: crate::sigma::DecoderMode,
    sample: &'a mantle_engine::diffusion::SampleConfig,
    spec: &'a mantle_engine::diffusion::SpecConfig,
    stop_tokens: &'a [i32],
}

fn bench_sigma_session<B: mantle_engine::diffusion::SigmaBackend>(
    session: &mut mantle_engine::diffusion::SigmaSession<B>,
    params: &SigmaBenchParams<'_>,
    tokens: &[i32],
    args: &BenchmarkArgs,
    mut after_warmup: impl FnMut(),
) -> Result<Vec<RunResult>, String> {
    use mantle_engine::diffusion::SplitMix64Noise;

    let room = session.max_seq_len().saturating_sub(tokens.len());
    let max_new = if args.steps < 0 {
        room
    } else {
        (args.steps as usize).min(room)
    };
    let mut results = Vec::with_capacity(args.runs);
    for iter in 0..args.warmup + args.runs {
        if iter == args.warmup {
            after_warmup();
        }
        session.reset();
        let mut noise = SplitMix64Noise::new(SEED as u64 + iter as u64);
        let stats = if max_new == 0 {
            let started = Instant::now();
            match params.mode {
                crate::sigma::DecoderMode::Diffusion => session
                    .backend_mut()
                    .encode_clean(tokens)
                    .map_err(|e| e.to_string())?,
                crate::sigma::DecoderMode::Spec => {
                    session
                        .backend_mut()
                        .encode_clean_ar(tokens, true)
                        .map_err(|e| e.to_string())?;
                }
                crate::sigma::DecoderMode::Ar => unreachable!(),
            }
            Stats {
                prompt_tokens: tokens.len(),
                prompt_duration: started.elapsed(),
                ..Stats::default()
            }
        } else {
            let mut generated = 0usize;
            let mut on_block = |block: &[i32]| {
                for &tok in block {
                    if params.stop_tokens.contains(&tok) {
                        return false;
                    }
                    generated += 1;
                    if generated >= max_new {
                        return false;
                    }
                }
                true
            };
            match params.mode {
                crate::sigma::DecoderMode::Diffusion => {
                    let (_, s) = session
                        .generate(tokens, max_new, params.sample, &mut noise, &mut on_block)
                        .map_err(|e| e.to_string())?;
                    Stats {
                        prompt_tokens: tokens.len(),
                        tokens_generated: generated,
                        prompt_duration: s.prompt_duration,
                        generation_duration: s.denoise + s.commit,
                        ..Stats::default()
                    }
                }
                crate::sigma::DecoderMode::Spec => {
                    let (_, s) = session
                        .generate_speculative(
                            tokens,
                            max_new,
                            params.spec,
                            &mut noise,
                            &mut on_block,
                        )
                        .map_err(|e| e.to_string())?;
                    Stats {
                        prompt_tokens: tokens.len(),
                        tokens_generated: generated,
                        prompt_duration: s.prompt_duration,
                        generation_duration: s.draft + s.verify,
                        spec_rounds: s.rounds,
                        spec_drafted: if s.drafted > 0 {
                            s.drafted
                        } else {
                            s.rounds * params.spec.draft_width
                        },
                        spec_accepted: s.accepted,
                        ..Stats::default()
                    }
                }
                crate::sigma::DecoderMode::Ar => unreachable!(),
            }
        };
        if iter >= args.warmup {
            results.push(RunResult::from_stats(&stats));
        }
    }
    Ok(results)
}

#[allow(clippy::too_many_arguments)]
fn run_sigma_benchmark(
    model: &std::path::Path,
    args: &BenchmarkArgs,
    model_size: u64,
    effective_max_context: usize,
    conv_messages: Option<&[mantle_app::template::Message]>,
    conv_tools: &[mantle_app::template::Value],
    batch_steps: Option<usize>,
) -> Result<(), Box<dyn std::error::Error>> {
    use crate::paths::Usage;
    use crate::sigma::{DecoderMode, LoadedSigmaBackend, load_prepared};
    use mantle_engine::diffusion::SigmaSession;

    if batch_steps.is_some() {
        return Err(
            Usage("benchmark: --batch > 1 is not supported for Sigma checkpoints".into()).into(),
        );
    }
    if args.mtp || args.mtp_steps.is_some() {
        return Err(Usage("benchmark: --mtp is not supported for Sigma checkpoints".into()).into());
    }
    if args.draft_model.is_some() {
        return Err(Usage(
            "benchmark: --draft-model is not supported for Sigma checkpoints".into(),
        )
        .into());
    }
    if args.specache.specache {
        return Err(
            Usage("benchmark: --specache is not supported for Sigma checkpoints".into()).into(),
        );
    }
    if conv_messages.is_some() && !args.cold {
        return Err(Usage("benchmark: Sigma conversation benchmarks require --cold".into()).into());
    }

    let request = crate::sigma::Request::from_sigma_args(&args.sigma, false)?;
    let tokenizer_paths = TokenizerPaths::default();
    let load_start = Instant::now();
    let Some(prepared) = load_prepared(
        model,
        &request,
        &args.backend,
        &args.cache_type,
        (effective_max_context > 0).then_some(effective_max_context),
        false,
        args.profile,
        false,
        crate::verify::VerifyPolicy::Auto,
        None,
        &tokenizer_paths,
        None,
    )?
    else {
        return Err(
            Usage("benchmark: --mode ar uses the standard AR benchmark path".into()).into(),
        );
    };
    let load_time = load_start.elapsed();

    let (tokens, seed_len) = render_benchmark_tokens(
        args,
        effective_max_context,
        conv_messages,
        conv_tools,
        &prepared.tokenizer,
        &prepared.tok_cfg,
        &prepared.hf_cfg,
        "nemotron_labs_sigma",
    )?;
    let size = crate::human::bytes(model_size);
    let cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
    let backend_name = prepared.backend.backend_name();
    println!("=== Mantle Benchmark ===");
    println!("Model:    {} ({size})", model.display());
    println!("Backend:  {backend_name} (kv {})", prepared.kv_label);
    match prepared.mode {
        DecoderMode::Diffusion => println!(
            "Sigma:    diffusion ({} steps, block {}, {}, {}, cfg {}, temp {})",
            prepared.sample.steps,
            prepared.sample.block_length,
            prepared.sample.sampler.name(),
            prepared.sample.time_schedule.name(),
            prepared.sample.cfg,
            prepared.sample.score_temp,
        ),
        DecoderMode::Spec => println!(
            "Sigma:    self-speculative (draft width {}, {} call(s)/round)",
            prepared.spec.draft_width, prepared.spec.diffusion_calls,
        ),
        DecoderMode::Ar => {}
    }
    println!("Batch:    {}", args.batch);
    println!("CPUs:     {cpus}");
    println!(
        "Load:     {}",
        crate::human::duration(load_time.as_secs_f64())
    );
    println!("Steps:    {} tokens", args.steps);
    println!("Warmup:   {} runs", args.warmup);
    println!("Runs:     {}", args.runs);
    if let Some(split) = seed_len {
        let label = args
            .preset
            .as_deref()
            .or_else(|| args.conversation.as_ref().and_then(|p| p.to_str()))
            .unwrap_or("custom");
        println!("Mode:     conversation (cold) [{label}]");
        println!(
            "Context:  {} total ({split} history + {} turn)",
            tokens.len(),
            tokens.len().saturating_sub(split)
        );
    }
    println!();

    let params = SigmaBenchParams {
        mode: prepared.mode,
        sample: &prepared.sample,
        spec: &prepared.spec,
        stop_tokens: &prepared.stop_tokens,
    };

    #[allow(clippy::infallible_destructuring_match)]
    let (results, rss_mib, vram): (_, _, Option<VramReport>) = match prepared.backend {
        LoadedSigmaBackend::Cpu(sigma) => {
            let mut session = SigmaSession::new(*sigma);
            let results = bench_sigma_session(&mut session, &params, &tokens, args, || {})?;
            (results, resident_mib(), None)
        }
        #[cfg(feature = "cuda")]
        LoadedSigmaBackend::Cuda(dev) => {
            let handle = dev.model().profile_handle();
            let mut session = SigmaSession::new(*dev);
            let results = bench_sigma_session(&mut session, &params, &tokens, args, || {
                if let Some(handle) = &handle {
                    handle.reset();
                }
            })?;
            let rss_mib = resident_mib();
            let vram = cuda_vram_report(session.backend().model());
            (results, rss_mib, vram)
        }
    };
    let conv_meta = seed_len.map(|split| ConversationMeta {
        seed_len: split,
        full_len: tokens.len(),
        seed_duration: None,
        cold: true,
    });
    print_report(&results, conv_meta.as_ref(), rss_mib, vram.as_ref(), None);
    if args.profile {
        println!();
        match &prepared.profile {
            Some(report) => println!("{}", report()),
            None => crate::style::notice("--profile has a table only on the CUDA backend"),
        }
    }
    Ok(())
}

fn print_report(
    results: &[RunResult],
    conv: Option<&ConversationMeta>,
    rss_mib: Option<f64>,
    vram: Option<&VramReport>,
    specache: Option<&SpecacheTelemetry>,
) {
    print!("{}", results_table(results));
    let total_rounds: usize = results.iter().map(|r| r.spec_rounds).sum();
    let total_drafted: usize = results.iter().map(|r| r.spec_drafted).sum();
    let total_accepted: usize = results.iter().map(|r| r.spec_accepted).sum();
    if total_rounds > 0 {
        let mean = (total_rounds + total_accepted) as f64 / total_rounds as f64;
        let rate = if total_drafted > 0 {
            100.0 * total_accepted as f64 / total_drafted as f64
        } else {
            0.0
        };
        println!(
            "Spec:   {mean:.2} tok/step ({rate:.1}% draft accept, {total_accepted}/{total_drafted} across {total_rounds} rounds)"
        );
    }
    if let Some(meta) = conv
        && !results.is_empty()
    {
        if let Some(seed_dur) = meta.seed_duration {
            let seed_tps = meta.seed_len as f64 / seed_dur.as_secs_f64().max(1e-9);
            println!(
                "Seed:   {} tok in {} ({})",
                crate::human::count(meta.seed_len),
                crate::human::duration(seed_dur.as_secs_f64()),
                crate::human::rate(seed_tps),
            );
        }
        let n = results.len() as f64;
        let avg_prompt: f64 = results.iter().map(|r| r.prompt_tokens as f64).sum::<f64>() / n;
        let avg_cached = (meta.full_len as f64 - avg_prompt).max(0.0);
        let avg_ttft: f64 = results
            .iter()
            .map(|r| r.prompt_duration.as_secs_f64())
            .sum::<f64>()
            / n;
        let prefix_label = if meta.cold { "Cold" } else { "Prefix" };
        println!(
            "{prefix_label}: {} cached tok, {} prefill tok, TTFT {}",
            crate::human::count(avg_cached.round() as usize),
            crate::human::count(avg_prompt.round() as usize),
            crate::human::duration(avg_ttft),
        );
    }
    if rss_mib.is_some() || vram.is_some() || specache.is_some() {
        println!();
    }
    if let Some(mib) = rss_mib {
        println!(
            "Memory: {} RSS",
            crate::human::bytes((mib * 1048576.0) as u64)
        );
    }
    if let Some(vram) = vram {
        println!("{}", vram_line(vram));
    }
    if let Some(sc) = specache {
        println!("{}", specache_line(sc));
    }
}

#[cfg(feature = "cuda")]
fn bench_cuda_continuous_batch(
    device: &mut mantle_cuda::DeviceModel,
    tokens: &[u32],
    batch_size: usize,
    steps: usize,
    warmup: usize,
    runs: usize,
    after_warmup: impl Fn(),
) -> Result<Vec<RunResult>, String> {
    let mut seqs: Vec<mantle_cuda::DeviceSequenceState> = (0..batch_size)
        .map(|_| mantle_cuda::DeviceSequenceState::new(device).map_err(|e| e.to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    let mut results = Vec::with_capacity(runs);
    let mut seq_refs: Vec<_> = seqs.iter_mut().collect();
    let mut next_toks = Vec::with_capacity(batch_size);

    for iter in 0..warmup + runs {
        if iter == warmup {
            after_warmup();
        }
        for seq in &mut seq_refs {
            seq.reset();
        }
        next_toks.clear();
        let prompt_start = Instant::now();
        for seq in &mut seq_refs {
            let logits = device
                .prefill_sequence(seq, tokens)
                .map_err(|e| e.to_string())?;
            let next = logits
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .map(|(idx, _)| idx as u32)
                .unwrap_or(0);
            next_toks.push(next);
        }
        let prompt_dur = prompt_start.elapsed();

        let gen_start = Instant::now();
        for _ in 0..steps {
            let logits_batch = device
                .step_batch(&mut seq_refs, &next_toks)
                .map_err(|e| e.to_string())?;
            for (i, logits) in logits_batch.iter().enumerate() {
                next_toks[i] = logits
                    .iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| a.total_cmp(b))
                    .map(|(idx, _)| idx as u32)
                    .unwrap_or(0);
            }
        }
        let gen_dur = gen_start.elapsed();

        if iter >= warmup {
            results.push(RunResult::from_stats(&Stats {
                prompt_tokens: batch_size * tokens.len(),
                tokens_generated: batch_size * steps,
                prompt_duration: prompt_dur,
                generation_duration: gen_dur,
                ..Stats::default()
            }));
        }
    }

    Ok(results)
}

fn bench_continuous_batch(
    batcher: &mut ContinuousBatcher,
    tokens: &[i32],
    batch_size: usize,
    steps: usize,
    warmup: usize,
    runs: usize,
) -> Result<Vec<RunResult>, String> {
    let mut seqs: Vec<SequenceState> = (0..batch_size)
        .map(|_| SequenceState::new(batcher.model()))
        .collect();
    let mut results = Vec::with_capacity(runs);
    let mut seq_refs: Vec<_> = seqs.iter_mut().collect();
    let mut next_toks = Vec::with_capacity(batch_size);

    for iter in 0..warmup + runs {
        for seq in &mut seq_refs {
            seq.reset();
        }
        next_toks.clear();
        let prompt_start = Instant::now();
        for seq in &mut seq_refs {
            let logits = batcher
                .prefill_sequence(seq, tokens)
                .map_err(|e| e.to_string())?;
            let next = logits
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .map(|(idx, _)| idx as i32)
                .unwrap_or(0);
            next_toks.push(next);
        }
        let prompt_dur = prompt_start.elapsed();

        let gen_start = Instant::now();
        for _ in 0..steps {
            let logits_batch = batcher
                .step_batch(&mut seq_refs, &next_toks)
                .map_err(|e| e.to_string())?;
            for (i, logits) in logits_batch.iter().enumerate() {
                next_toks[i] = logits
                    .iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| a.total_cmp(b))
                    .map(|(idx, _)| idx as i32)
                    .unwrap_or(0);
            }
        }
        let gen_dur = gen_start.elapsed();

        if iter >= warmup {
            results.push(RunResult::from_stats(&Stats {
                prompt_tokens: batch_size * tokens.len(),
                tokens_generated: batch_size * steps,
                prompt_duration: prompt_dur,
                generation_duration: gen_dur,
                ..Stats::default()
            }));
        }
    }

    Ok(results)
}

fn bench_execute<M: GenModel, D: GenDecoder>(
    generator: &mut Generator<M, D>,
    tokens: &[i32],
    seed_len: Option<usize>,
    args: &BenchmarkArgs,
    after_warmup: impl FnOnce(),
) -> Result<(Vec<RunResult>, Option<ConversationMeta>), String> {
    if let Some(split) = seed_len {
        bench_conversation_runs(generator, tokens, split, args, after_warmup)
    } else {
        Ok((bench_runs(generator, tokens, args, after_warmup)?, None))
    }
}

/// Runs warm or cold conversation benchmarks: in warm mode, seeds `tokens[..seed_len]`
/// once, checkpoints mutable state, and rewinds back to `seed_len` before each run
/// so every warmup and measured run times only the next turn's delta prefill + decode.
fn bench_conversation_runs<M: GenModel, D: GenDecoder>(
    generator: &mut Generator<M, D>,
    tokens: &[i32],
    seed_len: usize,
    args: &BenchmarkArgs,
    after_warmup: impl FnOnce(),
) -> Result<(Vec<RunResult>, Option<ConversationMeta>), String> {
    if args.cold {
        let results = bench_runs(generator, tokens, args, after_warmup)?;
        return Ok((
            results,
            Some(ConversationMeta {
                seed_len,
                full_len: tokens.len(),
                seed_duration: None,
                cold: true,
            }),
        ));
    }

    generator.reset();
    let seed_start = Instant::now();
    let (_, seed_stats) = generator.run(&tokens[..seed_len], 0, None)?;
    if seed_stats.cancelled {
        return Err("benchmark: conversation seeding cancelled".to_string());
    }
    generator.checkpoint();
    let seed_duration = seed_start.elapsed();

    for i in 0..args.warmup {
        if i > 0 && !generator.rewind_to(seed_len) {
            return Err("benchmark: driver failed to rewind to conversation seed".to_string());
        }
        generator.run(tokens, args.steps, None)?;
    }
    if !generator.rewind_to(seed_len) {
        return Err("benchmark: driver failed to rewind to conversation seed".to_string());
    }
    after_warmup();

    let mut results = Vec::with_capacity(args.runs);
    for i in 0..args.runs {
        if i > 0 && !generator.rewind_to(seed_len) {
            return Err("benchmark: driver failed to rewind to conversation seed".to_string());
        }
        let (_, stats) = generator.run(tokens, args.steps, None)?;
        results.push(RunResult::from_stats(&stats));
    }
    Ok((
        results,
        Some(ConversationMeta {
            seed_len,
            full_len: tokens.len(),
            seed_duration: Some(seed_duration),
            cold: false,
        }),
    ))
}

/// Runs the warmups, then the measured runs. Each run resets first and
/// prefills the whole prompt: the generator would otherwise keep the prompt
/// in the cache from the run before and prefill one token.
fn bench_runs<M: GenModel, D: GenDecoder>(
    generator: &mut Generator<M, D>,
    tokens: &[i32],
    args: &BenchmarkArgs,
    after_warmup: impl FnOnce(),
) -> Result<Vec<RunResult>, String> {
    for _ in 0..args.warmup {
        generator.reset();
        generator.run(tokens, args.steps, None)?;
    }
    after_warmup();
    let mut results = Vec::with_capacity(args.runs);
    for _ in 0..args.runs {
        generator.reset();
        let (_, stats) = generator.run(tokens, args.steps, None)?;
        results.push(RunResult::from_stats(&stats));
    }
    Ok(results)
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use clap::Parser;
    use mantle_app::template::{Engine, RenderOptions, render};

    use super::*;
    use crate::benchmark_conv::roundtripped_tool_calls;

    fn sample(prompt_tps: f64, gen_tps: f64, total_tps: f64, ms: u64, tokens: usize) -> RunResult {
        RunResult {
            prompt_tps,
            gen_tps,
            total_tps,
            duration: Duration::from_millis(ms),
            prompt_duration: Duration::ZERO,
            prompt_tokens: 0,
            tokens,
            spec_rounds: 0,
            spec_drafted: 0,
            spec_accepted: 0,
        }
    }

    #[test]
    fn stats_split_prompt_and_generation() {
        let stats = Stats {
            prompt_tokens: 10,
            tokens_generated: 20,
            prompt_duration: Duration::from_millis(100),
            generation_duration: Duration::from_millis(400),
            cancelled: false,
            ..Stats::default()
        };
        let r = RunResult::from_stats(&stats);
        assert_eq!(r.prompt_tps, 100.0);
        assert_eq!(r.gen_tps, 50.0);
        assert_eq!(r.total_tps, 40.0);
        assert_eq!(r.duration, Duration::from_millis(500));
        assert_eq!(r.tokens, 20);
        let zero = RunResult::from_stats(&Stats::default());
        assert_eq!(
            (zero.prompt_tps, zero.gen_tps, zero.total_tps),
            (0.0, 0.0, 0.0)
        );
    }

    #[test]
    fn table_layout() {
        let rows = [
            sample(12.345, 67.891, 40.0, 1234, 128),
            sample(10.0, 60.0, 35.5, 2000, 64),
        ];
        let table = results_table(&rows);
        let lines: Vec<&str> = table.lines().collect();
        assert_eq!(lines[0], "=== Results ===");
        assert_eq!(
            lines[1],
            "Run        Prompt        Gen      Total   Duration   Tokens"
        );
        assert_eq!(
            lines[2].trim_end(),
            "---         tok/s      tok/s      tok/s                 tok"
        );
        // Rates and durations come from the same formatter as the footer.
        assert_eq!(
            lines[3],
            "1            12.3       67.9       40.0      1.23s      128"
        );
        assert_eq!(lines[5], "");
        assert_eq!(lines[6], "Avg          11.2       63.9       37.8");
    }

    /// A model that grants every rewind and counts the tokens it runs, so a
    /// run that skipped the reset would run one prompt token, not the prompt.
    struct Rewinds(std::rc::Rc<std::cell::Cell<usize>>);

    impl GenModel for Rewinds {
        fn forward_token(&mut self, _id: i32) -> Result<Vec<f32>, String> {
            self.0.set(self.0.get() + 1);
            Ok(vec![1.0, 0.0, 0.0, 0.0])
        }

        fn reset(&mut self) {}

        fn rewind(&mut self, _pos: usize) -> bool {
            true
        }
    }

    struct Silent;

    impl GenDecoder for Silent {
        fn decode(&self, _ids: &[i32]) -> Result<String, String> {
            Ok(String::new())
        }
    }

    #[test]
    fn every_run_prefills_the_whole_prompt() {
        let tokens = [1, 2, 3, 2, 1];
        let args = parse(&["--warmup", "1", "--runs", "3", "-n", "4"]);
        let generator = |ran| {
            Generator::new(
                Rewinds(ran),
                Sampler::new(SamplerConfig::default()),
                Silent,
                Vec::new(),
            )
        };

        let ran = std::rc::Rc::default();
        generator(std::rc::Rc::clone(&ran))
            .run(&tokens, args.steps, None)
            .expect("one run");
        let one_run = ran.get();

        let ran = std::rc::Rc::default();
        let mut bench_gen = generator(std::rc::Rc::clone(&ran));
        bench_runs(&mut bench_gen, &tokens, &args, || {}).expect("runs");
        assert_eq!(
            ran.get(),
            4 * one_run,
            "a warmup and three runs, each from a cold cache"
        );
    }

    fn parse(extra: &[&str]) -> BenchmarkArgs {
        let mut argv = vec!["mantle", "benchmark", "--model", "m.mcf"];
        argv.extend_from_slice(extra);
        match crate::Cli::try_parse_from(argv).expect("parse").command {
            Some(crate::Commands::Benchmark(args)) => args,
            other => panic!("expected benchmark, got {other:?}"),
        }
    }

    #[test]
    fn batches_require_cold_conversations_and_exact_step_counts() {
        for source in [
            ["--preset", "chat-2k"],
            ["--preset", "agent-2k"],
            ["--conversation", "chat.json"],
        ] {
            let mut args = parse(&source);
            args.mtp = false;
            args.mtp_steps = None;
            args.specache.specache = false;
            assert_eq!(args.batch_steps().unwrap(), None);
            args.batch = 2;
            assert!(args.batch_steps().unwrap_err().0.contains("--cold"));
            args.cold = true;
            assert_eq!(args.batch_steps().unwrap(), Some(128));
            args.mtp = true;
            assert!(args.batch_steps().unwrap_err().0.contains("--mtp"));
            args.mtp = false;
            args.specache.specache = true;
            assert!(args.batch_steps().unwrap_err().0.contains("--specache"));
            args.specache.specache = false;
            args.steps = 0;
            assert_eq!(args.batch_steps().unwrap(), Some(0), "prefill only");
            args.steps = -1;
            assert!(args.batch_steps().unwrap_err().0.contains("--steps"));
            args.batch = 0;
            assert!(args.batch_steps().unwrap_err().0.contains("--batch"));
        }
    }

    #[test]
    fn args_defaults() {
        let args = parse(&[]);
        assert_eq!(args.warmup, 1);
        assert_eq!(args.runs, 3);
        assert_eq!(args.steps, 128);
        assert_eq!(args.max_context, None);
        assert_eq!(
            effective_max_context(args.max_context, args.preset.as_deref()),
            4096
        );
        let chat4k_default = parse(&["--preset", "chat-4k"]);
        assert_eq!(
            effective_max_context(chat4k_default.max_context, chat4k_default.preset.as_deref()),
            8192
        );
        let chat4k_explicit = parse(&["--preset", "chat-4k", "--max-context", "4096"]);
        assert_eq!(chat4k_explicit.max_context, Some(4096));
        assert_eq!(
            effective_max_context(
                chat4k_explicit.max_context,
                chat4k_explicit.preset.as_deref()
            ),
            4096
        );
        assert_eq!(args.backend, "auto");
        assert_eq!(
            args.prompt,
            "Explain the theory of relativity in simple terms."
        );
        assert_eq!(parse(&["-p", "hi", "-n", "8"]).steps, 8);
        assert!(args.conversation.is_none());
        assert!(args.preset.is_none());
        assert!(!args.cold);

        let conv_args = parse(&["--preset", "chat-2k", "--cold"]);
        assert_eq!(conv_args.preset.as_deref(), Some("chat-2k"));
        assert!(conv_args.cold);
        assert_eq!(
            parse(&["--preset", "agent-2k"]).preset.as_deref(),
            Some("agent-2k")
        );

        let file_args = parse(&["--conversation", "chat.json"]);
        assert_eq!(
            file_args.conversation.as_deref(),
            Some(Path::new("chat.json"))
        );

        assert!(
            crate::Cli::try_parse_from([
                "mantle",
                "benchmark",
                "--model",
                "m.mcf",
                "--preset",
                "chat-2k",
                "--conversation",
                "chat.json",
            ])
            .is_err(),
            "--preset and --conversation must conflict"
        );
    }

    #[test]
    fn conversation_json_and_presets_validate() {
        use crate::benchmark_conv::parse_conversation_json;

        let arr = r#"[{"role":"user","content":"hi"},{"role":"assistant","content":"hello"},{"role":"user","content":"next"}]"#;
        assert_eq!(parse_conversation_json(arr).unwrap().len(), 3);

        let obj =
            r#"{"messages":[{"role":"system","content":"sys"},{"role":"user","content":"q"}]}"#;
        assert_eq!(parse_conversation_json(obj).unwrap().len(), 2);

        let single = r#"[{"role":"user","content":"only one"}]"#;
        assert!(parse_conversation_json(single).is_err());

        let ends_assistant =
            r#"[{"role":"user","content":"hi"},{"role":"assistant","content":"ok"}]"#;
        assert!(parse_conversation_json(ends_assistant).is_err());

        let p2 = preset_messages("chat-2k").unwrap();
        let p4 = preset_messages("chat-4k").unwrap();
        let agent = preset_messages("agent-2k").unwrap();
        assert!(p4.len() > p2.len());
        assert_eq!(p2.last().unwrap().role, "user");
        assert_eq!(p4.last().unwrap().role, "user");
        assert_eq!(agent.first().unwrap().role, "system");
        assert_eq!(agent.last().unwrap().role, "user");
        assert!(preset_tools("chat-2k").is_empty());
        assert!(preset_tools("chat-4k").is_empty());
        assert_eq!(
            preset_tools("agent-2k").len(),
            mantle_app::tools::ToolSet::read_only().names().len()
        );

        let mut call_ids = Vec::new();
        let mut result_ids = Vec::new();
        let mut assistant_tool_turns = 0;
        for (i, m) in agent.iter().enumerate() {
            match m.role.as_str() {
                "system" | "user" => assert!(m.tool_calls.is_empty(), "message {i}"),
                "assistant" => {
                    assert!(!m.tool_calls.is_empty(), "message {i} makes no calls");
                    if i + 1 < agent.len() {
                        assert_eq!(
                            agent[i + 1].role,
                            "tool",
                            "message {i} is not followed by tool results"
                        );
                    }
                    assistant_tool_turns += 1;
                }
                "tool" => {
                    assert!(
                        matches!(agent[i - 1].role.as_str(), "assistant" | "tool"),
                        "tool result {i} does not follow an assistant turn"
                    );
                    result_ids.push(m.tool_call_id.clone());
                }
                other => panic!("unexpected role {other:?}"),
            }
            for call in &m.tool_calls {
                assert!(
                    matches!(call.function.name.as_str(), "read" | "grep" | "find" | "ls"),
                    "unexpected tool {}",
                    call.function.name
                );
                assert!(call.function.arguments.is_some(), "no arguments");
                assert!(!call.id.is_empty());
                call_ids.push(call.id.clone());
            }
        }
        assert!((2..=4).contains(&assistant_tool_turns));
        assert_eq!(call_ids, result_ids, "every call has one matching result");
    }

    fn render_preset(name: &str, arch: &str) -> String {
        let messages = preset_messages(name).unwrap();
        let tools = preset_tools(name);
        let rendered = render(&RenderOptions {
            arch,
            engine: Engine::Ported,
            messages: &messages,
            tools: &tools,
            add_generation_prompt: true,
            ..RenderOptions::default()
        })
        .expect("render preset");
        assert!(rendered.matched, "no renderer matched {name}");
        rendered.output
    }

    #[test]
    fn agent_preset_renders_tool_calls_round_trip_and_matches_chat_2k_size() {
        let agent = preset_messages("agent-2k").unwrap();
        let tools = preset_tools("agent-2k");
        let declared: usize = agent.iter().map(|m| m.tool_calls.len()).sum();

        for arch in ["qwen3", "lfm2"] {
            let rendered = render_preset("agent-2k", arch);
            for tool in &tools {
                let name = tool
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(|v| v.as_str())
                    .expect("tool name");
                assert!(rendered.contains(name), "rendered prompt lacks tool {name}");
            }
            assert_eq!(
                roundtripped_tool_calls(&rendered, &agent),
                declared,
                "every preset tool call should round-trip through {arch}"
            );
            let mut wrong = agent.clone();
            wrong[2].tool_calls[0].function.name = "delete".to_string();
            assert!(
                roundtripped_tool_calls(&rendered, &wrong) < declared,
                "a changed call must not count as a round-trip through {arch}"
            );
        }

        let agent_prompt = render_preset("agent-2k", "qwen3");
        assert!(agent_prompt.contains("<tools>") && agent_prompt.contains("</tools>"));
        assert!(agent_prompt.contains("<tool_response>"));
        let chat2k = render_preset("chat-2k", "qwen3");
        let ratio = agent_prompt.chars().count() as f64 / chat2k.chars().count() as f64;
        assert!(
            (0.7..=1.4).contains(&ratio),
            "agent-2k is {:.2}x the size of chat-2k",
            ratio
        );
    }

    #[test]
    fn split_turn_boundary_finds_exact_prefix() {
        let full = vec![10, 11, 12, 13, 50, 51, 52, 99];
        let probe = vec![10, 11, 12, 13, 70, 71, 99];
        assert_eq!(split_turn_boundary(&full, &probe), 4);
        assert_eq!(split_turn_boundary(&full, &[99]), 0);
        assert_eq!(split_turn_boundary(&full, &full), full.len());
    }

    struct CheckpointingMock {
        pos: usize,
        resets: usize,
        checkpoints: Vec<usize>,
        ran: Vec<i32>,
    }

    impl CheckpointingMock {
        fn new() -> Self {
            Self {
                pos: 0,
                resets: 0,
                checkpoints: Vec::new(),
                ran: Vec::new(),
            }
        }
    }

    impl GenModel for CheckpointingMock {
        fn forward_token(&mut self, id: i32) -> Result<Vec<f32>, String> {
            self.pos += 1;
            self.ran.push(id);
            Ok(vec![1.0, 0.0, 0.0, 0.0])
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
            let idx = self.checkpoints.iter().rposition(|&c| c <= pos)?;
            let restored = self.checkpoints[idx];
            self.pos = restored;
            self.checkpoints.truncate(idx + 1);
            Some(restored)
        }
    }

    #[test]
    fn warm_conversation_runs_seed_once_and_prefill_only_turn_delta() {
        let tokens: Vec<i32> = (0..30).collect();
        let seed_len = 24usize;
        let args = parse(&["--warmup", "1", "--runs", "2", "-n", "3"]);
        let mut g = Generator::new(
            CheckpointingMock::new(),
            Sampler::new(SamplerConfig::default()),
            Silent,
            Vec::new(),
        );
        let (results, meta) =
            bench_conversation_runs(&mut g, &tokens, seed_len, &args, || {}).expect("warm bench");
        let meta = meta.expect("meta");
        assert!(!meta.cold);
        assert_eq!(meta.seed_len, 24);
        assert_eq!(g.model().resets, 1, "seeds from reset once");
        assert_eq!(results.len(), 2);
        for r in &results {
            assert_eq!(r.prompt_tokens, tokens.len() - seed_len);
        }
        // Seed (24) + 1 warmup (6 delta + 3 decode steps) + 2 runs * (6 delta + 3 decode steps) = 51.
        assert_eq!(g.model().ran.len(), 24 + 3 * (6 + 3));

        let cold_args = parse(&["--warmup", "1", "--runs", "2", "-n", "3", "--cold"]);
        let mut cold_g = Generator::new(
            CheckpointingMock::new(),
            Sampler::new(SamplerConfig::default()),
            Silent,
            Vec::new(),
        );
        let (cold_res, cold_meta) =
            bench_conversation_runs(&mut cold_g, &tokens, seed_len, &cold_args, || {})
                .expect("cold bench");
        assert!(cold_meta.unwrap().cold);
        for r in &cold_res {
            assert_eq!(r.prompt_tokens, tokens.len());
        }
    }

    #[test]
    fn vram_line_formats_with_and_without_host_experts() {
        let gib = 1024 * 1024 * 1024;
        let mib = 1024 * 1024;
        let resident = VramReport {
            used_bytes: 5 * gib,
            total_bytes: 12 * gib,
            weight_bytes: 4 * gib,
            kv_bytes: 256 * mib,
            scratch_bytes: 128 * mib,
            host_weight_bytes: 0,
            device_expert_layers: 0,
            host_expert_layers: 0,
            device_dense_ffn_layers: 0,
            host_dense_ffn_layers: 0,
        };
        assert_eq!(
            vram_line(&resident),
            "VRAM:   5GiB / 12GiB (weights 4GiB, KV 256MiB, scratch 128MiB)"
        );

        let all_device_moe = VramReport {
            device_expert_layers: 27,
            host_expert_layers: 0,
            ..resident
        };
        assert_eq!(
            vram_line(&all_device_moe),
            "VRAM:   5GiB / 12GiB (weights 4GiB, 27/27 MoE on device, KV 256MiB, scratch 128MiB)"
        );

        let split_moe = VramReport {
            host_weight_bytes: 4915 * mib,
            device_expert_layers: 16,
            host_expert_layers: 8,
            ..resident
        };
        assert_eq!(
            vram_line(&split_moe),
            "VRAM:   5GiB / 12GiB (weights 4GiB, 16/24 MoE on device, KV 256MiB, scratch 128MiB; host experts 4.8GiB (8/24 MoE))"
        );

        let host_routed = VramReport {
            host_weight_bytes: 19 * gib,
            device_expert_layers: 0,
            host_expert_layers: 24,
            ..resident
        };
        assert_eq!(
            vram_line(&host_routed),
            "VRAM:   5GiB / 12GiB (weights 4GiB, KV 256MiB, scratch 128MiB; host experts 19GiB (24/24 MoE))"
        );
    }

    #[test]
    fn vram_line_formats_hybrid_moe_and_dense_host_offload() {
        let gib = 1024 * 1024 * 1024;
        let mib = 1024 * 1024;
        let resident = VramReport {
            used_bytes: 5 * gib,
            total_bytes: 12 * gib,
            weight_bytes: 4 * gib,
            kv_bytes: 256 * mib,
            scratch_bytes: 128 * mib,
            host_weight_bytes: 0,
            device_expert_layers: 0,
            host_expert_layers: 0,
            device_dense_ffn_layers: 0,
            host_dense_ffn_layers: 0,
        };

        // Hybrid model (e.g. NemoChonk-Nano-95B): MoE experts and dense
        // FFNs both split across device and host.
        let hybrid = VramReport {
            host_weight_bytes: 4915 * mib,
            device_expert_layers: 16,
            host_expert_layers: 8,
            device_dense_ffn_layers: 1,
            host_dense_ffn_layers: 2,
            ..resident
        };
        assert_eq!(
            vram_line(&hybrid),
            "VRAM:   5GiB / 12GiB (weights 4GiB, 16/24 MoE on device, KV 256MiB, scratch 128MiB; host 4.8GiB (experts 8/24 MoE, FFN 2/3 layers))"
        );

        // All experts and all dense FFNs offloaded to host.
        let fully_offloaded = VramReport {
            host_weight_bytes: 19 * gib,
            device_expert_layers: 0,
            host_expert_layers: 24,
            device_dense_ffn_layers: 0,
            host_dense_ffn_layers: 3,
            ..resident
        };
        assert_eq!(
            vram_line(&fully_offloaded),
            "VRAM:   5GiB / 12GiB (weights 4GiB, KV 256MiB, scratch 128MiB; host 19GiB (experts 24/24 MoE, FFN 3/3 layers))"
        );

        // Dense FFNs offloaded while MoE stays on device: must not claim
        // "0/N MoE" on host.
        let dense_only_host = VramReport {
            host_weight_bytes: 2 * gib,
            device_expert_layers: 24,
            host_expert_layers: 0,
            device_dense_ffn_layers: 1,
            host_dense_ffn_layers: 2,
            ..resident
        };
        assert_eq!(
            vram_line(&dense_only_host),
            "VRAM:   5GiB / 12GiB (weights 4GiB, 24/24 MoE on device, KV 256MiB, scratch 128MiB; host FFN 2GiB (2/3 layers))"
        );
    }

    #[test]
    fn specache_line_formats_cpu_and_cuda_telemetry() {
        let zero = SpecacheTelemetry {
            proxy_steps: 0,
            lru_hits: 0,
            lru_total: 0,
            bytes_fetched_h2d: 0,
            host_kv_bytes_allocated: 0,
        };
        assert_eq!(
            specache_line(&zero),
            "SpeCache: proxy_steps=0, LRU hit 0.0% (0/0), H2D 0.00 MiB, host KV 0.00 MiB"
        );

        let cpu_stats = mantle_engine::specache::SpecacheStats {
            head_steps: 320,
            vram_cache_hits: 75,
            vram_cache_total: 100,
            ..Default::default()
        };
        let cpu = SpecacheTelemetry::from_cpu(&cpu_stats, 32 * 1_048_576);
        assert_eq!(
            specache_line(&cpu),
            "SpeCache: proxy_steps=320, LRU hit 75.0% (75/100), H2D 0.00 MiB, host KV 32.00 MiB"
        );

        #[cfg(feature = "cuda")]
        {
            let cuda_stats = mantle_cuda::DeviceSpecacheStats {
                proxy_steps: 1280,
                lru_hits: 842,
                lru_misses: 158,
                bytes_fetched_h2d: 13_107_200,
                host_kv_bytes_allocated: 67_108_864,
            };
            let cuda = SpecacheTelemetry::from_cuda(cuda_stats);
            assert_eq!(
                specache_line(&cuda),
                "SpeCache: proxy_steps=1280, LRU hit 84.2% (842/1000), H2D 12.50 MiB, host KV 64.00 MiB"
            );
        }
    }

    #[test]
    fn benchmark_rejects_mtp_steps_without_mtp_and_sigma_draft_model() {
        let mut args = parse(&["--mtp-steps", "4"]);
        args.mtp = false;
        args.mtp_steps = Some(4);
        let err = run(args).expect_err("--mtp-steps without --mtp must fail");
        assert!(err.to_string().contains("--mtp"), "{err}");

        let mut sigma_args = parse(&["--draft-model", "draft.mcf"]);
        sigma_args.mtp = false;
        sigma_args.mtp_steps = None;
        sigma_args.specache.specache = false;
        let err = run_sigma_benchmark(
            Path::new("sigma.mcf"),
            &sigma_args,
            0,
            4096,
            None,
            &[],
            None,
        )
        .expect_err("Sigma benchmark must reject --draft-model");
        assert!(err.to_string().contains("--draft-model"), "{err}");
    }
}
