//! `mantle benchmark`, ported from Go's `cmd/mantle/benchmark.go`.
//!
//! Loads the model once, runs `--warmup` discarded generations, then `--runs`
//! measured ones over the same prompt. The chat template is applied and the
//! messages are a single user turn, as in Go; sampling follows the model's
//! `generation_config.json` with Go's seed (42), and the generated text is
//! never printed. Timings are the generator's own, so terminal output is not
//! part of them.
//!
//! Deviations from Go, both cosmetic: the memory line reports process RSS from
//! `/proc/self/status` (Go prints its runtime's alloc/sys and there is no
//! equivalent), and the `GOMAXPROCS` line is replaced by the CPU count alone.

use std::time::{Duration, Instant};

use clap::Args;
use mantle_decoding::gen_config::build_stop_tokens;
use mantle_decoding::sampler::{Sampler, SamplerConfig};
use mantle_engine::generate::Stats;
use mantle_engine::generate::{Decoder as GenDecoder, Generator, Model as GenModel};
use mantle_engine::kv::KvDtype;
use mantle_engine::loader::LoadOptions;
use mantle_engine::runner::Runner;
use mantle_tokenizer::from_mcf::TokenizerPaths;

use crate::{BackendRequest, Engine, TokenizerDecoder, prepare_model, render_prompt};

/// Go's fixed benchmark seed.
const SEED: i64 = 42;

/// Arguments for `mantle benchmark`, mirroring the Go flag set.
#[derive(Args, Debug)]
pub struct BenchmarkArgs {
    /// Path to the .mcf model
    #[arg(index = 1, value_name = "MODEL")]
    pub model_pos: Option<std::path::PathBuf>,

    /// Path to the .mcf model (same argument as the positional)
    #[arg(short = 'm', long = "model")]
    pub model: Option<std::path::PathBuf>,

    /// Maximum context; 0 uses the model maximum
    #[arg(
        short = 'c',
        long = "max-context",
        visible_aliases = ["max-ctx", "ctx"],
        env = "MANTLE_MAX_CONTEXT",
        default_value_t = 4096
    )]
    pub max_context: usize,

    /// Loop passes for a looped model; defaults to the checkpoint's count
    #[arg(long = "loops")]
    pub loops: Option<usize>,

    /// Execution backend; `auto` takes CUDA when built in and the model fits;
    /// `cuda` falls back to CPU for unsupported architectures
    #[arg(long = "backend", env = "MANTLE_BACKEND", default_value = "auto", value_parser = ["auto", "cpu", "cuda"])]
    pub backend: String,

    /// KV cache type (`f32`, `f16`, or `q8` on CPU; `f16` for `f32`/`f16` or `q8` on CUDA)
    #[arg(long = "cache-type", default_value = "f32", value_parser = ["f32", "f16", "q8"])]
    pub cache_type: String,

    /// Prompt text for benchmarking
    #[arg(index = 2, value_name = "PROMPT")]
    pub prompt_pos: Option<String>,

    /// Prompt text for benchmarking (same argument as the positional)
    #[arg(
        short = 'p',
        long,
        default_value = "Explain the theory of relativity in simple terms."
    )]
    pub prompt: String,

    /// Number of tokens to generate per run
    #[arg(
        short = 'n',
        long = "steps",
        default_value_t = 128,
        allow_hyphen_values = true
    )]
    pub steps: i64,

    /// Number of warmup runs
    #[arg(long, default_value_t = 1)]
    pub warmup: usize,

    /// Number of benchmark runs
    #[arg(long, default_value_t = 3)]
    pub runs: usize,
}

/// One measured run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RunResult {
    pub prompt_tps: f64,
    pub gen_tps: f64,
    pub total_tps: f64,
    /// Prompt plus generation time; the wall clock without printing.
    pub duration: Duration,
    pub tokens: usize,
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
            tokens: stats.tokens_generated,
        }
    }
}

/// The results table and its average row, formatted like Go's.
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
fn resident_mib() -> Option<f64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|l| l.starts_with("VmRSS:"))?;
    let kib: f64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kib / 1024.0)
}

/// Entry point used by the binary.
pub fn run(mut args: BenchmarkArgs) -> Result<(), Box<dyn std::error::Error>> {
    args.prompt = args
        .prompt_pos
        .take()
        .unwrap_or_else(|| std::mem::take(&mut args.prompt));
    let model = crate::either(
        "benchmark",
        args.model_pos.take(),
        args.model.take(),
        "model",
    )?
    .ok_or("benchmark: missing the model path (positionally, or with --model)")?;
    let stat = std::fs::metadata(&model)
        .map_err(|e| format!("benchmark: stat model path {:?}: {e}", model.display()))?;
    let is_mcf = model
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("mcf"));
    if stat.is_dir() || !is_mcf {
        return Err("benchmark only supports .mcf files".into());
    }
    let cache_type = match args.cache_type.as_str() {
        "f16" => KvDtype::F16,
        "q8" => KvDtype::Q8,
        _ => KvDtype::F32,
    };
    let load_opts = LoadOptions {
        build_quant_cache: true,
        cache_q8: false,
        cache_type,
        ..LoadOptions::default()
    };
    let tokenizer_paths = TokenizerPaths::default();
    let load_start = Instant::now();
    let prepared = prepare_model(
        BackendRequest {
            model: &model,
            tokenizer_paths: &tokenizer_paths,
            backend: &args.backend,
            max_context: args.max_context,
            cpu_only: None,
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
    // The benchmark holds its prompt and sampling fixed so runs compare; effort
    // is the model's default here.
    let prompt_text = render_prompt(
        None,
        &args.prompt,
        &tokenizer,
        &tok_cfg,
        &hf_cfg,
        &arch,
        None,
        &mantle_engine::multimodal::MediaInput::default(),
        None,
        false,
    )?
    .text;
    let tokens: Vec<i32> = tokenizer
        .encode(&prompt_text)?
        .iter()
        .map(|&id| id as i32)
        .collect();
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
    println!("=== Mantle Benchmark ===");
    println!("Model:    {} ({size})", model.display());
    println!("Backend:  {}", args.backend);
    println!("CPUs:     {cpus}");
    println!(
        "Load:     {}",
        crate::human::duration(load_time.as_secs_f64())
    );
    println!("Steps:    {} tokens", args.steps);
    println!("Warmup:   {} runs", args.warmup);
    println!("Runs:     {}", args.runs);
    println!();

    let decoder = TokenizerDecoder(&tokenizer);
    // A single arm without the `cuda` feature; the match is the cfg seam.
    #[allow(clippy::infallible_destructuring_match)]
    let results = match engine {
        Engine::Cpu(instance) => {
            let passes = args
                .loops
                .unwrap_or_else(|| instance.config.loop_passes_max.max(1));
            let model = Runner::load_with_passes(*instance, passes)?;
            let generator = Generator::new(model, sampler, decoder, stop);
            bench_runs(generator, &tokens, &args)?
        }
        #[cfg(feature = "cuda")]
        Engine::Cuda(device) => {
            let generator = Generator::new(*device, sampler, decoder, stop);
            bench_runs(generator, &tokens, &args)?
        }
    };
    print_report(&results);
    Ok(())
}

fn print_report(results: &[RunResult]) {
    print!("{}", results_table(results));
    if let Some(mib) = resident_mib() {
        println!(
            "\nMemory: {} RSS",
            crate::human::bytes((mib * 1048576.0) as u64)
        );
    }
}

/// Warmup, then the measured runs. Each run re-prefills the same prompt: the
/// generator resets when the input does not continue its previous context.
fn bench_runs<M: GenModel, D: GenDecoder>(
    mut generator: Generator<M, D>,
    tokens: &[i32],
    args: &BenchmarkArgs,
) -> Result<Vec<RunResult>, String> {
    for _ in 0..args.warmup {
        generator.run(tokens, args.steps, None)?;
    }
    let mut results = Vec::with_capacity(args.runs);
    for _ in 0..args.runs {
        let (_, stats) = generator.run(tokens, args.steps, None)?;
        results.push(RunResult::from_stats(&stats));
    }
    Ok(results)
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::*;

    fn sample(prompt_tps: f64, gen_tps: f64, total_tps: f64, ms: u64, tokens: usize) -> RunResult {
        RunResult {
            prompt_tps,
            gen_tps,
            total_tps,
            duration: Duration::from_millis(ms),
            tokens,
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
    fn table_matches_the_go_layout() {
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

    fn parse(extra: &[&str]) -> BenchmarkArgs {
        let mut argv = vec!["mantle", "benchmark", "--model", "m.mcf"];
        argv.extend_from_slice(extra);
        match crate::Cli::try_parse_from(argv).expect("parse").command {
            crate::Commands::Benchmark(args) => args,
            other => panic!("expected benchmark, got {other:?}"),
        }
    }

    #[test]
    fn args_default_like_go() {
        let args = parse(&[]);
        assert_eq!(args.warmup, 1);
        assert_eq!(args.runs, 3);
        assert_eq!(args.steps, 128);
        assert_eq!(args.max_context, 4096);
        assert_eq!(args.backend, "auto");
        assert_eq!(
            args.prompt,
            "Explain the theory of relativity in simple terms."
        );
        assert_eq!(parse(&["-p", "hi", "-n", "8"]).steps, 8);
    }
}
