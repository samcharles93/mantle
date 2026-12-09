//! `mantle benchmark`: generation speed over a fixed prompt.
//!
//! Loads the model once, runs `--warmup` discarded generations, then `--runs`
//! measured ones. The prompt is one user turn through the chat template.
//! Sampling uses the model's `generation_config.json` and seed 42. The output
//! is not printed, and timings exclude terminal output.
//!
//! The memory lines report process RSS from `/proc/self/status` and, on the
//! CUDA backend, device VRAM usage from `cudaMemGetInfo`.

use std::time::{Duration, Instant};

use clap::Args;
use mantle_decoding::gen_config::build_stop_tokens;
use mantle_decoding::sampler::{Sampler, SamplerConfig};
use mantle_engine::generate::Stats;
use mantle_engine::generate::{Decoder as GenDecoder, Generator, Model as GenModel};
use mantle_engine::inkling_mtp::InklingMtpModel;
use mantle_engine::loader::LoadOptions;
use mantle_engine::runner::Runner;
use mantle_tokenizer::from_mcf::TokenizerPaths;

use crate::turn::ProfileReport;
use crate::{BackendRequest, Engine, TokenizerDecoder, prepare_model, render_prompt};

/// Fixed seed, so runs compare.
const SEED: i64 = 42;

/// Arguments for `mantle benchmark`.
#[derive(Args, Debug)]
#[command(group(clap::ArgGroup::new("model-arg").args(["model_pos", "model"]).required(true)))]
pub struct BenchmarkArgs {
    /// A model name from `mantle ls`, the start of one, or an .mcf path
    #[arg(index = 1, value_name = "MODEL")]
    pub model_pos: Option<std::path::PathBuf>,

    /// A model name from `mantle ls`, the start of one, or an .mcf path
    #[arg(short = 'm', long = "model")]
    pub model: Option<std::path::PathBuf>,

    /// Directory of .mcf models
    #[arg(long = "models-path", alias = "path", env = "MANTLE_MODELS_DIR")]
    pub models_path: Option<String>,

    /// Maximum context; 0 uses the model maximum
    #[arg(
        short = 'c',
        long = "max-context",
        visible_aliases = ["max-ctx", "ctx"],
        env = "MANTLE_MAX_CONTEXT",
        default_value_t = 4096
    )]
    pub max_context: usize,

    /// Loop count for a looped model; defaults to the model's value
    #[arg(long = "loops")]
    pub loops: Option<usize>,

    /// Execution backend. `auto` uses CUDA when possible, otherwise the CPU
    #[arg(long = "backend", env = "MANTLE_BACKEND", default_value = "auto", value_parser = ["auto", "cpu", "cuda"])]
    pub backend: String,

    /// KV cache precision; CUDA treats f32 as f16
    #[arg(long = "cache-type", default_value = "f32", value_parser = ["f32", "f16", "q8"])]
    pub cache_type: String,

    /// Prompt text for benchmarking
    #[arg(index = 2, value_name = "PROMPT")]
    pub prompt_pos: Option<String>,

    /// Prompt text for benchmarking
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

    /// After the runs, print a table of where the GPU time went, by operation
    #[arg(long)]
    pub profile: bool,

    /// Enable integrated Multi-Token Prediction (MTP) speculative decoding
    #[arg(long = "mtp", env = "MANTLE_MTP")]
    pub mtp: bool,

    /// MTP draft tokens per round; unset uses the model's mtp_config block_size
    #[arg(long = "mtp-steps", env = "MANTLE_MTP_STEPS")]
    pub mtp_steps: Option<usize>,
}

/// One measured run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RunResult {
    pub prompt_tps: f64,
    pub gen_tps: f64,
    pub total_tps: f64,
    /// Prompt plus generation time.
    pub duration: Duration,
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
            tokens: stats.tokens_generated,
            spec_rounds: stats.spec_rounds,
            spec_drafted: stats.spec_drafted,
            spec_accepted: stats.spec_accepted,
        }
    }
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
fn resident_mib() -> Option<f64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|l| l.starts_with("VmRSS:"))?;
    let kib: f64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kib / 1024.0)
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
}

fn vram_line(vram: &VramReport) -> String {
    let bytes = |n: usize| crate::human::bytes(n as u64);
    let total_moe = vram.device_expert_layers + vram.host_expert_layers;
    let device_moe = if vram.device_expert_layers > 0 {
        format!(", {}/{total_moe} MoE on device", vram.device_expert_layers)
    } else {
        String::new()
    };
    let host = if vram.host_weight_bytes > 0 || vram.host_expert_layers > 0 {
        if total_moe > 0 {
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

/// Runs `mantle benchmark`.
pub fn run(mut args: BenchmarkArgs) -> Result<(), Box<dyn std::error::Error>> {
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
    let cache_type = crate::kv_dtype(&args.cache_type);
    let load_opts = LoadOptions {
        build_quant_cache: true,
        cache_q8: false,
        cache_type,
        load_mtp: args.mtp,
        ..LoadOptions::default()
    };
    let tokenizer_paths = TokenizerPaths::default();
    let load_start = Instant::now();
    let prepared = prepare_model(
        BackendRequest {
            model: &model,
            tokenizer_paths: &tokenizer_paths,
            backend: &args.backend,
            max_context: Some(args.max_context),
            loops: args.loops,
            cpu_only: None,
            profile: args.profile,
            mtp: args.mtp,
            mtp_steps: args.mtp_steps,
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
    // Fixed prompt and sampling, and the model's default effort, so runs
    // compare.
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
    if args.mtp {
        match args.mtp_steps {
            Some(steps) => println!("MTP:      enabled (steps={steps})"),
            None => println!("MTP:      enabled"),
        }
    }
    println!();

    let decoder = TokenizerDecoder(&tokenizer);
    // Without the `cuda` feature this match has a single arm.
    #[allow(clippy::infallible_destructuring_match)]
    let (results, rss_mib, vram, profile): (_, _, Option<VramReport>, Option<ProfileReport>) =
        match engine {
            Engine::Cpu(instance) => {
                let passes = args
                    .loops
                    .unwrap_or_else(|| instance.config.loop_passes_max.max(1));
                let results = if args.mtp {
                    let model = InklingMtpModel::new(*instance, passes, args.mtp_steps)?;
                    let mut generator = Generator::new(model, sampler, decoder, stop);
                    bench_runs(&mut generator, &tokens, &args, || {})?
                } else {
                    let model = Runner::load_with_passes(*instance, passes)?;
                    let mut generator = Generator::new(model, sampler, decoder, stop);
                    bench_runs(&mut generator, &tokens, &args, || {})?
                };
                let rss_mib = resident_mib();
                (results, rss_mib, None, None)
            }
            #[cfg(feature = "cuda")]
            Engine::Cuda(device) => {
                let handle = device.profile_handle();
                let mut generator = Generator::new(*device, sampler, decoder, stop);
                // The warm-up passes are not part of the table.
                let results = bench_runs(&mut generator, &tokens, &args, || {
                    if let Some(handle) = &handle {
                        handle.reset();
                    }
                })?;
                let rss_mib = resident_mib();
                let dev = generator.model();
                let residency = dev.residency();
                let vram = dev
                    .vram_usage()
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
                    });
                let report =
                    handle.map(|handle| Box::new(move || handle.report()) as ProfileReport);
                (results, rss_mib, vram, report)
            }
        };
    print_report(&results, rss_mib, vram.as_ref());
    if args.profile {
        println!();
        match &profile {
            Some(report) => println!("{}", report()),
            None => crate::style::notice("--profile has a table only on the CUDA backend"),
        }
    }
    Ok(())
}

fn print_report(results: &[RunResult], rss_mib: Option<f64>, vram: Option<&VramReport>) {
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
    if rss_mib.is_some() || vram.is_some() {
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
    use clap::Parser;

    use super::*;

    fn sample(prompt_tps: f64, gen_tps: f64, total_tps: f64, ms: u64, tokens: usize) -> RunResult {
        RunResult {
            prompt_tps,
            gen_tps,
            total_tps,
            duration: Duration::from_millis(ms),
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
    fn args_defaults() {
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
}
