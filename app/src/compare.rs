//! `mantle compare`: how far a model's next-token predictions are from a
//! reference model's over the same text.
//!
//! Reports KL divergence at every position, top-1 agreement and both
//! perplexities. Both models read the reference tokenizer's tokens one at a
//! time.

use std::fs;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use clap::Args;
use mantle_engine::generate::Model as GenModel;
use mantle_engine::kv::KvDtype;
use mantle_engine::loader::LoadOptions;
use mantle_engine::runner::Runner;
use mantle_tokenizer::Tokenizer;
use mantle_tokenizer::from_mcf::TokenizerPaths;
#[cfg(test)]
use mcf::File as McfFile;
use mcf::{ContainerSet, SectionType, TensorIndex, file_sha256, sha256_hex};

use crate::staged::StagedOutput;
use crate::text::encode;
use crate::{BackendRequest, Engine, prepare_model};

/// Arguments for `mantle compare`.
#[derive(Args, Debug)]
pub struct CompareArgs {
    /// Reference .mcf file
    #[arg(index = 1, value_name = "REF")]
    pub reference_pos: Option<PathBuf>,

    /// Reference .mcf file
    #[arg(long = "ref")]
    pub reference: Option<PathBuf>,

    /// Models to compare with the reference
    #[arg(index = 3, value_name = "MODEL", num_args = 0..)]
    pub model_pos: Vec<PathBuf>,

    /// Models to compare with the reference
    #[arg(short = 'm', long = "model", num_args = 1..)]
    pub model: Vec<PathBuf>,

    /// Text file to evaluate on
    #[arg(index = 2, value_name = "TEXT_FILE")]
    pub text_file_pos: Option<PathBuf>,

    /// Text file to evaluate on
    #[arg(long = "text-file")]
    pub text_file: Option<PathBuf>,

    /// Built-in corpus preset (mixed, code, agent, prose) instead of --text-file
    #[arg(long = "corpus", value_name = "PRESET")]
    pub corpus: Option<String>,

    /// Evaluate at most this many tokens of the text (or scored target positions + 1 for --corpus)
    #[arg(long = "max-tokens", default_value_t = 512)]
    pub max_tokens: i64,

    /// Score prompt and template header tokens alongside assistant responses on --corpus presets
    #[arg(long = "score-all-positions")]
    pub score_all_positions: bool,

    /// Backend for both models (auto uses CUDA when built with CUDA)
    #[arg(long = "backend", default_value = "auto", value_parser = ["auto", "cpu", "cuda", "vulkan"])]
    pub backend: String,

    /// Candidate KV cache dtype (reference always uses default exact KV)
    #[arg(long = "cache-type", visible_alias = "ct", value_name = "TYPE", value_parser = ["f32", "f16", "q8", "fp4"])]
    pub cache_type: Option<String>,

    #[command(flatten)]
    pub specache: crate::SpecacheArgs,

    /// Embed a quality.v1 receipt into each candidate .mcf container's AuxData section
    #[arg(long = "record")]
    pub record: bool,

    /// Adaptive per-token loop early-exit rule applied to candidate model(s), e.g. `msg-gate:0.15,0.15`
    #[arg(long = "loop-exit", value_name = "RULE")]
    pub loop_exit: Option<String>,

    /// KV handling policy for skipped loop visits: `masked` or `unmasked`
    #[arg(
        long = "loop-kv-policy",
        value_name = "POLICY",
        default_value = "masked"
    )]
    pub loop_kv_policy: String,

    /// Cache the reference results in this directory
    #[arg(long = "ref-cache")]
    pub ref_cache: Option<PathBuf>,

    /// Print one JSON line per model (default with more than one model)
    #[arg(long = "jsonl")]
    pub jsonl: bool,

    /// Also write the result as JSON to this path
    #[arg(long = "json")]
    pub json: Option<PathBuf>,

    /// Write the reference and model NLL at every position to this path, one
    /// JSON object per line
    #[arg(long = "positions")]
    pub positions: Option<PathBuf>,

    /// Override the tokenizer.json path
    #[arg(long = "tokenizer-json")]
    pub tokenizer_json: Option<PathBuf>,

    /// Override the tiktoken.model rank file path
    #[arg(long = "tiktoken-model")]
    pub tiktoken_model: Option<PathBuf>,

    /// Override the tekken.json file path
    #[arg(long = "tekken-json")]
    pub tekken_json: Option<PathBuf>,

    /// Override the tokenizer_config.json path
    #[arg(long = "tokenizer-config")]
    pub tokenizer_config: Option<PathBuf>,

    /// Decoder mode (Sigma only; compare currently supports `diffusion`)
    #[arg(long = "mode", default_value = "diffusion", value_name = "MODE")]
    pub mode: String,

    /// Sampler (denoising) steps per diffusion block (Sigma only)
    #[arg(long = "denoise-steps", visible_aliases = ["sampler-steps"], value_name = "N")]
    pub denoise_steps: Option<usize>,

    /// Tokens decoded per diffusion block (Sigma only)
    #[arg(long = "block-length", value_name = "N")]
    pub block_length: Option<usize>,

    /// Diffusion transition: `ddpm`, `ddim` or `fresh_x0` (Sigma only)
    #[arg(long = "sampler", value_name = "SAMPLER")]
    pub sampler: Option<String>,

    /// Gamma grid: `log_snr` or `edm_sigma` (Sigma only)
    #[arg(long = "time-schedule", value_name = "GRID")]
    pub time_schedule: Option<String>,

    /// Classifier-free guidance weight; 1 disables the second pass (Sigma only)
    #[arg(long = "cfg", value_name = "W")]
    pub cfg: Option<f64>,

    /// Score temperature: divides epsilon; 1 is off (Sigma only)
    #[arg(long = "score-temp", value_name = "T")]
    pub score_temp: Option<f64>,

    /// Final readout of a diffusion block: `argmax` or `softmax` (Sigma only)
    #[arg(long = "last-step", value_name = "READOUT")]
    pub last_step: Option<String>,

    /// Gamma endpoints: `checkpoint` or `legacy` (-3, 6) (Sigma only)
    #[arg(long = "gamma-bounds", value_name = "BOUNDS")]
    pub gamma_bounds: Option<String>,

    /// Noise seed for diffusion sampling (Sigma only; default 0)
    #[arg(long, value_name = "SEED")]
    pub seed: Option<u64>,
}

/// Minimum gap between periodic progress lines while scoring.
const PROGRESS_INTERVAL: Duration = Duration::from_secs(10);

/// Prints scoring progress every [`PROGRESS_INTERVAL`] and at the last position.
struct Progress {
    phase: &'static str,
    total: usize,
    started: Instant,
    last: Option<Instant>,
}

impl Progress {
    fn new(phase: &'static str, total: usize) -> Self {
        Self {
            phase,
            total,
            started: Instant::now(),
            last: None,
        }
    }

    fn advance(&mut self, done: usize) {
        let due = done == self.total
            || self
                .last
                .is_none_or(|last| last.elapsed() >= PROGRESS_INTERVAL);
        if !due {
            return;
        }
        eprintln!(
            "compare: scoring {} {done}/{} positions in {:.1}s",
            self.phase,
            self.total,
            self.started.elapsed().as_secs_f64()
        );
        self.last = Some(Instant::now());
    }
}

/// Prints elapsed time every [`PROGRESS_INTERVAL`] while a model loads, so a
/// large reference does not look stuck.
struct LoadTicker {
    stop: Option<mpsc::Sender<()>>,
    handle: Option<thread::JoinHandle<()>>,
}

impl LoadTicker {
    fn start(label: String) -> Self {
        let (stop, wake) = mpsc::channel::<()>();
        let started = Instant::now();
        let handle = thread::spawn(move || {
            while let Err(mpsc::RecvTimeoutError::Timeout) = wake.recv_timeout(PROGRESS_INTERVAL) {
                eprintln!(
                    "compare: {label} {:.1}s elapsed",
                    started.elapsed().as_secs_f64()
                );
            }
        });
        Self {
            stop: Some(stop),
            handle: Some(handle),
        }
    }
}

impl Drop for LoadTicker {
    fn drop(&mut self) {
        if let Some(stop) = self.stop.take() {
            let _ = stop.send(());
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// Summary of the per-position divergence from the reference.
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize)]
pub struct CompareStats {
    pub positions: usize,
    pub mean_kl: f64,
    pub median_kl: f64,
    pub p99_kl: f64,
    pub max_kl: f64,
    pub top1_agree: f64,
    pub ref_ppl: f64,
    pub model_ppl: f64,
}

/// A reference model's log-probabilities after one prefix, with its argmax.
pub(crate) struct PositionLogProbs {
    log_probs: Vec<f32>,
    argmax: usize,
}

/// Runs `mantle compare`.
pub fn run(mut args: CompareArgs) -> Result<(), Box<dyn std::error::Error>> {
    if args.corpus.is_some() {
        if args.text_file.is_some() {
            return Err("compare: --corpus and --text-file are mutually exclusive".into());
        }
        if let Some(path) = args.text_file_pos.take() {
            args.model_pos.insert(0, path);
        }
    }
    let mut free = crate::Positionals::new(
        "compare",
        args.reference_pos
            .take()
            .into_iter()
            .chain(args.text_file_pos.take())
            .chain(std::mem::take(&mut args.model_pos)),
    );
    let reference = free.require(args.reference.take(), "REF", "--ref")?;
    let text_file = if args.corpus.is_some() {
        None
    } else {
        Some(free.require(args.text_file.take(), "TEXT_FILE", "--text-file")?)
    };
    args.model.extend(free.rest());
    if args.model.is_empty() {
        return Err("compare: missing MODEL (or --model)".into());
    }
    let tokenizer_paths = TokenizerPaths {
        tokenizer_json: args.tokenizer_json.clone(),
        tokenizer_config: args.tokenizer_config.clone(),
        tiktoken_model: args.tiktoken_model.clone(),
        tekken_json: args.tekken_json.clone(),
    };
    let eval_source = match &text_file {
        Some(text_file) => {
            let text = std::fs::read_to_string(text_file)
                .map_err(|e| format!("compare: {}: {e}", text_file.display()))?;
            EvalSource::Text(text)
        }
        None => {
            let raw = args.corpus.as_deref().unwrap_or("mixed");
            let preset =
                crate::corpus::CorpusPreset::parse(raw).map_err(|e| format!("compare: {e}"))?;
            EvalSource::Corpus(preset)
        }
    };

    if mantle_engine::loader::open_container(&reference)
        .is_ok_and(|info| info.spec.name == "nemotron_labs_sigma")
    {
        let sigma_text = match &eval_source {
            EvalSource::Text(text) => text.clone(),
            EvalSource::Corpus(preset) => {
                crate::corpus::sigma_prompt_for_path(&reference, &tokenizer_paths, *preset)?
            }
        };
        return run_sigma_compare(&args, &reference, &sigma_text);
    }

    if args.max_tokens < 2 {
        return Err("compare: --max-tokens must be at least 2".into());
    }
    let max_tokens = usize::try_from(args.max_tokens)
        .ok()
        .filter(|&n| n < usize::MAX)
        .ok_or("compare: --max-tokens is too large")?;
    if args.positions.is_some() && args.model.len() > 1 {
        return Err("compare: --positions needs a single addressable model".into());
    }

    let cache_tag = match &eval_source {
        EvalSource::Text(text) => format!("text:{}", sha256_hex(text.as_bytes())),
        EvalSource::Corpus(preset) => {
            format!("corpus-v2:{preset:?}:all={}", args.score_all_positions)
        }
    };

    let started = Instant::now();
    let cache_path = match &args.ref_cache {
        Some(dir) => Some(ref_cache_path(
            dir,
            &reference,
            &cache_tag,
            max_tokens,
            &args.backend,
            &tokenizer_paths,
        )?),
        None => None,
    };

    let reference_path = reference.clone();
    let loop_exit = crate::parse_loop_exit_args(args.loop_exit.as_deref(), &args.loop_kv_policy)?;
    let candidate_opts = CandidateLoadOpts {
        cache_type: args.cache_type.as_deref(),
        specache: args.specache.options(),
    };
    let (windows, reference) = if let Some(path) = cache_path.as_ref().filter(|p| p.exists()) {
        eprintln!("compare: loading cached reference {}", path.display());
        read_ref_cache(path, max_tokens)?
    } else {
        let prebuilt_corpus = match &eval_source {
            EvalSource::Text(_) => None,
            EvalSource::Corpus(preset) => Some(crate::corpus::compare_windows_for_path(
                &reference,
                &tokenizer_paths,
                *preset,
                max_tokens,
                args.score_all_positions,
            )?),
        };
        let ref_max_ctx = match &prebuilt_corpus {
            Some(wins) => wins.iter().map(|w| w.tokens.len()).max().unwrap_or(2) + 1,
            None => max_tokens + 1,
        };
        eprintln!("compare: loading reference {}", reference.display());
        let load_started = Instant::now();
        let (mut reference_model, reference_tokenizer) = {
            let _ticker = LoadTicker::start("loading reference".to_string());
            load(
                &reference,
                &args.backend,
                ref_max_ctx,
                &tokenizer_paths,
                None,
            )?
        };
        eprintln!(
            "compare: loaded reference in {:.2}s",
            load_started.elapsed().as_secs_f64()
        );
        let windows = match (&eval_source, prebuilt_corpus) {
            (_, Some(wins)) => wins,
            (EvalSource::Text(text), None) => {
                let mut tokens = encode(&reference_tokenizer, text)?;
                if tokens.len() > max_tokens {
                    tokens.truncate(max_tokens);
                }
                if tokens.len() < 2 {
                    return Err("compare: text has fewer than two tokens".into());
                }
                vec![crate::corpus::CorpusWindow::from_plain_tokens(tokens)]
            }
            (EvalSource::Corpus(_), None) => unreachable!(),
        };
        if windows
            .iter()
            .map(crate::corpus::CorpusWindow::scored_positions)
            .sum::<usize>()
            == 0
        {
            return Err("compare: text has fewer than two tokens".into());
        }
        let reference =
            score_reference_masked(reference_model.as_mut(), &windows, Some("reference"))?;
        drop(reference_model);
        drop(reference_tokenizer);
        if let Some(path) = &cache_path {
            write_ref_cache(path, &windows, &reference)?;
            eprintln!("compare: saved reference cache to {}", path.display());
        }
        (windows, reference)
    };

    let cand_max_ctx = windows.iter().map(|w| w.tokens.len()).max().unwrap_or(2) + 1;
    let batch_mode = args.jsonl || args.model.len() > 1;
    let mut batch_rows = Vec::with_capacity(args.model.len());

    for model_path in &args.model {
        let model_started = Instant::now();
        eprintln!(
            "compare: loading model {}, {} positions",
            model_path.display(),
            reference.len()
        );
        let load_started = Instant::now();
        let (mut model, tokenizer) = {
            let _ticker = LoadTicker::start(format!("loading model {}", model_path.display()));
            load_with_opts(
                model_path,
                &args.backend,
                cand_max_ctx,
                &tokenizer_paths,
                loop_exit,
                candidate_opts,
            )?
        };
        eprintln!(
            "compare: loaded model in {:.2}s",
            load_started.elapsed().as_secs_f64()
        );
        let comparable = match &eval_source {
            EvalSource::Text(text) => {
                let ref_tokens = &windows[0].tokens;
                let own = encode(&tokenizer, text)?;
                own.len() >= ref_tokens.len() && own[..ref_tokens.len()] == ref_tokens[..]
            }
            EvalSource::Corpus(preset) => crate::corpus::candidate_windows_match_reference(
                &reference_path,
                &tokenizer_paths,
                &tokenizer,
                *preset,
                max_tokens,
                args.score_all_positions,
                &windows,
            )?,
        };
        if !comparable {
            return Err(format!(
                "compare: {}: tokenizers disagree on the text; models are not comparable",
                model_path.display()
            )
            .into());
        }
        let keep_rows = args.positions.is_some();
        let (stats, positions) = score_candidate_masked(
            model.as_mut(),
            &windows,
            &reference,
            keep_rows,
            Some("candidate"),
        )?;
        let adaptive_summary = model.adaptive_loop_summary();
        drop(model);
        drop(tokenizer);
        eprintln!(
            "compare: scored {} positions in {:.2}s",
            stats.positions,
            model_started.elapsed().as_secs_f64()
        );
        if let Some(summary) = adaptive_summary {
            eprintln!("compare: adaptive loop {summary}");
        }

        if args.record {
            let same_as_ref = match (
                std::fs::canonicalize(&reference_path),
                std::fs::canonicalize(model_path),
            ) {
                (Ok(a), Ok(b)) => a == b,
                _ => reference_path == *model_path,
            };
            if same_as_ref {
                eprintln!(
                    "compare: skipping --record on reference container {}",
                    model_path.display()
                );
            } else {
                let corpus_label = if text_file.is_some() {
                    Some("custom")
                } else {
                    Some(args.corpus.as_deref().unwrap_or("mixed"))
                };
                record_quality_receipt(
                    &reference_path,
                    model_path,
                    corpus_label,
                    &args.backend,
                    args.cache_type.as_deref(),
                    args.specache.specache,
                    &stats,
                )?;
                eprintln!(
                    "compare: recorded quality.v1 receipt in {}",
                    model_path.display()
                );
            }
        }

        if batch_mode {
            let (bytes, bpw) = container_size_and_bpw(model_path)?;
            let row = batch_row_json_with_opts(
                model_path,
                bytes,
                bpw,
                &stats,
                args.cache_type.as_deref(),
                args.specache.specache,
            );
            println!("{row}");
            batch_rows.push(row);
        } else {
            println!("positions      {}", stats.positions);
            println!("mean KL        {:.5}", stats.mean_kl);
            println!("median KL      {:.5}", stats.median_kl);
            println!("p99 KL         {:.5}", stats.p99_kl);
            println!("max KL         {:.5}", stats.max_kl);
            println!("top-1 agree    {:.2}%", 100.0 * stats.top1_agree);
            println!("ref PPL        {:.4}", stats.ref_ppl);
            println!("model PPL      {:.4}", stats.model_ppl);

            if let Some(path) = &args.json {
                let body = stats_json(&stats);
                if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
                    std::fs::create_dir_all(parent)?;
                }
                std::fs::write(path, body)?;
            }
        }

        if let Some(path) = &args.positions {
            write_positions(path, &positions)?;
            eprintln!(
                "compare: wrote {} positions to {}",
                positions.len(),
                path.display()
            );
        }
    }

    if batch_mode && let Some(path) = &args.json {
        let body = format!("[\n  {}\n]\n", batch_rows.join(",\n  "));
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, body)?;
    }
    if batch_mode {
        eprintln!(
            "compare: evaluated {} models in {:.2}s",
            args.model.len(),
            started.elapsed().as_secs_f64()
        );
    }
    Ok(())
}

/// How `compare` loads every model. A weight built in memory for scoring must
/// use the same options to run on the kernels a container would.
pub(crate) fn load_options() -> LoadOptions {
    LoadOptions {
        build_quant_cache: true,
        cache_q8: false,
        cache_type: KvDtype::F32,
        ..LoadOptions::default()
    }
}

/// Loads a model and its tokenizer on the CPU as a [`Runner`], whose weights
/// can be swapped in place.
pub(crate) fn load_runner(
    path: &Path,
    max_context: usize,
) -> Result<(Runner, Tokenizer), Box<dyn std::error::Error>> {
    load_runner_with_paths(path, max_context, &TokenizerPaths::default())
}

/// Loads a model and its tokenizer on the CPU as a [`Runner`], with explicit
/// tokenizer path overrides.
pub(crate) fn load_runner_with_paths(
    path: &Path,
    max_context: usize,
    paths: &TokenizerPaths,
) -> Result<(Runner, Tokenizer), Box<dyn std::error::Error>> {
    let prepared = prepare_model(
        BackendRequest {
            model: path,
            tokenizer_paths: paths,
            backend: "cpu",
            max_context: Some(max_context),
            loops: None,
            loops_optional: false,
            loop_exit: None,
            cpu_only: None,
            profile: false,
            mtp: false,
            mtp_steps: None,
            draft_verify_rollback: crate::DraftVerifyRollbackArg::Auto,
            draft_model: None,
            draft_tokens: 0,
            draft_confidence: 0.0,
            draft_codebook_placement: crate::DraftCodebookPlacementArg::Auto,
            specache: None,
            fp4_kv: false,
        },
        &load_options(),
    )?;
    match prepared.engine {
        Engine::Cpu(instance) => Ok((Runner::load(*instance)?, prepared.tokenizer)),
        #[cfg(feature = "cuda")]
        Engine::Cuda(_) => Err("compare: a CPU load returned a device model".into()),
        #[cfg(feature = "vulkan")]
        Engine::Vulkan(_) => Err("compare: a CPU load returned a device model".into()),
    }
}

enum EvalSource {
    Text(String),
    Corpus(crate::corpus::CorpusPreset),
}

/// Scores `candidate_path` against `reference_path` on a built-in corpus
/// preset using independent windows and assistant/plain target masks.
pub(crate) fn evaluate_corpus_with_paths(
    reference_path: &Path,
    candidate_path: &Path,
    preset: crate::corpus::CorpusPreset,
    max_tokens: usize,
    backend: &str,
    paths: &TokenizerPaths,
) -> Result<CompareStats, Box<dyn std::error::Error>> {
    if max_tokens < 2 {
        return Err("compare: --max-tokens must be at least 2".into());
    }
    let windows =
        crate::corpus::compare_windows_for_path(reference_path, paths, preset, max_tokens, false)?;
    if windows
        .iter()
        .map(crate::corpus::CorpusWindow::scored_positions)
        .sum::<usize>()
        == 0
    {
        return Err("compare: text has fewer than two tokens".into());
    }
    let max_ctx = windows.iter().map(|w| w.tokens.len()).max().unwrap_or(2) + 1;
    let (mut reference_model, reference_tokenizer) =
        load(reference_path, backend, max_ctx, paths, None)?;
    drop(reference_tokenizer);
    let reference = score_reference_masked(reference_model.as_mut(), &windows, None)?;
    drop(reference_model);
    let (mut model, tokenizer) = load(candidate_path, backend, max_ctx, paths, None)?;
    if !crate::corpus::candidate_windows_match_reference(
        reference_path,
        paths,
        &tokenizer,
        preset,
        max_tokens,
        false,
        &windows,
    )? {
        return Err(format!(
            "compare: {}: tokenizers disagree on the text; models are not comparable",
            candidate_path.display()
        )
        .into());
    }
    let (stats, _positions) =
        score_candidate_masked(model.as_mut(), &windows, &reference, false, None)?;
    Ok(stats)
}

/// Scores `candidate_path` against `reference_path` on `text`, returning the
/// same summary `mantle compare` reports, with explicit tokenizer path
/// overrides.
pub(crate) fn evaluate_text_with_paths(
    reference_path: &Path,
    candidate_path: &Path,
    text: &str,
    max_tokens: usize,
    backend: &str,
    paths: &TokenizerPaths,
) -> Result<CompareStats, Box<dyn std::error::Error>> {
    if max_tokens < 2 {
        return Err("compare: --max-tokens must be at least 2".into());
    }
    let (mut reference_model, reference_tokenizer) =
        load(reference_path, backend, max_tokens + 1, paths, None)?;
    let mut tokens = encode(&reference_tokenizer, text)?;
    if tokens.len() > max_tokens {
        tokens.truncate(max_tokens);
    }
    if tokens.len() < 2 {
        return Err("compare: text has fewer than two tokens".into());
    }
    let reference = score_reference(reference_model.as_mut(), &tokens)?;
    drop(reference_model);
    drop(reference_tokenizer);
    let (mut model, tokenizer) = load(candidate_path, backend, tokens.len() + 1, paths, None)?;
    let own = encode(&tokenizer, text)?;
    if own.len() < tokens.len() || own[..tokens.len()] != tokens[..] {
        return Err(format!(
            "compare: {}: tokenizers disagree on the text; models are not comparable",
            candidate_path.display()
        )
        .into());
    }
    let (stats, _positions) =
        score_candidate_windows(model.as_mut(), std::slice::from_ref(&tokens), &reference)?;
    Ok(stats)
}

/// Candidate-only KV and SpeCache overrides. Reference loads always keep
/// exact baseline KV without SpeCache.
#[derive(Clone, Copy, Debug, Default)]
struct CandidateLoadOpts<'a> {
    cache_type: Option<&'a str>,
    specache: Option<crate::SpecacheCliOpts>,
}

/// Loads a model and its tokenizer, with the KV cache sized for the text.
fn load(
    path: &Path,
    backend: &str,
    max_context: usize,
    paths: &TokenizerPaths,
    loop_exit: Option<(
        mantle_engine::inkling::AdaptiveExitRule,
        mantle_engine::inkling::KvSkipPolicy,
    )>,
) -> Result<(Box<dyn GenModel>, Tokenizer), Box<dyn std::error::Error>> {
    load_with_opts(
        path,
        backend,
        max_context,
        paths,
        loop_exit,
        CandidateLoadOpts::default(),
    )
}

fn load_with_opts(
    path: &Path,
    backend: &str,
    max_context: usize,
    paths: &TokenizerPaths,
    loop_exit: Option<(
        mantle_engine::inkling::AdaptiveExitRule,
        mantle_engine::inkling::KvSkipPolicy,
    )>,
    candidate_opts: CandidateLoadOpts<'_>,
) -> Result<(Box<dyn GenModel>, Tokenizer), Box<dyn std::error::Error>> {
    let mut load_opts = load_options();
    let mut fp4_kv = false;
    if let Some(ct) = candidate_opts.cache_type {
        load_opts.cache_type = crate::kv_dtype(ct);
        fp4_kv = ct == "fp4";
    }
    let prepared = prepare_model(
        BackendRequest {
            model: path,
            tokenizer_paths: paths,
            backend,
            max_context: Some(max_context),
            loops: None,
            loops_optional: false,
            loop_exit,
            cpu_only: None,
            profile: false,
            mtp: false,
            mtp_steps: None,
            draft_verify_rollback: crate::DraftVerifyRollbackArg::Auto,
            draft_model: None,
            draft_tokens: 0,
            draft_confidence: 0.0,
            draft_codebook_placement: crate::DraftCodebookPlacementArg::Auto,
            specache: candidate_opts.specache,
            fp4_kv,
        },
        &load_opts,
    )?;
    let model: Box<dyn GenModel> = match prepared.engine {
        Engine::Cpu(instance) => Box::new(Runner::load(*instance)?),
        #[cfg(feature = "cuda")]
        Engine::Cuda(device) => device,
        #[cfg(feature = "vulkan")]
        Engine::Vulkan(device) => device,
    };
    Ok((model, prepared.tokenizer))
}

/// One position's divergence from the reference. Position `i` scores the token
/// at `i + 1` given the prefix through `i`, so `ref_nll` here is the same
/// quantity `loss` averages in an HF forward.
#[derive(Debug, serde::Serialize)]
pub(crate) struct PositionRow {
    position: usize,
    token: i32,
    ref_nll: f64,
    model_nll: f64,
    kl: f64,
    agree: bool,
}

/// Runs `input` through `model`, using batched `forward_block` chunks when the
/// driver supports them and falling back to per-token `forward_token` otherwise.
fn forward_positions(
    model: &mut dyn GenModel,
    input: &[i32],
    mut on_position: impl FnMut(usize, &[f32]) -> Result<(), String>,
) -> Result<(), String> {
    const CHUNK: usize = 64;
    let mut pos = 0usize;
    while pos < input.len() {
        let end = (pos + CHUNK).min(input.len());
        let chunk = &input[pos..end];
        if chunk.len() >= 2
            && let Some(block_res) = model.forward_block(chunk)
        {
            let rows = block_res?;
            if rows.len() != chunk.len() {
                return Err("compare: block returned the wrong number of positions".into());
            }
            model.commit_block(chunk.len())?;
            for (offset, logits) in rows.iter().enumerate() {
                on_position(pos + offset, logits)?;
            }
            pos = end;
            continue;
        }
        for (offset, &tok) in chunk.iter().enumerate() {
            let logits = model.forward_token(tok)?;
            on_position(pos + offset, &logits)?;
        }
        pos = end;
    }
    Ok(())
}

/// Runs the reference over multiple independent token windows (resetting state
/// between windows), returning one concatenated position log-prob slice.
trait ScoredWindow {
    fn tokens(&self) -> &[i32];
    fn mask(&self) -> Option<&[bool]>;

    fn count_scored(&self) -> usize {
        match self.mask() {
            Some(mask) => mask.iter().filter(|&&m| m).count(),
            None => self.tokens().len().saturating_sub(1),
        }
    }
}

impl ScoredWindow for crate::corpus::CorpusWindow {
    fn tokens(&self) -> &[i32] {
        &self.tokens
    }

    fn mask(&self) -> Option<&[bool]> {
        Some(&self.target_mask)
    }
}

struct AllPositions<'a>(&'a [i32]);

impl ScoredWindow for AllPositions<'_> {
    fn tokens(&self) -> &[i32] {
        self.0
    }

    fn mask(&self) -> Option<&[bool]> {
        None
    }
}

pub(crate) fn score_reference_windows(
    model: &mut dyn GenModel,
    windows: &[impl AsRef<[i32]>],
) -> Result<Vec<PositionLogProbs>, String> {
    let wrapped: Vec<AllPositions<'_>> = windows.iter().map(|w| AllPositions(w.as_ref())).collect();
    score_reference_impl(model, &wrapped, None)
}

/// Runs the reference over masked corpus windows, prefilling every prompt token
/// into KV/recurrent state while recording log-probabilities only at positions
/// marked in `target_mask`.
fn score_reference_masked(
    model: &mut dyn GenModel,
    windows: &[crate::corpus::CorpusWindow],
    phase: Option<&'static str>,
) -> Result<Vec<PositionLogProbs>, String> {
    score_reference_impl(model, windows, phase)
}

fn score_reference_impl(
    model: &mut dyn GenModel,
    windows: &[impl ScoredWindow],
    phase: Option<&'static str>,
) -> Result<Vec<PositionLogProbs>, String> {
    let total: usize = windows.iter().map(ScoredWindow::count_scored).sum();
    let mut out = Vec::with_capacity(total);
    let mut progress = phase.map(|phase| Progress::new(phase, total));
    for window in windows {
        let tokens = window.tokens();
        if tokens.len() < 2 {
            continue;
        }
        let mask = window.mask();
        if let Some(m) = mask
            && m.len() != tokens.len() - 1
        {
            return Err("compare: target mask length does not match window positions".into());
        }
        model.reset();
        forward_positions(model, &tokens[..tokens.len() - 1], |i, logits| {
            if mask.is_some_and(|m| !m[i]) {
                return Ok(());
            }
            if tokens[i + 1] as usize >= logits.len() {
                return Err("compare: next token outside reference vocabulary".into());
            }
            let mut log_probs = vec![0.0f32; logits.len()];
            let argmax = log_softmax_into(&mut log_probs, logits);
            out.push(PositionLogProbs { log_probs, argmax });
            if let Some(progress) = progress.as_mut() {
                progress.advance(out.len());
            }
            Ok(())
        })?;
    }
    Ok(out)
}

/// Runs the reference over the text, keeping each position's
/// log-probabilities and argmax.
pub(crate) fn score_reference(
    model: &mut dyn GenModel,
    tokens: &[i32],
) -> Result<Vec<PositionLogProbs>, String> {
    score_reference_windows(model, &[tokens])
}

pub(crate) fn score_candidate_windows(
    model: &mut dyn GenModel,
    windows: &[Vec<i32>],
    reference: &[PositionLogProbs],
) -> Result<(CompareStats, Vec<PositionRow>), String> {
    let wrapped: Vec<AllPositions<'_>> =
        windows.iter().map(|w| AllPositions(w.as_slice())).collect();
    score_candidate_impl(model, &wrapped, reference, false, None)
}

#[cfg(test)]
fn score_candidate(
    model: &mut dyn GenModel,
    tokens: &[i32],
    reference: &[PositionLogProbs],
) -> Result<(CompareStats, Vec<PositionRow>), String> {
    score_candidate_impl(model, &[AllPositions(tokens)], reference, true, None)
}

fn score_candidate_masked(
    model: &mut dyn GenModel,
    windows: &[crate::corpus::CorpusWindow],
    reference: &[PositionLogProbs],
    keep_rows: bool,
    phase: Option<&'static str>,
) -> Result<(CompareStats, Vec<PositionRow>), String> {
    score_candidate_impl(model, windows, reference, keep_rows, phase)
}

fn score_candidate_impl(
    model: &mut dyn GenModel,
    windows: &[impl ScoredWindow],
    reference: &[PositionLogProbs],
    keep_rows: bool,
    phase: Option<&'static str>,
) -> Result<(CompareStats, Vec<PositionRow>), String> {
    let mut rows = Vec::with_capacity(if keep_rows { reference.len() } else { 0 });
    let mut kls = Vec::with_capacity(reference.len());
    let mut progress = phase.map(|phase| Progress::new(phase, reference.len()));
    let mut log_probs = Vec::new();
    let mut agree = 0usize;
    let mut ref_nll = 0.0f64;
    let mut model_nll = 0.0f64;
    for window in windows {
        let tokens = window.tokens();
        if tokens.len() < 2 {
            continue;
        }
        let mask = window.mask();
        if let Some(m) = mask
            && m.len() != tokens.len() - 1
        {
            return Err("compare: target mask length does not match window positions".into());
        }
        model.reset();
        forward_positions(model, &tokens[..tokens.len() - 1], |i, logits| {
            if mask.is_some_and(|m| !m[i]) {
                return Ok(());
            }
            let position = kls.len();
            let ref_row = reference
                .get(position)
                .ok_or("compare: too few reference positions")?;
            if logits.len() != ref_row.log_probs.len() {
                return Err(format!(
                    "vocab size {} differs from reference {}",
                    logits.len(),
                    ref_row.log_probs.len()
                ));
            }
            let next = tokens[i + 1] as usize;
            if next >= logits.len() {
                return Err("compare: next token outside candidate vocabulary".into());
            }
            log_probs.resize(logits.len(), 0.0f32);
            let argmax = log_softmax_into(&mut log_probs, logits);
            let agree_here = argmax == ref_row.argmax;
            if agree_here {
                agree += 1;
            }
            let ref_here = -f64::from(ref_row.log_probs[next]);
            let model_here = -f64::from(log_probs[next]);
            ref_nll += ref_here;
            model_nll += model_here;
            let kl = kl_divergence(&ref_row.log_probs, &log_probs);
            kls.push(kl);
            if let Some(progress) = progress.as_mut() {
                progress.advance(kls.len());
            }
            if keep_rows {
                rows.push(PositionRow {
                    position,
                    token: tokens[i + 1],
                    ref_nll: ref_here,
                    model_nll: model_here,
                    kl,
                    agree: agree_here,
                });
            }
            Ok(())
        })?;
    }
    if kls.len() != reference.len() {
        return Err("compare: too many reference positions".into());
    }
    Ok((summarize_compare(&mut kls, agree, ref_nll, model_nll), rows))
}

/// Writes one JSON object per position, in input order.
fn write_positions(path: &Path, rows: &[PositionRow]) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let (staged, file) = StagedOutput::create(path)?;
    let mut out = BufWriter::new(file);
    for row in rows {
        serde_json::to_writer(&mut out, row)?;
        writeln!(out)?;
    }
    out.flush()?;
    drop(out);
    staged.commit()?;
    Ok(())
}

/// Writes log(softmax(logits)) into `dst` and returns the argmax (the first
/// maximum on ties).
fn log_softmax_into(dst: &mut [f32], logits: &[f32]) -> usize {
    let mut argmax = 0usize;
    for (i, &v) in logits.iter().enumerate() {
        if v > logits[argmax] {
            argmax = i;
        }
    }
    let m = f64::from(logits[argmax]);
    let mut sum = 0.0f64;
    for &v in logits {
        sum += (f64::from(v) - m).exp();
    }
    let log_z = m + sum.ln();
    for (slot, &v) in dst.iter_mut().zip(logits) {
        *slot = (f64::from(v) - log_z) as f32;
    }
    argmax
}

/// KL(p || q) for log-probability vectors, clamped at zero.
fn kl_divergence(log_p: &[f32], log_q: &[f32]) -> f64 {
    let mut kl = 0.0f64;
    for (&lp, &lq) in log_p.iter().zip(log_q) {
        // Caching these f64 probabilities would triple the reference's
        // resident storage; narrowing them to f32 would change the KL.
        let p = f64::from(lp).exp();
        if p == 0.0 {
            continue;
        }
        kl += p * (f64::from(lp) - f64::from(lq));
    }
    kl.max(0.0)
}

fn summarize_compare(kls: &mut [f64], agree: usize, ref_nll: f64, model_nll: f64) -> CompareStats {
    let n = kls.len();
    if n == 0 {
        return CompareStats::default();
    }
    let sum: f64 = kls.iter().sum();
    kls.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let pct = |p: f64| {
        // Nearest-rank percentile: sorted[min(n-1, ceil(p*n)-1)].
        let index = ((p * n as f64).ceil() as usize).clamp(1, n) - 1;
        kls[index]
    };
    CompareStats {
        positions: n,
        mean_kl: sum / n as f64,
        median_kl: pct(0.5),
        p99_kl: pct(0.99),
        max_kl: kls[n - 1],
        top1_agree: agree as f64 / n as f64,
        ref_ppl: (ref_nll / n as f64).exp(),
        model_ppl: (model_nll / n as f64).exp(),
    }
}

/// The stats as indented JSON with a trailing newline. Non-finite values
/// are `null`.
fn stats_json(stats: &CompareStats) -> String {
    let mut body = serde_json::to_string_pretty(stats).expect("stats serialise");
    body.push('\n');
    body
}

/// One line of `--jsonl` output.
#[cfg(test)]
fn batch_row_json(model: &Path, bytes: u64, bpw: f64, stats: &CompareStats) -> String {
    batch_row_json_with_opts(model, bytes, bpw, stats, None, false)
}

fn batch_row_json_with_opts(
    model: &Path,
    bytes: u64,
    bpw: f64,
    stats: &CompareStats,
    cache_type: Option<&str>,
    specache: bool,
) -> String {
    #[derive(serde::Serialize)]
    struct Row<'a> {
        model: String,
        bytes: u64,
        bpw: f64,
        #[serde(skip_serializing_if = "Option::is_none")]
        cache_type: Option<&'a str>,
        #[serde(skip_serializing_if = "std::ops::Not::not")]
        specache: bool,
        #[serde(flatten)]
        stats: &'a CompareStats,
    }
    let row = Row {
        model: model.display().to_string(),
        bytes,
        bpw,
        cache_type,
        specache,
        stats,
    };
    serde_json::to_string(&row).expect("row serialises")
}

fn role_key(role: mantle_engine::TensorRole) -> &'static str {
    use mantle_engine::TensorRole;
    match role {
        TensorRole::DiffusionControl => "diffusion-control",
        TensorRole::Router => "router",
        TensorRole::ControlGate => "control-gate",
        TensorRole::VisionTower => "vision-tower",
        TensorRole::AudioTower => "audio-tower",
        TensorRole::PredictionHead => "prediction-head",
        TensorRole::Embedding => "embedding",
        TensorRole::PerLayerInput => "per-layer-input",
        TensorRole::CoreMatrix => "core-matrix",
        TensorRole::RoutedExpert => "routed-expert",
        TensorRole::NonMatrix => "non-matrix",
    }
}

fn collect_role_dtypes(
    file: &mcf::File,
) -> Result<std::collections::BTreeMap<String, String>, Box<dyn std::error::Error>> {
    use std::collections::{BTreeMap, BTreeSet};

    let mut cfg = match file.read_metadata_section(SectionType::HF_CONFIG_JSON)? {
        Some(raw) => mantle_engine::load_hf_config_bytes(&raw).ok(),
        None => None,
    };
    let spec = cfg
        .as_mut()
        .and_then(|c| mantle_engine::detect_arch(c).ok());

    let Some(index_bytes) = file.read_metadata_section(SectionType::TENSOR_INDEX)? else {
        return Ok(BTreeMap::new());
    };
    let index = TensorIndex::parse(&index_bytes)?;
    let mut by_role: BTreeMap<&'static str, BTreeSet<String>> = BTreeMap::new();
    for i in 0..index.count() {
        let name = index.name(i)?;
        let entry = index.entry(i)?;
        let shape = index.shape(i)?;
        let usize_shape: Vec<usize> = shape
            .into_iter()
            .map(|d| usize::try_from(d).unwrap_or(usize::MAX))
            .collect();
        let cls = mantle_engine::classify_tensor_role_shape(
            cfg.as_ref(),
            spec.as_ref(),
            name,
            &usize_shape,
        );
        by_role
            .entry(role_key(cls.role))
            .or_default()
            .insert(entry.dtype.to_string());
    }
    Ok(by_role
        .into_iter()
        .map(|(k, v)| (k.to_string(), v.into_iter().collect::<Vec<_>>().join("/")))
        .collect())
}

/// Embeds a `quality.v1` receipt into the candidate container's `AuxData`
/// section, referencing the integrity digest and provenance of `reference_path`.
pub(crate) fn record_quality_receipt(
    reference_path: &Path,
    candidate_path: &Path,
    corpus_label: Option<&str>,
    backend: &str,
    cache_type: Option<&str>,
    specache: bool,
    stats: &CompareStats,
) -> Result<mcf::QualityReceipt, Box<dyn std::error::Error>> {
    let reference_set = ContainerSet::open(reference_path)?;
    let (manifest, prov) = mcf::read_integrity_metadata(reference_set.primary())?;
    let reference_root_digest = manifest.map(|m| m.root_digest);
    let reference_source_revision = prov.and_then(|p| p.source_revision);
    drop(reference_set);

    let candidate_set = ContainerSet::open(candidate_path)?;
    let role_dtypes = collect_role_dtypes(candidate_set.primary())?;
    drop(candidate_set);

    let receipt = mcf::QualityReceipt {
        version: mcf::QUALITY_RECEIPT_VERSION,
        reference_root_digest,
        reference_source_revision,
        corpus: corpus_label.map(str::to_string),
        positions: stats.positions,
        backend: Some(backend.to_string()),
        cache_type: cache_type.map(str::to_string),
        specache,
        mean_kl: stats.mean_kl,
        median_kl: stats.median_kl,
        p99_kl: stats.p99_kl,
        max_kl: stats.max_kl,
        top1_agree: stats.top1_agree,
        ref_ppl: stats.ref_ppl,
        model_ppl: stats.model_ppl,
        role_dtypes,
    };
    mcf::write_quality_receipt_file(candidate_path, &receipt)?;
    Ok(receipt)
}

fn container_size_and_bpw(path: &Path) -> Result<(u64, f64), Box<dyn std::error::Error>> {
    let set = ContainerSet::open(path)?;
    let bytes = set.total_size();
    let file = set.primary();
    let Some(index_bytes) = file.read_metadata_section(SectionType::TENSOR_INDEX)? else {
        return Ok((bytes, 0.0));
    };
    let index = TensorIndex::parse(&index_bytes)?;
    let mut elements = 0u64;
    for i in 0..index.count() {
        let shape = index.shape(i)?;
        let count = shape.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d));
        if let Some(c) = count {
            elements = elements.saturating_add(c);
        }
    }
    let bpw = if elements > 0 {
        (bytes as f64) * 8.0 / (elements as f64)
    } else {
        0.0
    };
    Ok((bytes, bpw))
}

const REF_CACHE_MAGIC: &[u8; 8] = b"MCREF002";

fn ref_cache_path(
    dir: &Path,
    reference: &Path,
    cache_tag: &str,
    max_tokens: usize,
    backend: &str,
    paths: &TokenizerPaths,
) -> Result<PathBuf, Box<dyn std::error::Error>> {
    let settings = [
        "MANTLE_CPU_BATCHED_PREFILL",
        "MANTLE_CPU_MAX_BATCH",
        "MANTLE_PREFILL_TILE",
        "MANTLE_ATTN_MIN_WINDOW",
        "MANTLE_TILE_M",
        "MANTLE_TILE_N",
        "MANTLE_TILE_K",
        "MANTLE_MOE_USE_RAYON",
        "RAYON_NUM_THREADS",
        "MANTLE_HOST_EXPERTS",
        "MANTLE_CUDA_GRAPHS",
        "MANTLE_CUDA_MMA",
        "MANTLE_CUDA_MMA_TERMS",
    ]
    .map(|name| (name, std::env::var(name).ok()));
    // Hash the actual bytes: a tensor index, or an unchecked integrity
    // manifest left in place after a weight edit, cannot identify the model.
    let key = serde_json::to_vec(&(
        REF_CACHE_MAGIC,
        mantle_app::VERSION,
        mantle_app::COMMIT,
        std::env::consts::ARCH,
        backend,
        format!("{:?}", load_options()),
        settings,
        file_sha256(reference)?,
        paths.tokenizer_json.as_ref().map(file_sha256).transpose()?,
        paths
            .tokenizer_config
            .as_ref()
            .map(file_sha256)
            .transpose()?,
        sha256_hex(cache_tag.as_bytes()),
        max_tokens,
    ))?;
    Ok(dir.join(format!("{}.mcref", sha256_hex(&key))))
}

fn write_ref_cache(
    path: &Path,
    windows: &[crate::corpus::CorpusWindow],
    reference: &[PositionLogProbs],
) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let (staged, file) = StagedOutput::create(path)?;
    let vocab = reference.first().map_or(0, |p| p.log_probs.len());
    {
        let mut w = BufWriter::new(file);
        w.write_all(REF_CACHE_MAGIC)?;
        w.write_all(&(reference.len() as u64).to_le_bytes())?;
        w.write_all(&(vocab as u64).to_le_bytes())?;
        w.write_all(&(windows.len() as u64).to_le_bytes())?;
        for win in windows {
            if win.tokens.len() < 2 || win.target_mask.len() != win.tokens.len() - 1 {
                return Err("compare: invalid window dimensions for ref cache".into());
            }
            w.write_all(&(win.tokens.len() as u64).to_le_bytes())?;
            w.write_all(&[u8::from(win.is_plain)])?;
            for &tok in &win.tokens {
                w.write_all(&tok.to_le_bytes())?;
            }
            for &flag in &win.target_mask {
                w.write_all(&[u8::from(flag)])?;
            }
        }
        for pos in reference {
            if pos.log_probs.len() != vocab {
                return Err("compare: reference vocab length changed mid-run".into());
            }
            w.write_all(&(pos.argmax as u64).to_le_bytes())?;
            for &lp in &pos.log_probs {
                w.write_all(&lp.to_le_bytes())?;
            }
        }
        w.flush()?;
    }
    staged.commit()?;
    Ok(())
}

fn read_ref_cache(
    path: &Path,
    max_tokens: usize,
) -> Result<(Vec<crate::corpus::CorpusWindow>, Vec<PositionLogProbs>), Box<dyn std::error::Error>> {
    let file = std::fs::File::open(path)?;
    let file_len = usize::try_from(file.metadata()?.len())?;
    let mut r = BufReader::new(file);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != REF_CACHE_MAGIC {
        return Err(format!("compare: {}: invalid ref cache magic", path.display()).into());
    }
    let read_u64 = |reader: &mut BufReader<std::fs::File>| -> std::io::Result<usize> {
        let mut buf = [0u8; 8];
        reader.read_exact(&mut buf)?;
        usize::try_from(u64::from_le_bytes(buf))
            .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidData, "overflow"))
    };
    let positions = read_u64(&mut r)?;
    let vocab = read_u64(&mut r)?;
    let window_count = read_u64(&mut r)?;
    let max_scored = max_tokens.saturating_sub(1);
    if positions == 0
        || positions > max_scored
        || vocab == 0
        || window_count == 0
        || window_count > positions
    {
        return Err(format!("compare: {}: invalid ref cache dimensions", path.display()).into());
    }

    let max_total_tokens = max_tokens.saturating_mul(16).max(64);
    let mut total_tokens = 0usize;
    let mut total_scored = 0usize;
    let mut consumed = REF_CACHE_MAGIC.len() + 3 * 8;
    let mut windows = Vec::with_capacity(window_count);
    for _ in 0..window_count {
        let token_len = read_u64(&mut r)?;
        if token_len < 2 {
            return Err(
                format!("compare: {}: invalid ref cache dimensions", path.display()).into(),
            );
        }
        total_tokens = total_tokens.saturating_add(token_len);
        if total_tokens > max_total_tokens {
            return Err(
                format!("compare: {}: invalid ref cache dimensions", path.display()).into(),
            );
        }
        let win_bytes = 8usize
            .checked_add(1)
            .and_then(|b| b.checked_add(token_len.checked_mul(4)?))
            .and_then(|b| b.checked_add(token_len - 1))
            .ok_or_else(|| format!("compare: {}: invalid ref cache dimensions", path.display()))?;
        consumed = consumed
            .checked_add(win_bytes)
            .ok_or_else(|| format!("compare: {}: invalid ref cache dimensions", path.display()))?;
        if consumed > file_len {
            return Err(
                format!("compare: {}: invalid ref cache dimensions", path.display()).into(),
            );
        }
        let mut plain_byte = [0u8; 1];
        r.read_exact(&mut plain_byte)?;
        let is_plain = match plain_byte[0] {
            0 => false,
            1 => true,
            _ => {
                return Err(
                    format!("compare: {}: invalid ref cache plain flag", path.display()).into(),
                );
            }
        };
        let mut tokens = Vec::with_capacity(token_len);
        for _ in 0..token_len {
            let mut buf = [0u8; 4];
            r.read_exact(&mut buf)?;
            let token = i32::from_le_bytes(buf);
            if token < 0 || token as usize >= vocab {
                return Err(format!("compare: {}: token out of bounds", path.display()).into());
            }
            tokens.push(token);
        }
        let mut mask_raw = vec![0u8; token_len - 1];
        r.read_exact(&mut mask_raw)?;
        let mut target_mask = Vec::with_capacity(token_len - 1);
        for b in mask_raw {
            match b {
                0 => target_mask.push(false),
                1 => {
                    target_mask.push(true);
                    total_scored += 1;
                }
                _ => {
                    return Err(format!(
                        "compare: {}: invalid ref cache target mask",
                        path.display()
                    )
                    .into());
                }
            }
        }
        windows.push(crate::corpus::CorpusWindow {
            tokens,
            target_mask,
            is_plain,
        });
    }

    let expected_len = vocab
        .checked_mul(4)
        .and_then(|bytes| bytes.checked_add(8))
        .and_then(|row| row.checked_mul(positions))
        .and_then(|rows| rows.checked_add(consumed));
    if total_scored != positions || expected_len != Some(file_len) {
        return Err(format!("compare: {}: invalid ref cache dimensions", path.display()).into());
    }

    let mut reference = Vec::with_capacity(positions);
    for _ in 0..positions {
        let argmax = read_u64(&mut r)?;
        if argmax >= vocab {
            return Err(format!("compare: {}: argmax out of bounds", path.display()).into());
        }
        let mut log_probs = vec![0.0f32; vocab];
        for slot in &mut log_probs {
            let mut buf = [0u8; 4];
            r.read_exact(&mut buf)?;
            *slot = f32::from_le_bytes(buf);
        }
        reference.push(PositionLogProbs { log_probs, argmax });
    }
    Ok((windows, reference))
}

// ---------------------------------------------------------------------------
// Sigma (block-diffusion) comparison
// ---------------------------------------------------------------------------
//
// The dense path above scores next-token predictions one position at a time.
// A diffusion checkpoint does not next-token predict: it denoises a block of
// rows over several sampler steps and commits the block at once. The
// comparison therefore runs both models through the same sampler with the
// same noise seed and reports two things:
//
// - Committed-token agreement: the fraction of generated token positions
//   where both models committed the same id, plus the first divergence.
// - Per-NFE logit error: max and mean absolute difference of the conditional
//   logits at each denoiser call, captured through `StepObserver`. The
//   reference run spools its logits to a temporary file and each candidate
//   run compares against them step by step, so full logit histories never
//   reside in memory; only per-step error summaries are kept. Once the
//   committed prefixes diverge the noise state diverges with them, so steps
//   after the first divergence are reported separately.

use mantle_engine::diffusion::{Denoise, SplitMix64Noise, StepObserver};

/// Where one reference step's logits live in the spool file.
#[derive(Clone, Copy)]
struct SpoolEntry {
    block: usize,
    step: usize,
    offset: u64,
    len: usize,
}

/// Reference logits spooled to a temporary file, plus the small in-memory
/// index of where each step's logits were written. Dropping removes the file.
struct SigmaSpool {
    file: fs::File,
    path: PathBuf,
    entries: Vec<SpoolEntry>,
    written: u64,
}

impl SigmaSpool {
    fn create() -> std::io::Result<Self> {
        let dir = std::env::temp_dir();
        for attempt in 0..100u32 {
            let path = dir.join(format!(
                "mantle-sigma-compare-{}-{attempt}.spool",
                std::process::id()
            ));
            match fs::OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .open(&path)
            {
                Ok(file) => {
                    return Ok(Self {
                        file,
                        path,
                        entries: Vec::new(),
                        written: 0,
                    });
                }
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(err) => return Err(err),
            }
        }
        Err(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "compare: no free spool file name",
        ))
    }
}

impl Drop for SigmaSpool {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// [`StepObserver`] for the reference run: spools every denoiser call's
/// conditional logits to a temporary file and keeps only the index.
/// `needs_logits` returns `true` so the backend populates `out.logits` on
/// intermediate steps, not only the readout step.
struct SpoolObserver {
    spool: SigmaSpool,
    scratch: Vec<u8>,
    error: Option<std::io::Error>,
}

impl SpoolObserver {
    fn write_step(&mut self, block: usize, step: usize, logits: &[f32]) -> std::io::Result<()> {
        self.scratch.clear();
        for value in logits {
            self.scratch.extend_from_slice(&value.to_le_bytes());
        }
        self.spool.file.write_all(&self.scratch)?;
        self.spool.entries.push(SpoolEntry {
            block,
            step,
            offset: self.spool.written,
            len: logits.len(),
        });
        self.spool.written += self.scratch.len() as u64;
        Ok(())
    }
}

impl StepObserver for SpoolObserver {
    fn on_step(&mut self, block: usize, step: usize, _gamma: f64, out: &Denoise, _z: &[f64]) {
        if out.logits.is_empty() || self.error.is_some() {
            return;
        }
        if let Err(err) = self.write_step(block, step, &out.logits) {
            self.error = Some(err);
        }
    }

    fn needs_logits(&self) -> bool {
        true
    }
}

/// One compared step's logit error summary; the only per-step data a
/// candidate run keeps in memory.
struct StepError {
    block: usize,
    step: usize,
    max_diff: f64,
    sum_diff: f64,
    count: usize,
}

/// [`StepObserver`] for a candidate run: compares each step's logits against
/// the spooled reference as they arrive, retaining only error summaries.
/// Comparison stops at the first block/step/shape mismatch.
struct CompareObserver<'a> {
    reader: fs::File,
    entries: &'a [SpoolEntry],
    cursor: usize,
    steps: Vec<StepError>,
    stopped: bool,
    scratch: Vec<u8>,
    error: Option<std::io::Error>,
}

impl CompareObserver<'_> {
    fn compare_step(&mut self, entry: &SpoolEntry, logits: &[f32]) -> std::io::Result<()> {
        self.scratch.resize(entry.len * 4, 0);
        self.reader.seek(SeekFrom::Start(entry.offset))?;
        self.reader.read_exact(&mut self.scratch)?;
        let mut max_diff = 0.0f64;
        let mut sum_diff = 0.0f64;
        for (bytes, cand) in self.scratch.as_chunks::<4>().0.iter().zip(logits.iter()) {
            let reference = f32::from_le_bytes(*bytes);
            let diff = f64::from((reference - *cand).abs());
            if diff > max_diff {
                max_diff = diff;
            }
            sum_diff += diff;
        }
        self.steps.push(StepError {
            block: entry.block,
            step: entry.step,
            max_diff,
            sum_diff,
            count: logits.len(),
        });
        self.cursor += 1;
        Ok(())
    }
}

impl StepObserver for CompareObserver<'_> {
    fn on_step(&mut self, block: usize, step: usize, _gamma: f64, out: &Denoise, _z: &[f64]) {
        if self.stopped || self.error.is_some() || out.logits.is_empty() {
            return;
        }
        let Some(entry) = self.entries.get(self.cursor).copied() else {
            self.stopped = true;
            return;
        };
        if entry.block != block || entry.step != step || entry.len != out.logits.len() {
            self.stopped = true;
            return;
        }
        if let Err(err) = self.compare_step(&entry, &out.logits) {
            self.error = Some(err);
        }
    }

    fn needs_logits(&self) -> bool {
        true
    }
}

/// One denoiser call's logit error relative to the reference run.
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize)]
pub struct SigmaStepError {
    pub block: usize,
    pub step: usize,
    pub max_diff: f64,
    pub mean_diff: f64,
    /// Whether the committed prefix had already diverged before this block,
    /// so the two runs denoise different noise states.
    pub post_divergence: bool,
}

/// Summary of a Sigma diffusion comparison.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize)]
pub struct SigmaCompareStats {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub committed_agree: f64,
    pub first_divergence: Option<usize>,
    /// Denoiser calls compared before any index/shape mismatch.
    pub compared_nfes: usize,
    /// Logit error over steps whose committed prefix still agreed.
    pub max_logit_diff: f64,
    pub mean_logit_diff: f64,
    /// Steps after the first committed-token divergence; these compare
    /// different noise states and are reported separately.
    pub post_divergence_nfes: usize,
    pub post_max_logit_diff: f64,
    pub post_mean_logit_diff: f64,
    /// Per-(block, step) logit errors.
    pub steps: Vec<SigmaStepError>,
}

/// Builds the Sigma sampler request from compare flags, rejecting values the
/// sampler does not know before any checkpoint is loaded.
fn sigma_request(args: &CompareArgs) -> Result<crate::sigma::Request, Box<dyn std::error::Error>> {
    let mode = args.mode.trim().to_ascii_lowercase();
    if mode != "diffusion" {
        return Err(crate::paths::Usage(format!(
            "compare: --mode {mode} is not supported for Sigma logit comparison; use --mode diffusion"
        ))
        .into());
    }
    let request = crate::sigma::Request {
        mode,
        denoise_steps: args.denoise_steps,
        block_length: args.block_length,
        sampler: args.sampler.clone(),
        time_schedule: args.time_schedule.clone(),
        cfg: args.cfg,
        score_temp: args.score_temp,
        last_step: args.last_step.clone(),
        gamma_bounds: args.gamma_bounds.clone(),
        stop_strings: Vec::new(),
        show_progress: false,
        profile: false,
    };
    request.validate()?;
    Ok(request)
}

/// One line of `--jsonl` output for a Sigma candidate.
fn sigma_batch_row_json(model: &Path, stats: &SigmaCompareStats) -> String {
    let mut row = serde_json::to_value(stats).expect("SigmaCompareStats serializes");
    row["model"] = serde_json::Value::String(model.display().to_string());
    row.to_string()
}

/// Runs `mantle compare` for a Sigma (nemotron_labs_sigma) reference.
fn run_sigma_compare(
    args: &CompareArgs,
    reference: &Path,
    text: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    use crate::sigma::load_prepared;
    use crate::verify::VerifyPolicy;

    if args.ref_cache.is_some() {
        return Err("compare: --ref-cache is not supported for Sigma checkpoints".into());
    }
    if args.positions.is_some() {
        return Err("compare: --positions is not supported for Sigma checkpoints".into());
    }

    let tokenizer_paths = TokenizerPaths {
        tokenizer_json: args.tokenizer_json.clone(),
        tokenizer_config: args.tokenizer_config.clone(),
        tiktoken_model: args.tiktoken_model.clone(),
        tekken_json: args.tekken_json.clone(),
    };
    let request = sigma_request(args)?;
    let seed = args.seed.unwrap_or(0);
    if args.max_tokens < 0 {
        return Err(crate::paths::Usage(
            "compare: --max-tokens must be non-negative for Sigma checkpoints".into(),
        )
        .into());
    }
    let max_new = args.max_tokens as usize;

    eprintln!("compare: loading Sigma reference {}", reference.display());
    let ref_prepared = load_prepared(
        reference,
        &request,
        &args.backend,
        "f32",
        None,
        false,
        false,
        false,
        VerifyPolicy::Auto,
        None,
        &tokenizer_paths,
        None,
    )?
    .ok_or("compare: reference is not a Sigma checkpoint")?;

    let prompt_ids: Vec<i32> = ref_prepared
        .tokenizer
        .encode(text)?
        .into_iter()
        .map(|id| id as i32)
        .collect();
    if prompt_ids.is_empty() {
        return Err("compare: prompt encodes to zero tokens".into());
    }
    let block_length = ref_prepared.sample.block_length;

    let (ref_tokens, spool) = run_sigma_spool_ref(ref_prepared, &prompt_ids, max_new, seed)?;

    let batch_mode = args.jsonl || args.model.len() > 1;
    let mut batch_rows = Vec::with_capacity(args.model.len());
    for model_path in &args.model {
        eprintln!("compare: loading Sigma candidate {}", model_path.display());
        let cand_prepared = load_prepared(
            model_path,
            &request,
            &args.backend,
            "f32",
            None,
            false,
            false,
            false,
            VerifyPolicy::Auto,
            None,
            &tokenizer_paths,
            None,
        )?
        .ok_or_else(|| {
            format!(
                "compare: {} is not a Sigma checkpoint",
                model_path.display()
            )
        })?;

        let cand_prompt: Vec<i32> = cand_prepared
            .tokenizer
            .encode(text)?
            .into_iter()
            .map(|id| id as i32)
            .collect();
        if cand_prompt != prompt_ids {
            return Err(format!(
                "compare: {}: tokenizers disagree on the prompt; models are not comparable",
                model_path.display()
            )
            .into());
        }

        let (cand_tokens, step_errors) =
            run_sigma_compare_cand(cand_prepared, &prompt_ids, max_new, seed, &spool)?;
        let mut stats = compare_sigma_runs(&ref_tokens, &cand_tokens, &step_errors, block_length);
        stats.prompt_tokens = prompt_ids.len();

        if batch_mode {
            let row = sigma_batch_row_json(model_path, &stats);
            println!("{row}");
            batch_rows.push(row);
        } else {
            println!("model            {}", model_path.display());
            println!("prompt tokens    {}", stats.prompt_tokens);
            println!("generated tokens {}", stats.generated_tokens);
            println!("committed agree  {:.2}%", 100.0 * stats.committed_agree);
            match stats.first_divergence {
                Some(at) => println!("first divergence at token {at}"),
                None => println!("first divergence none"),
            }
            println!("compared NFEs    {}", stats.compared_nfes);
            println!("max logit diff   {:.6}", stats.max_logit_diff);
            println!("mean logit diff  {:.6}", stats.mean_logit_diff);
            if stats.post_divergence_nfes > 0 {
                println!("post-div NFEs    {}", stats.post_divergence_nfes);
                println!("post max diff    {:.6}", stats.post_max_logit_diff);
                println!("post mean diff   {:.6}", stats.post_mean_logit_diff);
            }
            if let Some(path) = &args.json {
                let body = serde_json::to_string_pretty(&stats)?;
                if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
                    std::fs::create_dir_all(parent)?;
                }
                std::fs::write(path, format!("{body}\n"))?;
            }
        }
    }
    if batch_mode && let Some(path) = &args.json {
        let body = format!("[\n  {}\n]\n", batch_rows.join(",\n  "));
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, body)?;
    }
    Ok(())
}

/// Runs the reference Sigma session through the diffusion sampler, spooling
/// per-NFE logits to a temporary file so full logit histories never reside in
/// memory. Returns the committed tokens and the spool.
fn run_sigma_spool_ref(
    prepared: crate::sigma::PreparedSigma,
    prompt_ids: &[i32],
    max_new: usize,
    seed: u64,
) -> Result<(Vec<i32>, SigmaSpool), Box<dyn std::error::Error>> {
    let mut session = prepared.backend.into_session();
    let mut noise = SplitMix64Noise::new(seed);
    let mut observer = SpoolObserver {
        spool: SigmaSpool::create()?,
        scratch: Vec::new(),
        error: None,
    };
    let mut on_block = |_block: &[i32]| true;
    let sample = prepared.sample.clone();
    let (committed, _stats) = session.generate_with_observer(
        prompt_ids,
        max_new,
        &sample,
        &mut noise,
        &mut on_block,
        &mut observer,
    )?;
    if let Some(err) = observer.error {
        return Err(format!("compare: spooling reference logits: {err}").into());
    }
    Ok((committed, observer.spool))
}

/// Runs one candidate Sigma session, comparing each step's logits against the
/// spooled reference as they arrive and keeping only error summaries.
fn run_sigma_compare_cand(
    prepared: crate::sigma::PreparedSigma,
    prompt_ids: &[i32],
    max_new: usize,
    seed: u64,
    spool: &SigmaSpool,
) -> Result<(Vec<i32>, Vec<StepError>), Box<dyn std::error::Error>> {
    let mut session = prepared.backend.into_session();
    let mut noise = SplitMix64Noise::new(seed);
    let mut observer = CompareObserver {
        reader: fs::File::open(&spool.path)?,
        entries: &spool.entries,
        cursor: 0,
        steps: Vec::new(),
        stopped: false,
        scratch: Vec::new(),
        error: None,
    };
    let mut on_block = |_block: &[i32]| true;
    let sample = prepared.sample.clone();
    let (committed, _stats) = session.generate_with_observer(
        prompt_ids,
        max_new,
        &sample,
        &mut noise,
        &mut on_block,
        &mut observer,
    )?;
    if let Some(err) = observer.error {
        return Err(format!("compare: reading spooled reference logits: {err}").into());
    }
    Ok((committed, observer.steps))
}

/// Compares two Sigma runs. Committed-token agreement covers the full
/// generated sequence. Logit errors come from the candidate run's per-step
/// summaries; a block's denoising starts from the previously committed
/// tokens, so steps are comparable until the block after the first
/// committed-token divergence, and later steps are reported separately.
fn compare_sigma_runs(
    ref_tokens: &[i32],
    cand_tokens: &[i32],
    step_errors: &[StepError],
    block_length: usize,
) -> SigmaCompareStats {
    let total = ref_tokens.len().min(cand_tokens.len());
    let mut agree = 0usize;
    let mut first_divergence = None;
    for i in 0..total {
        if ref_tokens[i] == cand_tokens[i] {
            agree += 1;
        } else if first_divergence.is_none() {
            first_divergence = Some(i);
        }
    }
    if ref_tokens.len() != cand_tokens.len() && first_divergence.is_none() {
        first_divergence = Some(total);
    }
    let committed_agree = if total > 0 {
        agree as f64 / total as f64
    } else {
        1.0
    };

    let divergence_block = first_divergence.map(|at| at / block_length.max(1));
    let mut stats = SigmaCompareStats {
        generated_tokens: total,
        committed_agree,
        first_divergence,
        compared_nfes: step_errors.len(),
        ..SigmaCompareStats::default()
    };
    let mut pre_sum = 0.0f64;
    let mut pre_count = 0usize;
    let mut post_sum = 0.0f64;
    let mut post_count = 0usize;
    for error in step_errors {
        let post_divergence = divergence_block.is_some_and(|block| error.block > block);
        let mean_diff = if error.count > 0 {
            error.sum_diff / error.count as f64
        } else {
            0.0
        };
        stats.steps.push(SigmaStepError {
            block: error.block,
            step: error.step,
            max_diff: error.max_diff,
            mean_diff,
            post_divergence,
        });
        if post_divergence {
            stats.post_divergence_nfes += 1;
            stats.post_max_logit_diff = stats.post_max_logit_diff.max(error.max_diff);
            post_sum += error.sum_diff;
            post_count += error.count;
        } else {
            stats.max_logit_diff = stats.max_logit_diff.max(error.max_diff);
            pre_sum += error.sum_diff;
            pre_count += error.count;
        }
    }
    if pre_count > 0 {
        stats.mean_logit_diff = pre_sum / pre_count as f64;
    }
    if post_count > 0 {
        stats.post_mean_logit_diff = post_sum / post_count as f64;
    }
    stats
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_softmax_matches_the_reference_definition() {
        let logits = [2.0f32, 0.0, -1.0];
        let mut lp = [0.0f32; 3];
        let argmax = log_softmax_into(&mut lp, &logits);
        assert_eq!(argmax, 0);
        let z = (2.0f64).exp() + 1.0 + (-1.0f64).exp();
        for (i, &v) in logits.iter().enumerate() {
            assert!(
                (f64::from(lp[i]) - (f64::from(v) - z.ln())).abs() < 1e-6,
                "{i}"
            );
        }
        let total: f64 = lp.iter().map(|v| f64::from(*v).exp()).sum();
        assert!((total - 1.0).abs() < 1e-6);
    }

    #[test]
    fn kl_is_zero_for_identical_distributions() {
        let log_p = [-0.5f32, -1.5, -3.0];
        assert_eq!(kl_divergence(&log_p, &log_p), 0.0);
        let log_q = [-1.5f32, -0.5, -3.0];
        assert!(kl_divergence(&log_p, &log_q) > 0.0);
    }

    #[test]
    fn summary_percentiles() {
        let mut kls = [0.0, 0.1, 0.2, 0.3, 1.0];
        let stats = summarize_compare(&mut kls, 4, 0.0, 0.0);
        assert_eq!(stats.positions, 5);
        assert!((stats.mean_kl - 0.32).abs() < 1e-12);
        // ceil(0.5*5)-1 = 2, ceil(0.99*5)-1 = 4.
        assert_eq!(stats.median_kl, 0.2);
        assert_eq!(stats.p99_kl, 1.0);
        assert_eq!(stats.max_kl, 1.0);
        assert_eq!(stats.top1_agree, 0.8);
        assert_eq!(stats.ref_ppl, 1.0);
        let one = summarize_compare(&mut [0.5], 1, 0.0, 0.0);
        assert_eq!(one.median_kl, 0.5);
        assert_eq!(CompareStats::default().positions, 0);
    }

    #[test]
    fn window_summaries_match_full_scoring_without_retaining_rows() {
        struct FixedBias(f32);
        impl GenModel for FixedBias {
            fn forward_token(&mut self, id: i32) -> Result<Vec<f32>, String> {
                Ok(vec![id as f32, self.0, -0.25])
            }
            fn reset(&mut self) {}
        }

        let tokens = [0, 2, 1, 0, 1];
        let reference = score_reference(&mut FixedBias(1.0), &tokens).unwrap();
        let mut model = FixedBias(-1.0);
        let (full, rows) = score_candidate(&mut model, &tokens, &reference).unwrap();
        let windows = [vec![0, 2, 1], vec![], vec![2], vec![1, 0, 1]];
        let (summary, empty) = score_candidate_windows(&mut model, &windows, &reference).unwrap();
        assert_eq!(stats_json(&summary), stats_json(&full));
        assert!(summary.mean_kl > 0.0);
        assert!(empty.is_empty());
        assert_eq!(
            rows.iter().map(|r| r.token).collect::<Vec<_>>(),
            tokens[1..]
        );
        assert!(score_candidate_windows(&mut model, &windows, &reference[..2]).is_err());
        assert!(score_candidate(&mut model, &[0, -1], &reference[..1]).is_err());
    }

    #[test]
    fn position_rows_average_to_the_reported_perplexity() {
        // Two positions of one nats each average to PPL e; the writer must keep
        // every row, in order, with the NLL that produced the summary.
        let rows: Vec<PositionRow> = (0..2)
            .map(|i| PositionRow {
                position: i,
                token: 100 + i as i32,
                ref_nll: 1.0,
                model_nll: 2.0,
                kl: 0.25,
                agree: i == 0,
            })
            .collect();
        let (output, file) = StagedOutput::create(Path::new("compare-positions.jsonl")).unwrap();
        drop(file);
        write_positions(output.path(), &rows).unwrap();
        let body = std::fs::read_to_string(output.path()).unwrap();
        let lines: Vec<&str> = body.lines().collect();
        assert_eq!(lines.len(), 2);
        let back: serde_json::Value = serde_json::from_str(lines[1]).unwrap();
        assert_eq!(back["position"], 1);
        assert_eq!(back["token"], 101);
        assert_eq!(back["ref_nll"], 1.0);
        assert_eq!(back["model_nll"], 2.0);
        assert_eq!(back["kl"], 0.25);
        assert_eq!(back["agree"], false);
    }

    #[test]
    fn json_layout() {
        let stats = CompareStats {
            positions: 3,
            mean_kl: 0.125,
            median_kl: 0.1,
            p99_kl: 0.5,
            max_kl: 1.0,
            top1_agree: 1.0,
            ref_ppl: 2.5,
            model_ppl: 2.75,
        };
        let want = "{\n  \"positions\": 3,\n  \"mean_kl\": 0.125,\n  \"median_kl\": 0.1,\n  \"p99_kl\": 0.5,\n  \"max_kl\": 1.0,\n  \"top1_agree\": 1.0,\n  \"ref_ppl\": 2.5,\n  \"model_ppl\": 2.75\n}\n";
        assert_eq!(stats_json(&stats), want);
    }

    #[test]
    fn ref_cache_key_tracks_payload_overrides_and_scoring_settings() {
        let golden = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("mcf")
            .join("fixtures")
            .join("golden.mcf");
        let mut bytes = std::fs::read(golden).unwrap();
        let file = McfFile::from_bytes(bytes.clone()).unwrap();
        let index = file
            .read_metadata_section(SectionType::TENSOR_INDEX)
            .unwrap()
            .unwrap();
        let offset = TensorIndex::parse(&index)
            .unwrap()
            .entry(0)
            .unwrap()
            .data_off;
        let (model, mut output) = StagedOutput::create(Path::new("compare-key.mcf")).unwrap();
        output.write_all(&bytes).unwrap();
        drop(output);
        let key = |text, n, backend, paths| {
            ref_cache_path(Path::new("."), model.path(), text, n, backend, paths).unwrap()
        };
        let embedded = TokenizerPaths::default();
        let base = key("abc", 4, "cpu", &embedded);
        assert_ne!(base, key("abc", 4, "cuda", &embedded));
        assert_ne!(base, key("xyz", 4, "cpu", &embedded));
        assert_ne!(base, key("abc", 5, "cpu", &embedded));
        bytes[offset as usize] ^= 1;
        std::fs::write(model.path(), bytes).unwrap();
        assert_ne!(base, key("abc", 4, "cpu", &embedded));

        let (tokenizer, mut output) = StagedOutput::create(Path::new("compare-key.json")).unwrap();
        output.write_all(br#"{"id":1}"#).unwrap();
        drop(output);
        let json = TokenizerPaths {
            tokenizer_json: Some(tokenizer.path().to_owned()),
            ..TokenizerPaths::default()
        };
        let config = TokenizerPaths {
            tokenizer_config: Some(tokenizer.path().to_owned()),
            ..TokenizerPaths::default()
        };
        let json_key = key("abc", 4, "cpu", &json);
        let config_key = key("abc", 4, "cpu", &config);
        assert_ne!(json_key, config_key);
        std::fs::write(tokenizer.path(), br#"{"id":2}"#).unwrap();
        assert_ne!(json_key, key("abc", 4, "cpu", &json));
        assert_ne!(config_key, key("abc", 4, "cpu", &config));
    }

    #[test]
    fn masked_windows_prefill_prompt_state_without_scoring_prompt_positions() {
        struct StatefulRunner {
            history_sum: i32,
            bias: f32,
            resets: usize,
        }
        impl GenModel for StatefulRunner {
            fn forward_token(&mut self, id: i32) -> Result<Vec<f32>, String> {
                self.history_sum += id;
                Ok(vec![
                    self.history_sum as f32,
                    self.bias,
                    -(self.history_sum as f32) * 0.5,
                ])
            }
            fn reset(&mut self) {
                self.history_sum = 0;
                self.resets += 1;
            }
        }

        // Window 0: prompt tokens [2, 1] prefilled (mask false), target [0, 2] scored (mask true).
        // Window 1: plain tokens [1, 2] scored after reset.
        let windows = vec![
            crate::corpus::CorpusWindow {
                tokens: vec![2, 1, 0, 2],
                target_mask: vec![false, true, true],
                is_plain: false,
            },
            crate::corpus::CorpusWindow::from_plain_tokens(vec![1, 2]),
        ];
        let mut ref_runner = StatefulRunner {
            history_sum: 99,
            bias: 0.5,
            resets: 0,
        };
        let reference = score_reference_masked(&mut ref_runner, &windows, None).unwrap();
        assert_eq!(ref_runner.resets, 2);
        assert_eq!(reference.len(), 3);

        let mut cand_runner = StatefulRunner {
            history_sum: 42,
            bias: -0.5,
            resets: 0,
        };
        let (stats, rows) =
            score_candidate_masked(&mut cand_runner, &windows, &reference, true, None).unwrap();
        assert_eq!(cand_runner.resets, 2);
        assert_eq!(stats.positions, 3);
        assert_eq!(
            rows.iter().map(|r| r.token).collect::<Vec<_>>(),
            vec![0, 2, 2]
        );
    }

    #[test]
    fn ref_cache_round_trips_tokens_and_log_probs() {
        let (output, file) = StagedOutput::create(Path::new("compare-round-trip.mcref")).unwrap();
        drop(file);
        let cache = output.path();
        let windows = vec![
            crate::corpus::CorpusWindow {
                tokens: vec![1i32, 2, 0],
                target_mask: vec![false, true],
                is_plain: false,
            },
            crate::corpus::CorpusWindow::from_plain_tokens(vec![0i32, 1]),
        ];
        let reference = vec![
            PositionLogProbs {
                log_probs: vec![-1.0, -0.5, -2.0],
                argmax: 1,
            },
            PositionLogProbs {
                log_probs: vec![-0.25, -3.0, -1.5],
                argmax: 0,
            },
        ];
        write_ref_cache(cache, &windows, &reference).expect("write cache");
        let (got_windows, got_ref) = read_ref_cache(cache, 3).expect("read cache");
        assert_eq!(got_windows, windows);
        assert_eq!(got_ref.len(), 2);
        assert_eq!(got_ref[0].argmax, 1);
        assert_eq!(got_ref[0].log_probs, reference[0].log_probs);
        assert_eq!(got_ref[1].argmax, 0);
        assert_eq!(got_ref[1].log_probs, reference[1].log_probs);

        assert!(read_ref_cache(cache, 2).is_err());
        let valid = std::fs::read(cache).unwrap();
        // Corrupt header positions (8), vocab (16), window_count (24), and first argmax.
        let argmax_off = valid.len() - 2 * (8 + 3 * 4);
        for (offset, value) in [(8, 1u64), (16, u64::MAX), (24, 0), (argmax_off, 3)] {
            let mut bad = valid.clone();
            bad[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
            std::fs::write(cache, bad).unwrap();
            assert!(read_ref_cache(cache, 3).is_err(), "field at byte {offset}");
        }
        // First token starts after 32-byte file header + 8-byte token_len + 1-byte is_plain = 41.
        let mut bad_token = valid.clone();
        bad_token[41..45].copy_from_slice(&(-1i32).to_le_bytes());
        std::fs::write(cache, bad_token).unwrap();
        assert!(read_ref_cache(cache, 3).is_err());
        // Corrupt mask byte (41 + 3*4 = 53) to non-boolean value 2.
        let mut bad_mask = valid.clone();
        bad_mask[53] = 2;
        std::fs::write(cache, bad_mask).unwrap();
        assert!(read_ref_cache(cache, 3).is_err());
        std::fs::write(cache, &valid[..valid.len() - 1]).unwrap();
        assert!(read_ref_cache(cache, 3).is_err());
        std::fs::write(cache, b"BADMAGIC").unwrap();
        assert!(read_ref_cache(cache, 3).is_err());
    }

    #[test]
    fn batch_row_json_includes_bytes_bpw_and_stats() {
        let stats = CompareStats {
            positions: 10,
            mean_kl: 0.25,
            median_kl: 0.2,
            p99_kl: 0.5,
            max_kl: 0.75,
            top1_agree: 0.9,
            ref_ppl: 4.0,
            model_ppl: 4.5,
        };
        let row = batch_row_json(Path::new("cand.mcf"), 1024, 3.25, &stats);
        let parsed: serde_json::Value = serde_json::from_str(&row).expect("valid json");
        assert_eq!(parsed["model"], "cand.mcf");
        assert_eq!(parsed["bytes"], 1024);
        assert_eq!(parsed["bpw"], 3.25);
        assert_eq!(parsed["positions"], 10);
        assert_eq!(parsed["mean_kl"], 0.25);
        assert_eq!(parsed["top1_agree"], 0.9);
    }

    #[test]
    fn compare_args_accept_tokenizer_overrides() {
        use clap::Parser;

        #[derive(Parser)]
        struct Cli {
            #[command(flatten)]
            compare: CompareArgs,
        }

        let cli = Cli::try_parse_from([
            "mantle",
            "ref.mcf",
            "text.txt",
            "cand.mcf",
            "--tokenizer-json",
            "tok/tokenizer.json",
            "--tokenizer-config",
            "tok/tokenizer_config.json",
        ])
        .expect("parse compare args");
        assert_eq!(
            cli.compare.tokenizer_json.as_deref(),
            Some(Path::new("tok/tokenizer.json"))
        );
        assert_eq!(
            cli.compare.tokenizer_config.as_deref(),
            Some(Path::new("tok/tokenizer_config.json"))
        );
    }

    #[test]
    fn compare_args_accept_kv_specache_and_record_flags() {
        use clap::Parser;

        #[derive(Parser)]
        struct Cli {
            #[command(flatten)]
            compare: CompareArgs,
        }

        let q8 = Cli::try_parse_from([
            "mantle",
            "ref.mcf",
            "text.txt",
            "cand.mcf",
            "--cache-type",
            "q8",
            "--record",
        ])
        .expect("parse --cache-type q8 --record");
        assert_eq!(q8.compare.cache_type.as_deref(), Some("q8"));
        assert!(q8.compare.record);
        assert!(!q8.compare.specache.specache);

        let fp4 = Cli::try_parse_from([
            "mantle",
            "ref.mcf",
            "text.txt",
            "cand.mcf",
            "--ct",
            "fp4",
            "--specache",
        ])
        .expect("parse --ct fp4 --specache");
        assert_eq!(fp4.compare.cache_type.as_deref(), Some("fp4"));
        assert!(fp4.compare.specache.specache);
        assert!(fp4.compare.specache.options().is_some());
        assert!(!fp4.compare.record);

        assert!(
            Cli::try_parse_from([
                "mantle",
                "ref.mcf",
                "text.txt",
                "cand.mcf",
                "--cache-type",
                "bogus",
            ])
            .is_err()
        );
    }

    #[test]
    fn batch_row_json_with_opts_includes_non_default_kv_flags() {
        let stats = CompareStats::default();
        let plain = batch_row_json_with_opts(Path::new("cand.mcf"), 128, 2.0, &stats, None, false);
        let parsed_plain: serde_json::Value = serde_json::from_str(&plain).expect("valid json");
        assert!(parsed_plain.get("cache_type").is_none());
        assert!(parsed_plain.get("specache").is_none());

        let with_opts =
            batch_row_json_with_opts(Path::new("cand.mcf"), 128, 2.0, &stats, Some("fp4"), true);
        let parsed_opts: serde_json::Value = serde_json::from_str(&with_opts).expect("valid json");
        assert_eq!(parsed_opts["cache_type"], "fp4");
        assert_eq!(parsed_opts["specache"], true);
    }

    // -- Sigma diffusion comparison tests --

    fn step_error(block: usize, step: usize, diffs: &[f64]) -> StepError {
        StepError {
            block,
            step,
            max_diff: diffs.iter().copied().fold(0.0f64, f64::max),
            sum_diff: diffs.iter().sum(),
            count: diffs.len(),
        }
    }

    fn denoise_with_logits(logits: Vec<f32>) -> mantle_engine::diffusion::Denoise {
        mantle_engine::diffusion::Denoise {
            logits,
            argmax: vec![],
            x_cond: vec![],
            x_guided: vec![],
            nfe: 1,
            h: vec![],
            hidden: vec![],
        }
    }

    fn spool_observer() -> SpoolObserver {
        SpoolObserver {
            spool: SigmaSpool::create().expect("create spool"),
            scratch: Vec::new(),
            error: None,
        }
    }

    fn compare_observer<'a>(spool: &'a SigmaSpool) -> CompareObserver<'a> {
        CompareObserver {
            reader: fs::File::open(&spool.path).expect("open spool"),
            entries: &spool.entries,
            cursor: 0,
            steps: Vec::new(),
            stopped: false,
            scratch: Vec::new(),
            error: None,
        }
    }

    #[test]
    fn sigma_compare_identical_runs_agree_completely() {
        let tokens = vec![1, 2, 3, 4];
        let errors = vec![
            step_error(0, 0, &[0.0, 0.0, 0.0]),
            step_error(0, 1, &[0.0, 0.0, 0.0]),
        ];
        let stats = compare_sigma_runs(&tokens, &tokens, &errors, 32);
        assert_eq!(stats.committed_agree, 1.0);
        assert_eq!(stats.first_divergence, None);
        assert_eq!(stats.generated_tokens, 4);
        assert_eq!(stats.compared_nfes, 2);
        assert_eq!(stats.max_logit_diff, 0.0);
        assert_eq!(stats.mean_logit_diff, 0.0);
        assert_eq!(stats.post_divergence_nfes, 0);
        assert_eq!(stats.steps.len(), 2);
        assert!(!stats.steps[0].post_divergence);
    }

    #[test]
    fn sigma_compare_detects_first_divergence() {
        let ref_tokens = vec![1, 2, 3, 4, 5];
        let cand_tokens = vec![1, 2, 9, 4, 5];
        let errors = vec![step_error(0, 0, &[0.0, 0.0])];
        let stats = compare_sigma_runs(&ref_tokens, &cand_tokens, &errors, 32);
        assert_eq!(stats.first_divergence, Some(2));
        assert_eq!(stats.committed_agree, 0.8); // 4 of 5 agree
    }

    #[test]
    fn sigma_compare_length_mismatch_is_divergence() {
        let ref_tokens = vec![1, 2, 3];
        let cand_tokens = vec![1, 2];
        let errors = vec![step_error(0, 0, &[0.0])];
        let stats = compare_sigma_runs(&ref_tokens, &cand_tokens, &errors, 32);
        assert_eq!(stats.first_divergence, Some(2));
        assert_eq!(stats.generated_tokens, 2);
        assert_eq!(stats.committed_agree, 1.0); // all compared positions agree
    }

    #[test]
    fn sigma_compare_logit_diff_accumulates() {
        let tokens = vec![1, 2];
        // diffs: 0.5, 1.0, 0.0 in the first step; 0.1, 0.1, 0.0 in the second
        let errors = vec![
            step_error(0, 0, &[0.5, 1.0, 0.0]),
            step_error(0, 1, &[0.1, 0.1, 0.0]),
        ];
        let stats = compare_sigma_runs(&tokens, &tokens, &errors, 32);
        assert_eq!(stats.compared_nfes, 2);
        assert!((stats.max_logit_diff - 1.0).abs() < 1e-6);
        assert!((stats.mean_logit_diff - 1.7 / 6.0).abs() < 1e-6);
        assert!((stats.steps[0].mean_diff - 1.5 / 3.0).abs() < 1e-6);
        assert!((stats.steps[1].mean_diff - 0.2 / 3.0).abs() < 1e-6);
    }

    #[test]
    fn sigma_compare_separates_post_divergence_steps() {
        // Divergence at generated token 2 with block length 2: block 1's
        // prefix still agrees, so only block 2+ steps are post-divergence.
        let ref_tokens = vec![1, 2, 3, 4, 5, 6];
        let cand_tokens = vec![1, 2, 9, 4, 5, 6];
        let errors = vec![
            step_error(0, 0, &[0.5]),
            step_error(1, 0, &[1.0]),
            step_error(2, 0, &[7.0]),
        ];
        let stats = compare_sigma_runs(&ref_tokens, &cand_tokens, &errors, 2);
        assert_eq!(stats.first_divergence, Some(2));
        assert_eq!(stats.compared_nfes, 3);
        assert_eq!(stats.post_divergence_nfes, 1);
        assert!(!stats.steps[0].post_divergence);
        assert!(!stats.steps[1].post_divergence);
        assert!(stats.steps[2].post_divergence);
        // Pre-divergence globals exclude the post-divergence step's diff.
        assert!((stats.max_logit_diff - 1.0).abs() < 1e-6);
        assert!((stats.mean_logit_diff - 0.75).abs() < 1e-6);
        assert!((stats.post_max_logit_diff - 7.0).abs() < 1e-6);
        assert!((stats.post_mean_logit_diff - 7.0).abs() < 1e-6);
    }

    #[test]
    fn sigma_compare_empty_runs() {
        let stats = compare_sigma_runs(&[], &[], &[], 32);
        assert_eq!(stats.committed_agree, 1.0);
        assert_eq!(stats.first_divergence, None);
        assert_eq!(stats.generated_tokens, 0);
        assert_eq!(stats.compared_nfes, 0);
        assert!(stats.steps.is_empty());
    }

    #[test]
    fn spool_and_compare_observers_round_trip_logits() {
        let out = denoise_with_logits(vec![1.0, 2.0, 3.0]);
        let mut spool = spool_observer();
        spool.on_step(0, 0, 0.5, &out, &[]);
        spool.on_step(0, 1, 0.3, &out, &[]);
        assert!(spool.error.is_none());
        assert!(spool.needs_logits());
        let spool = spool.spool;
        assert_eq!(spool.entries.len(), 2);
        assert_eq!(spool.entries[0].block, 0);
        assert_eq!(spool.entries[0].step, 0);
        assert_eq!(spool.entries[0].len, 3);
        assert_eq!(spool.entries[1].offset, 12);

        let mut compare = compare_observer(&spool);
        compare.on_step(0, 0, 0.5, &out, &[]);
        compare.on_step(0, 1, 0.3, &out, &[]);
        assert!(compare.error.is_none());
        assert_eq!(compare.steps.len(), 2);
        assert_eq!(compare.steps[0].max_diff, 0.0);
        assert_eq!(compare.steps[0].sum_diff, 0.0);
        assert_eq!(compare.steps[0].count, 3);
    }

    #[test]
    fn compare_observer_accumulates_diffs_and_stops_at_mismatch() {
        let reference = denoise_with_logits(vec![1.0, 2.0, 3.0]);
        let mut spool = spool_observer();
        spool.on_step(0, 0, 0.5, &reference, &[]);
        spool.on_step(0, 1, 0.3, &reference, &[]);
        assert!(spool.error.is_none());
        let spool = spool.spool;

        let mut compare = compare_observer(&spool);
        // |1.0-1.5|=0.5, |2.0-1.0|=1.0, |3.0-3.0|=0.0
        compare.on_step(0, 0, 0.5, &denoise_with_logits(vec![1.5, 1.0, 3.0]), &[]);
        assert_eq!(compare.steps.len(), 1);
        assert!((compare.steps[0].max_diff - 1.0).abs() < 1e-6);
        assert!((compare.steps[0].sum_diff - 1.5).abs() < 1e-6);
        // Shape mismatch stops comparison; later steps are ignored.
        compare.on_step(0, 1, 0.3, &denoise_with_logits(vec![1.0]), &[]);
        assert!(compare.stopped);
        compare.on_step(0, 2, 0.1, &reference, &[]);
        assert_eq!(compare.steps.len(), 1);
    }

    #[test]
    fn compare_observer_stops_at_index_mismatch() {
        let reference = denoise_with_logits(vec![1.0, 2.0]);
        let mut spool = spool_observer();
        spool.on_step(0, 0, 0.5, &reference, &[]);
        assert!(spool.error.is_none());
        let spool = spool.spool;

        let mut compare = compare_observer(&spool);
        compare.on_step(0, 1, 0.5, &reference, &[]); // wrong step index
        assert!(compare.stopped);
        assert!(compare.steps.is_empty());
    }

    #[test]
    fn spool_observer_skips_empty_logits() {
        let mut spool = spool_observer();
        let out = denoise_with_logits(vec![]); // Mean-only step: no logits
        spool.on_step(0, 0, 0.5, &out, &[]);
        assert!(spool.error.is_none());
        assert_eq!(spool.spool.entries.len(), 0);
    }

    #[test]
    fn spool_file_is_removed_on_drop() {
        let spool = spool_observer();
        let path = spool.spool.path.clone();
        assert!(path.exists());
        drop(spool);
        assert!(!path.exists());
    }

    #[test]
    fn sigma_request_rejects_invalid_sampler_and_schedule() {
        use clap::Parser;

        #[derive(Parser)]
        struct Cli {
            #[command(flatten)]
            compare: CompareArgs,
        }

        let bad_sampler = Cli::try_parse_from([
            "mantle",
            "ref.mcf",
            "text.txt",
            "cand.mcf",
            "--sampler",
            "bogus",
        ])
        .expect("parse args");
        let err = sigma_request(&bad_sampler.compare).expect_err("reject bad sampler");
        assert!(err.to_string().contains("--sampler"), "{err}");

        let bad_schedule = Cli::try_parse_from([
            "mantle",
            "ref.mcf",
            "text.txt",
            "cand.mcf",
            "--time-schedule",
            "bogus",
        ])
        .expect("parse args");
        let err = sigma_request(&bad_schedule.compare).expect_err("reject bad schedule");
        assert!(err.to_string().contains("--time-schedule"), "{err}");

        let good = Cli::try_parse_from([
            "mantle",
            "ref.mcf",
            "text.txt",
            "cand.mcf",
            "--sampler",
            "ddim",
            "--time-schedule",
            "log_snr",
        ])
        .expect("parse args");
        sigma_request(&good.compare).expect("accept valid sampler flags");
    }

    #[test]
    fn sigma_batch_row_json_includes_model_and_stats() {
        let stats = SigmaCompareStats {
            prompt_tokens: 3,
            generated_tokens: 8,
            ..SigmaCompareStats::default()
        };
        let row = sigma_batch_row_json(Path::new("cand.mcf"), &stats);
        let value: serde_json::Value = serde_json::from_str(&row).expect("parse row");
        assert_eq!(value["model"], "cand.mcf");
        assert_eq!(value["prompt_tokens"], 3);
        assert_eq!(value["generated_tokens"], 8);
        assert!(value.get("steps").is_some());
        assert!(value.get("post_divergence_nfes").is_some());
    }

    #[test]
    fn sigma_compare_args_accept_diffusion_flags() {
        use clap::Parser;

        #[derive(Parser)]
        struct Cli {
            #[command(flatten)]
            compare: CompareArgs,
        }

        let cli = Cli::try_parse_from([
            "mantle",
            "ref.mcf",
            "text.txt",
            "cand.mcf",
            "--denoise-steps",
            "16",
            "--block-length",
            "32",
            "--sampler",
            "ddim",
            "--time-schedule",
            "log_snr",
            "--cfg",
            "3.0",
            "--score-temp",
            "0.3",
            "--seed",
            "42",
        ])
        .expect("parse compare args with diffusion flags");
        assert_eq!(cli.compare.denoise_steps, Some(16));
        assert_eq!(cli.compare.block_length, Some(32));
        assert_eq!(cli.compare.sampler.as_deref(), Some("ddim"));
        assert_eq!(cli.compare.time_schedule.as_deref(), Some("log_snr"));
        assert_eq!(cli.compare.cfg, Some(3.0));
        assert_eq!(cli.compare.score_temp, Some(0.3));
        assert_eq!(cli.compare.seed, Some(42));
    }

    #[test]
    fn sigma_compare_args_sampler_steps_alias() {
        use clap::Parser;

        #[derive(Parser)]
        struct Cli {
            #[command(flatten)]
            compare: CompareArgs,
        }

        let cli = Cli::try_parse_from([
            "mantle",
            "ref.mcf",
            "text.txt",
            "cand.mcf",
            "--sampler-steps",
            "8",
        ])
        .expect("parse --sampler-steps alias");
        assert_eq!(cli.compare.denoise_steps, Some(8));
    }

    #[test]
    fn sigma_compare_rejects_negative_max_tokens_and_non_diffusion_mode() {
        use clap::Parser;

        #[derive(Parser)]
        struct Cli {
            #[command(flatten)]
            compare: CompareArgs,
        }

        let cli = Cli::try_parse_from([
            "mantle",
            "ref.mcf",
            "text.txt",
            "cand.mcf",
            "--max-tokens=-1",
        ])
        .expect("parse negative --max-tokens");
        let err = run_sigma_compare(&cli.compare, Path::new("ref.mcf"), "hello").unwrap_err();
        assert!(
            err.to_string().contains("--max-tokens"),
            "unexpected error: {err}"
        );

        let cli = Cli::try_parse_from([
            "mantle", "ref.mcf", "text.txt", "cand.mcf", "--mode", "spec",
        ])
        .expect("parse --mode spec");
        let err = sigma_request(&cli.compare).unwrap_err();
        assert!(
            err.to_string().contains("--mode spec"),
            "unexpected error: {err}"
        );

        let cli = Cli::try_parse_from([
            "mantle",
            "ref.mcf",
            "text.txt",
            "cand.mcf",
            "--last-step",
            "softmax",
            "--gamma-bounds",
            "legacy",
        ])
        .expect("parse --last-step and --gamma-bounds");
        let req = sigma_request(&cli.compare).expect("valid sigma request");
        assert_eq!(req.last_step.as_deref(), Some("softmax"));
        assert_eq!(req.gamma_bounds.as_deref(), Some("legacy"));
    }
}
