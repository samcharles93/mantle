//! `mantle probe`: measure each tensor's error under each quantisation method.
//!
//! Quantises each 2-D weight or rank-3 stacked expert tensor with each method,
//! decodes it, and measures the error in the tensor's output over activations
//! captured from sample text. Also records the exact quantised size.
//!
//! Relative error is `sum_r ||Wq x_r - W x_r||^2 / sum_r ||W x_r||^2` over the
//! captured rows `x_r`, so tensors of different widths compare. It ranks
//! tensors; it does not predict end-task loss. The rows are a seeded uniform
//! sample over all `--tokens`, so the whole text counts, not its opening.
//!
//! CUDA prefill captures projection inputs in batches. Optional Q8 expert
//! projections affect only the forward pass, never the weights being scored.
//!
//! A mixture-of-experts router can pass an expert over for the whole sample:
//! 512 tokens of a README left 41 of LFM2.5-8B-A1B's 704 routed experts
//! unpicked. Such an expert would otherwise drop out of the table and take
//! `allocate --default` unmeasured. Instead it is scored on *off-route* rows:
//! every expert in a layer reads the same input, so the MoE block runs the
//! passed-over expert on that input with its output discarded and keeps what
//! its matvecs consumed (see `mantle_engine::taps`). Those rows are the inputs
//! it would have seen had the router picked it on those tokens, not the tokens
//! the router prefers for it. The table lists such tensors under `off_route`.
//! A tensor with any routed row is scored on routed rows only.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;

use clap::Args;
use mantle_engine::kv::KvDtype;
use mantle_engine::loader::LoadOptions;
use mantle_engine::runner::Runner;
use mantle_engine::taps::{self, StackedMomentMode, StackedTapSpec};
use mantle_kernels::gemm::quant::{QuantMat, dequantize_row};
use mantle_tokenizer::Tokenizer;
use mantle_tokenizer::from_mcf::TokenizerPaths;
use mcf::{ContainerSet, File, SectionType, TensorIndex};
use rayon::prelude::*;

use crate::corpus::{CorpusPreset, render_corpus_for_container};
use crate::importance::{Calibration, ImportanceTensor, column_mean_squares, normalised};
use crate::quantize::{
    ContainerRoles, QuantMethod, TcCudaState, TensorInfo, is_quantizable_dtype, parse_quant_method,
    quantize_tensor_with_tc_cuda, shape_as_u64, sorted_tensors, tensor_info_at, validate_payload,
};
use crate::text::encode;
use crate::{BackendRequest, Engine, prepare_model};

mod capture;
use capture::Samples;

/// Arguments for `mantle probe`.
#[derive(Args, Debug)]
pub struct ProbeArgs {
    /// Unquantised .mcf model
    #[arg(index = 1, value_name = "MODEL")]
    pub model_pos: Option<PathBuf>,

    /// Sample text file (defaults to the built-in --corpus mixed)
    #[arg(index = 2, value_name = "TEXT_FILE")]
    pub text_file_pos: Option<PathBuf>,

    /// Output file
    #[arg(index = 3, value_name = "OUT")]
    pub out_pos: Option<PathBuf>,

    /// Unquantised .mcf model
    #[arg(short = 'm', long = "model", value_name = "PATH")]
    pub model: Option<PathBuf>,

    /// Sample text file (repeatable or comma-separated)
    #[arg(long = "text-file", value_name = "PATH", value_delimiter = ',')]
    pub text_file: Vec<PathBuf>,

    /// Output probe table JSON path
    #[arg(long = "out", value_name = "PATH")]
    pub out: Option<PathBuf>,

    /// Override the tokenizer.json path
    #[arg(long = "tokenizer-json", value_name = "PATH")]
    pub tokenizer_json: Option<PathBuf>,

    /// Override the tiktoken.model rank file path
    #[arg(long = "tiktoken-model", value_name = "PATH")]
    pub tiktoken_model: Option<PathBuf>,

    /// Override the tekken.json file path
    #[arg(long = "tekken-json", value_name = "PATH")]
    pub tekken_json: Option<PathBuf>,

    /// Override the tokenizer_config.json path
    #[arg(long = "tokenizer-config", value_name = "PATH")]
    pub tokenizer_config: Option<PathBuf>,

    /// Tokens of sample text to process
    #[arg(
        long = "tokens",
        value_name = "N",
        default_value_t = 128,
        help_heading = "Sampling"
    )]
    pub tokens: usize,

    /// Run text as independent chunks of N tokens (0 = single sequence)
    ///
    /// Keeps long calibration linear in token count by clearing context between chunks.
    #[arg(
        long = "chunk",
        value_name = "N",
        default_value_t = 0,
        help_heading = "Sampling"
    )]
    pub chunk: usize,

    /// Activation rows sampled per weight matrix across the text
    #[arg(
        long = "rows",
        value_name = "N",
        default_value_t = 64,
        help_heading = "Sampling"
    )]
    pub rows: usize,

    /// Candidate methods, comma-separated (`tc3-64,nq4-32,k6,q8`)
    ///
    /// Defaults to tc2-64,tc3-64,nq4-32,nq4-64,k4,k6,q8 on dense containers
    /// and tc2-64,tc3-64,nq4-32,nq4-64,k6,q8 when rank-3 stacked experts are
    /// present.
    #[arg(long = "methods", value_name = "LIST", help_heading = "Scoring")]
    pub methods: Option<String>,

    /// Built-in calibration corpus preset (mixed, code, agent, prose)
    #[arg(long = "corpus", value_name = "PRESET", help_heading = "Sampling")]
    pub corpus: Option<String>,

    /// Keep this many sample rows per stacked expert when scoring
    #[arg(long = "expert-rows", value_name = "N", help_heading = "Sampling")]
    pub expert_rows: Option<usize>,

    /// Choose how stacked experts collect calibration statistics
    ///
    /// auto fits per-expert Hessians under the capture cap, per-expert requires
    /// them and errors when the cap is too small, and none disables them.
    #[arg(
        long = "expert-calibration",
        value_name = "MODE",
        default_value = "auto",
        value_parser = ["auto", "per-expert", "none"],
        help_heading = "Calibration"
    )]
    pub expert_calibration: String,

    /// Limit memory for stacked expert Hessians (e.g. 8GiB)
    #[arg(
        long = "expert-hessian-max-bytes",
        value_name = "SIZE",
        help_heading = "Calibration"
    )]
    pub expert_hessian_max_bytes: Option<String>,

    /// Error metric: per-matrix `output` MSE or end-to-end `kl`
    ///
    /// `output` measures each matrix's own output error in one forward pass;
    /// `kl` runs one forward per candidate to capture downstream amplification.
    #[arg(long = "score", default_value = "output", value_parser = ["output", "kl"], help_heading = "Scoring")]
    pub score: String,

    /// Score each MoE expert individually (with `--score kl`)
    #[arg(long = "per-expert", help_heading = "Scoring")]
    pub per_expert: bool,

    /// Restrict scoring to matching tensor names or `*` prefixes (comma-separated)
    #[arg(long = "tensors", value_name = "LIST", help_heading = "Scoring")]
    pub tensors: Option<String>,

    /// Maximum active experts scored per stacked MoE tensor (0 = score all active experts)
    #[arg(
        long = "probe-experts",
        value_name = "N",
        default_value_t = 16,
        help_heading = "Scoring"
    )]
    pub probe_experts: usize,

    /// CUDA output probes can use temporary Q8 weights for dense stacked experts.
    /// Scoring always reads the original weights.
    #[arg(long, default_value = "source", value_parser = ["source", "q8"], help_heading = "Scoring")]
    pub capture_precision: String,

    /// Forward backend (auto uses CUDA when built with CUDA and falls back to CPU).
    /// Stacked tc2/tc3 scoring uses CUDA when enabled; other scoring runs on CPU.
    #[arg(long = "backend", default_value = "auto", value_parser = ["auto", "cpu", "cuda"], help_heading = "Scoring")]
    pub backend: String,

    /// Save sampled inputs and routing weights before CPU scoring
    #[arg(long, value_name = "PATH", help_heading = "Calibration")]
    pub capture_out: Option<PathBuf>,

    /// Score saved inputs without loading the inference engine or tokenizer
    #[arg(
        long, value_name = "PATH", help_heading = "Calibration",
        conflicts_with_all = [
            "capture_out", "capture_only", "text_file", "corpus", "tokens", "chunk", "rows",
            "expert_rows", "backend", "capture_precision", "importance_out", "calibration_out",
            "expert_calibration", "expert_hessian_max_bytes", "tokenizer_json", "tokenizer_config",
            "tiktoken_model"
        ]
    )]
    pub capture_in: Option<PathBuf>,

    /// Stop after saving inputs and requested statistics, without writing a probe table
    #[arg(
        long, conflicts_with_all = ["out", "importance", "calibration"],
        help_heading = "Calibration"
    )]
    pub capture_only: bool,

    /// Write per-input-column importance for quantisation
    #[arg(
        long = "importance-out",
        value_name = "PATH",
        help_heading = "Calibration"
    )]
    pub importance_out: Option<PathBuf>,

    /// Write input Hessian statistics for error-feedback quantisation
    ///
    /// Reads back with `quantize --calibration`. Estimates a matrix as wide as
    /// each tensor's input; pass several times that many `--tokens`.
    #[arg(
        long = "calibration-out",
        value_name = "PATH",
        help_heading = "Calibration"
    )]
    pub calibration_out: Option<PathBuf>,

    /// Score candidates using an existing importance file
    #[arg(long, value_name = "PATH", help_heading = "Calibration")]
    pub importance: Option<PathBuf>,

    /// Score candidates using existing error-feedback statistics
    ///
    /// Reads the file written by `--calibration-out`; the nq4, tq and tc
    /// encoders use it. Pair with held-out text to measure out-of-domain
    /// error-feedback carryover.
    #[arg(long, value_name = "PATH", help_heading = "Calibration")]
    pub calibration: Option<PathBuf>,

    /// GPTQ damping factor (with `--calibration`)
    #[arg(long, value_name = "VAL", default_value_t = mcf::DEFAULT_DAMP, help_heading = "Calibration")]
    pub damp: f64,

    /// Code highest-energy columns first (with `--calibration`)
    #[arg(long = "act-order", help_heading = "Calibration")]
    pub act_order: bool,
}

/// Dense Hessian memory cap above which `probe --calibration-out` spools
/// activations to disk and folds one tensor's Hessian at a time.
const DENSE_HESSIAN_IN_MEMORY_CAP: u64 = 512 << 20;

/// Removes a temporary activation spool directory on drop.
struct SpoolDirGuard {
    path: PathBuf,
}

impl SpoolDirGuard {
    fn create_near(anchor: Option<&std::path::Path>) -> std::io::Result<Self> {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let name = format!(".mantle-calib-spool-{}-{nanos}", std::process::id());
        let parent = anchor
            .and_then(|p| p.parent())
            .filter(|p| !p.as_os_str().is_empty());
        let path = match parent {
            Some(dir) => {
                std::fs::create_dir_all(dir)?;
                dir.join(&name)
            }
            None => std::env::temp_dir().join(&name),
        };
        std::fs::create_dir_all(&path)?;
        Ok(Self { path })
    }
}

impl Drop for SpoolDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// Captures activation statistics (spooled dense activations + stacked expert
/// moments) for `quantize --calibrate` without scoring candidate methods or
/// materialising every layer's `cols x cols` Hessian in RAM at once.
#[allow(clippy::too_many_arguments)]
pub(crate) fn capture_calibration_for_quantize(
    model_path: &std::path::Path,
    text_files: &[PathBuf],
    corpus_preset: Option<CorpusPreset>,
    tokens: usize,
    chunk: usize,
    backend: &str,
    capture_precision: &str,
    tokenizer_paths: &TokenizerPaths,
    target_names: &HashSet<String>,
    spool_dir: &std::path::Path,
) -> Result<(taps::Captured, usize), Box<dyn std::error::Error>> {
    let set = ContainerSet::open(model_path)?;
    let file = set.primary();
    let index_bytes = file
        .read_metadata_section(SectionType::TENSOR_INDEX)?
        .ok_or("probe: missing tensor index section")?;
    if index_bytes.is_empty() {
        return Err("probe: empty tensor index section".into());
    }
    let index = TensorIndex::parse(&index_bytes)?;
    let roles = ContainerRoles::from_file(file);
    let targets: Vec<(String, TensorInfo)> = quantizable_targets(&index, None, &roles)?
        .into_iter()
        .filter(|(name, _)| target_names.contains(name))
        .collect();
    let args = ProbeArgs {
        model_pos: Some(model_path.to_path_buf()),
        text_file_pos: None,
        out_pos: None,
        model: None,
        text_file: text_files.to_vec(),
        out: None,
        tokenizer_json: tokenizer_paths.tokenizer_json.clone(),
        tokenizer_config: tokenizer_paths.tokenizer_config.clone(),
        tiktoken_model: tokenizer_paths.tiktoken_model.clone(),
        tekken_json: tokenizer_paths.tekken_json.clone(),
        tokens: tokens.max(2),
        chunk,
        rows: 0,
        methods: None,
        corpus: None,
        expert_rows: None,
        expert_calibration: "auto".to_string(),
        expert_hessian_max_bytes: None,
        score: "output".to_string(),
        per_expert: false,
        tensors: None,
        capture_precision: capture_precision.to_string(),
        backend: backend.to_string(),
        capture_in: None,
        capture_out: None,
        capture_only: true,
        probe_experts: 0,
        importance_out: None,
        calibration_out: None,
        importance: None,
        calibration: None,
        damp: mcf::DEFAULT_DAMP,
        act_order: false,
    };
    collect_with_mode(
        &args,
        model_path,
        file,
        text_files,
        corpus_preset,
        &targets,
        true,
        Some(spool_dir),
        true,
    )
}

/// One candidate's measurement for one tensor.
struct Candidate {
    bytes: u64,
    /// `sum ||Wq x - W x||^2 / n`: error per output element. `allocate` sums
    /// this.
    abs_mse: f64,
    /// The same error divided by `sum ||W x||^2`, for reading at a glance.
    rel_mse: f64,
}

/// One tensor's row of the cost table.
struct Row {
    name: String,
    shape: Option<Vec<usize>>,
    rows: usize,
    cols: usize,
    candidates: Vec<(String, Candidate)>,
}

fn validate_capture_only(args: &ProbeArgs) -> Result<(), String> {
    if args.capture_only
        && args.capture_out.is_none()
        && args.calibration_out.is_none()
        && args.importance_out.is_none()
    {
        return Err(
            "probe: --capture-only requires --capture-out, --calibration-out, or --importance-out"
                .to_string(),
        );
    }
    Ok(())
}

pub fn run(mut args: ProbeArgs) -> Result<(), Box<dyn std::error::Error>> {
    validate_capture_only(&args)?;
    if (args.capture_in.is_some() || args.capture_out.is_some()) && args.score != "output" {
        return Err("probe: saved captures require --score output".into());
    }
    let positional_pair = args.model.is_none() && args.out_pos.is_none();
    let mut free = crate::Positionals::new(
        "probe",
        [
            args.model_pos.take(),
            args.text_file_pos.take(),
            args.out_pos.take(),
        ]
        .into_iter()
        .flatten(),
    );
    let model_path = free.require(args.model.take(), "MODEL", "--model")?;
    let mut text_file_pos = None;
    if args.capture_in.is_none() && args.text_file.is_empty() {
        text_file_pos = free.fill(None);
        if !args.capture_only
            && positional_pair
            && args.out.is_none()
            && text_file_pos.as_ref().is_some_and(|p| {
                p.extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
            })
        {
            args.out = text_file_pos.take();
        }
    }
    let out = if args.capture_only {
        None
    } else {
        Some(free.require(args.out.take(), "OUT", "--out")?)
    };
    free.finish()?;
    let mut text_files = std::mem::take(&mut args.text_file);
    if text_files.is_empty()
        && let Some(path) = text_file_pos
    {
        text_files.push(path);
    }
    if !text_files.is_empty() && args.corpus.is_some() {
        return Err("probe: --corpus and --text-file are mutually exclusive".into());
    }
    let corpus_preset: Option<CorpusPreset> = if text_files.is_empty() {
        let raw = args.corpus.as_deref().unwrap_or("mixed");
        Some(CorpusPreset::parse(raw).map_err(|err| format!("probe: {err}"))?)
    } else {
        None
    };
    if args.rows == 0 || args.tokens == 0 {
        return Err("probe: --rows and --tokens must be greater than zero".into());
    }

    if args.capture_precision == "q8" && (args.backend == "cpu" || args.score != "output") {
        return Err("probe: --capture-precision q8 requires --backend cuda --score output".into());
    }
    let (try_cuda, _) = resolve_backend(&args.backend)?;
    if args.capture_precision == "q8" && !try_cuda {
        return Err("probe: --capture-precision q8 requires --backend cuda --score output".into());
    }
    let set = ContainerSet::open(&model_path)?;
    let mut used = HashSet::new();
    let mut check_path = |path: &std::path::Path| -> std::io::Result<bool> {
        let path = std::path::absolute(path)?;
        let path = path.canonicalize().unwrap_or_else(|_| {
            match (
                path.parent().and_then(|p| p.canonicalize().ok()),
                path.file_name(),
            ) {
                (Some(parent), Some(name)) => parent.join(name),
                _ => path,
            }
        });
        Ok(used.insert(path))
    };
    for path in [&model_path]
        .into_iter()
        .chain(&text_files)
        .chain(&args.tokenizer_json)
        .chain(&args.tokenizer_config)
        .chain(&args.tiktoken_model)
        .chain(&args.tekken_json)
        .chain(&args.capture_in)
        .chain(&args.importance)
        .chain(&args.calibration)
    {
        check_path(path)?;
    }
    if let Some(manifest) = set.manifest() {
        for shard in &manifest.shards {
            check_path(&model_path.with_file_name(&shard.name))?;
        }
    }
    for path in out
        .iter()
        .chain(&args.capture_out)
        .chain(&args.importance_out)
        .chain(&args.calibration_out)
    {
        if !check_path(path)? {
            return Err(format!("probe: output overlaps another file: {}", path.display()).into());
        }
    }
    let file = set.primary();
    let index_bytes = file
        .read_metadata_section(SectionType::TENSOR_INDEX)?
        .ok_or("probe: missing tensor index section")?;
    if index_bytes.is_empty() {
        return Err("probe: empty tensor index section".into());
    }
    let index = TensorIndex::parse(&index_bytes)?;
    let data_sections = mcf::validate_split_tensor_store(&set, &index)?;
    let roles = ContainerRoles::from_file(file);
    let targets = quantizable_targets(&index, args.tensors.as_deref(), &roles)?;

    let methods_raw = match &args.methods {
        Some(raw) => raw.clone(),
        None => {
            if targets.iter().any(|(_, info)| info.shape.len() == 3) {
                "tc2-64,tc3-64,nq4-32,nq4-64,k6,q8".to_string()
            } else {
                "tc2-64,tc3-64,nq4-32,nq4-64,k4,k6,q8".to_string()
            }
        }
    };
    let mut methods: Vec<QuantMethod> = Vec::new();
    for raw in methods_raw.split(',') {
        let raw = raw.trim();
        if raw.is_empty() {
            continue;
        }
        methods.push(parse_quant_method(raw)?);
    }
    if methods.is_empty() {
        return Err("probe: no methods given".into());
    }
    let method_names: Vec<String> = methods.iter().map(|m| m.name.clone()).collect();
    if args.score == "kl" {
        return crate::probe_kl::run(
            &model_path,
            &text_files,
            corpus_preset,
            &methods,
            &args,
            out.as_deref().ok_or("probe: missing output")?,
        );
    }
    let captured;
    let mut _spool_guard: Option<SpoolDirGuard> = None;
    let (samples, ran) = if let Some(path) = &args.capture_in {
        let (samples, ran, rows) =
            Samples::read(path, capture::model_id(&set, &model_path)?, &targets)
                .map_err(|err| -> Box<dyn std::error::Error> { err })?;
        args.rows = rows;
        (samples, ran)
    } else {
        let spool_dir = if let Some(cal_path) = args.calibration_out.as_deref() {
            let guard = SpoolDirGuard::create_near(Some(cal_path))?;
            let dir = guard.path.clone();
            _spool_guard = Some(guard);
            Some(dir)
        } else {
            None
        };
        let ran;
        (captured, ran) = collect_with_mode(
            &args,
            &model_path,
            file,
            &text_files,
            corpus_preset,
            &targets,
            args.calibration_out.is_some(),
            spool_dir.as_deref(),
            false,
        )?;
        let samples = Samples::collect(&captured, &targets);
        if samples.inputs.is_empty() {
            return Err("probe: no matching activations".into());
        }
        if let Some(path) = &args.capture_out {
            samples
                .write(path, capture::model_id(&set, &model_path)?, ran, args.rows)
                .map_err(|err| -> Box<dyn std::error::Error> { err })?;
            println!("{}", path.display());
        }
        write_statistics(&args, &captured, &samples)?;
        _spool_guard = None;
        (samples, ran)
    };
    let Some(out) = out else {
        return Ok(());
    };
    let stacks = targets
        .iter()
        .filter(|(name, info)| info.shape.len() == 3 && samples.inputs.contains_key(name))
        .count();
    eprintln!(
        "probe: scoring {} matrices and {stacks} expert stacks on CPU",
        samples.inputs.len() - stacks
    );
    let start = std::time::Instant::now();
    let mut stack_index = 0;
    let statistics = Statistics {
        importance: match args.importance.as_deref() {
            Some(path) => Some(
                crate::importance::read(path)
                    .map_err(|err| -> Box<dyn std::error::Error> { err })?,
            ),
            None => None,
        },
        calibration: match args.calibration.as_deref() {
            Some(path) => Some(
                Calibration::open(path, args.damp, args.act_order)
                    .map_err(|err| -> Box<dyn std::error::Error> { err })?,
            ),
            None => None,
        },
    };

    let calibration = statistics
        .calibration
        .as_ref()
        .filter(|_| methods.iter().any(|m| matches!(m.family, 'n' | 't' | 'c')));
    let store = Store {
        set: &set,
        data_sections: &data_sections,
    };
    let mut tc_cuda = if methods.iter().any(|m| m.family == 'c') {
        Some(TcCudaState::from_backend(&args.backend)?)
    } else {
        None
    };
    let mut results: Vec<Option<Result<Scored, ProbeError>>> =
        (0..targets.len()).map(|_| None).collect();
    let mut rank2_targets: Vec<(String, TensorInfo)> = Vec::new();
    let mut rank2_indices: Vec<usize> = Vec::new();
    for (index, (name, info)) in targets.iter().enumerate() {
        if info.shape.len() == 3 {
            if samples.inputs.contains_key(name) {
                stack_index += 1;
                eprintln!(
                    "probe: scoring {name} ({stack_index}/{stacks} stacks, {:.1}s elapsed)",
                    start.elapsed().as_secs_f32()
                );
            }
            results[index] = Some(score_stacked(
                name,
                info,
                &samples,
                &methods,
                &statistics,
                &store,
                args.probe_experts,
                tc_cuda.as_mut(),
            ));
        } else {
            rank2_targets.push((name.clone(), info.clone()));
            rank2_indices.push(index);
        }
    }
    eprintln!(
        "probe: scoring dense matrices ({:.1}s elapsed)",
        start.elapsed().as_secs_f32()
    );
    let rank2_scored =
        crate::importance::map_by_source(&rank2_targets, calibration, |_, name, info| {
            score(name, info, &samples, &methods, &statistics, &store)
        });
    for (slot, result) in rank2_indices.into_iter().zip(rank2_scored) {
        results[slot] = Some(result);
    }
    let scored: Vec<Result<Scored, ProbeError>> = results
        .into_iter()
        .map(|result| result.expect("every target scored"))
        .collect();
    drop(statistics);

    let mut rows_out: Vec<Row> = Vec::new();
    let mut probed = 0usize;
    let mut skipped: Vec<String> = Vec::new();
    let mut off_route: Vec<String> = Vec::new();
    let mut unseen = 0usize;
    for result in scored {
        let scored = result.map_err(|err| -> Box<dyn std::error::Error> { err })?;
        match scored {
            Scored::Unseen => unseen += 1,
            Scored::Skipped(note) => skipped.push(note),
            Scored::Probed {
                row,
                off_route: tier,
            } => {
                if tier {
                    off_route.push(row.name.clone());
                }
                rows_out.push(row);
                probed += 1;
            }
        }
    }

    if rows_out.is_empty() {
        return Err("probe: no captured activations match a float weight tensor".into());
    }
    if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let (stage, mut output) = crate::staged::StagedOutput::create(&out)?;
    std::io::Write::write_all(
        &mut output,
        table_json(
            &model_path,
            &args,
            &method_names,
            &rows_out,
            &skipped,
            &off_route,
            ran,
        )
        .as_bytes(),
    )?;
    drop(output);
    stage.commit()?;
    eprintln!(
        "probe: scoring finished in {:.1}s",
        start.elapsed().as_secs_f32()
    );

    eprintln!(
        "probe: {probed}/{} tensors, at most {} rows each, {ran} tokens, {} on off-route rows, {} skipped, {unseen} never reached",
        targets.len(),
        args.rows,
        off_route.len(),
        skipped.len()
    );
    for note in &skipped {
        eprintln!("probe: skipped {note}");
    }
    println!("{}", out.display());
    Ok(())
}

/// Resolves `--backend` into `(try_cuda, allow_cpu_fallback)`.
pub(crate) fn resolve_backend(requested: &str) -> Result<(bool, bool), String> {
    match requested {
        "cpu" => Ok((false, false)),
        "cuda" => {
            #[cfg(feature = "cuda")]
            {
                Ok((true, false))
            }
            #[cfg(not(feature = "cuda"))]
            {
                Err("probe: --backend cuda requires a CUDA build (just build-cuda)".into())
            }
        }
        "auto" => {
            #[cfg(feature = "cuda")]
            {
                Ok((true, true))
            }
            #[cfg(not(feature = "cuda"))]
            {
                Ok((false, false))
            }
        }
        other => Err(format!("probe: unsupported backend {other:?}")),
    }
}

#[allow(clippy::too_many_arguments)]
fn collect_with_mode(
    args: &ProbeArgs,
    model_path: &std::path::Path,
    file: &File,
    text_files: &[PathBuf],
    corpus_preset: Option<CorpusPreset>,
    targets: &[(String, TensorInfo)],
    collect_moments: bool,
    spool_dir: Option<&std::path::Path>,
    force_spool: bool,
) -> Result<(taps::Captured, usize), Box<dyn std::error::Error>> {
    let (try_cuda, allow_fallback) = resolve_backend(&args.backend)?;
    let _ = allow_fallback;

    let context = if args.chunk == 0 {
        args.tokens
    } else {
        args.chunk.min(args.tokens)
    };
    let capture_label = if try_cuda { "cuda" } else { "cpu" };
    eprintln!(
        "probe: loading {} for {} capture",
        model_path.display(),
        capture_label
    );
    let load_opts = LoadOptions {
        build_quant_cache: !try_cuda,
        cache_q8: false,
        cache_type: if try_cuda { KvDtype::F16 } else { KvDtype::F32 },
        ..LoadOptions::default()
    };
    let paths = TokenizerPaths {
        tokenizer_json: args.tokenizer_json.clone(),
        tokenizer_config: args.tokenizer_config.clone(),
        tiktoken_model: args.tiktoken_model.clone(),
        tekken_json: args.tekken_json.clone(),
    };
    let prepared = prepare_model(
        BackendRequest {
            model: model_path,
            tokenizer_paths: &paths,
            backend: "cpu",
            max_context: Some(context.saturating_add(8)),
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
        &load_opts,
    )?;
    let windows = load_probe_windows(
        file,
        &prepared.tokenizer,
        &paths,
        text_files,
        corpus_preset,
        args.tokens,
    )
    .map_err(|err| -> Box<dyn std::error::Error> { err })?;

    let hidden = read_hidden_size(file);
    let hessian_cap = match args.expert_hessian_max_bytes.as_deref() {
        Some(raw) => crate::parse_byte_size(raw).map_err(|err| format!("probe: {err}"))?,
        None => default_expert_hessian_cap(),
    };
    let mut instance = match prepared.engine {
        Engine::Cpu(instance) => *instance,
        #[cfg(feature = "cuda")]
        Engine::Cuda(_) => unreachable!("probe inspects the instance before device upload"),
        #[cfg(feature = "metal")]
        Engine::Metal(_) => unreachable!("probe inspects the instance before device upload"),
        #[cfg(feature = "vulkan")]
        Engine::Vulkan(_) => unreachable!("probe inspects the instance before device upload"),
    };
    let reachable_weights: HashSet<String> = instance
        .weight_slots()
        .iter()
        .map(|slot| slot.weight.name().to_string())
        .collect();
    let mut reachable_stacked: HashSet<String> = HashSet::new();
    for (name, info) in targets {
        if info.shape.len() == 3 && !instance.stacked_slots_named(name).is_empty() {
            reachable_stacked.insert(name.clone());
        }
    }
    let mut wanted: Vec<String> = Vec::new();
    let mut dense_hessian_estimate: u64 = 0;
    let mut stacked_specs: Vec<StackedTapSpec> = Vec::new();
    let mut hessian_used: u64 = 0;
    let mut capture_used: u64 = 0;
    let mut pending_down: Vec<(String, usize, usize, usize)> = Vec::new();
    for (name, info) in targets {
        if let [experts, _rows, cols] = info.shape.as_slice() {
            if !reachable_stacked.contains(name) {
                continue;
            }
            let rows_per_expert = match args.expert_rows {
                Some(rows) => rows.max(1),
                None => args.rows.min((1024usize / (*experts).max(1)).max(4)).max(1),
            };
            let gate_up = stacked_is_gate_up(name, *cols, hidden);
            if collect_moments && !gate_up {
                pending_down.push((name.clone(), *experts, *cols, rows_per_expert));
                continue;
            }
            check_stacked_capture(
                name,
                *experts,
                *cols,
                rows_per_expert,
                &mut capture_used,
                hessian_cap,
            )?;
            let moment_mode = if collect_moments {
                let estimate = pooled_hessian_bytes(*cols).unwrap_or(u64::MAX);
                if hessian_used
                    .checked_add(estimate)
                    .is_some_and(|total| total <= hessian_cap)
                {
                    hessian_used += estimate;
                    StackedMomentMode::PooledHessian
                } else {
                    StackedMomentMode::ImportanceOnly
                }
            } else {
                StackedMomentMode::ImportanceOnly
            };
            stacked_specs.push(StackedTapSpec {
                name: name.clone(),
                experts: *experts,
                cols: *cols,
                rows_per_expert,
                moment_mode,
            });
        } else if reachable_weights.contains(name) {
            if let [_, cols] = info.shape.as_slice() {
                let bytes = (*cols as u64)
                    .saturating_mul(*cols as u64)
                    .saturating_mul(8);
                dense_hessian_estimate = dense_hessian_estimate.saturating_add(bytes);
            }
            wanted.push(name.clone());
        }
    }
    for (name, experts, cols, rows_per_expert) in pending_down {
        let mode = if !collect_moments {
            StackedMomentMode::ImportanceOnly
        } else {
            let estimate = packed_hessian_bytes(experts, cols).unwrap_or(u64::MAX);
            let fits = hessian_used
                .checked_add(estimate)
                .is_some_and(|total| total <= hessian_cap);
            let mode = choose_down_moment_mode(
                &args.expert_calibration,
                fits,
                &name,
                estimate,
                hessian_cap,
            )?;
            if mode == StackedMomentMode::PerExpertHessian {
                hessian_used += estimate;
            }
            mode
        };
        check_stacked_capture(
            &name,
            experts,
            cols,
            rows_per_expert,
            &mut capture_used,
            hessian_cap,
        )?;
        stacked_specs.push(StackedTapSpec {
            name,
            experts,
            cols,
            rows_per_expert,
            moment_mode: mode,
        });
    }

    let (mut model, used_cuda): (Box<dyn mantle_engine::generate::Model>, bool) = if try_cuda {
        #[cfg(feature = "cuda")]
        {
            let cuda_attempt = (|| -> Result<Box<dyn mantle_engine::generate::Model>, Box<dyn std::error::Error>> {
                eprintln!("probe: uploading CUDA projections");
                let cuda_ctx = mantle_cuda::Cuda::new()?;
                let opts = mantle_cuda::DeviceOptions {
                    max_context: context.saturating_add(8),
                    kv_type: mantle_cuda::DeviceKvType::F16,
                    moe_placement: Some(mantle_cuda::MoePlacement::HostOnly),
                    graph_replay: false,
                    ..Default::default()
                };
                let device = mantle_cuda::DeviceModel::from_instance(cuda_ctx, instance, &opts)?;
                if args.capture_precision == "q8" {
                    eprintln!("probe: converting stacked experts to Q8 on CUDA");
                    let (device, layers, bytes) = device.with_q8_capture_experts()?;
                    eprintln!(
                        "probe: {layers} Q8 expert layers on CUDA ({:.2} GiB)",
                        bytes as f64 / 1073741824.0
                    );
                    Ok(Box::new(device))
                } else {
                    eprintln!("probe: routed experts stay on CPU");
                    Ok(Box::new(device))
                }
            })();
            match cuda_attempt {
                Ok(device) => (device, true),
                Err(err) if allow_fallback => {
                    eprintln!("probe: CUDA unavailable ({err}); falling back to CPU");
                    let cpu_opts = LoadOptions {
                        build_quant_cache: true,
                        cache_q8: false,
                        cache_type: KvDtype::F32,
                        ..LoadOptions::default()
                    };
                    let cpu_prepared = prepare_model(
                        BackendRequest {
                            model: model_path,
                            tokenizer_paths: &paths,
                            backend: "cpu",
                            max_context: Some(context.saturating_add(8)),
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
                        &cpu_opts,
                    )?;
                    let cpu_instance = match cpu_prepared.engine {
                        Engine::Cpu(inst) => *inst,
                        Engine::Cuda(_) => unreachable!("CPU fallback returned CUDA"),
                        #[cfg(feature = "metal")]
                        Engine::Metal(_) => unreachable!("CPU fallback returned Metal"),
                        #[cfg(feature = "vulkan")]
                        Engine::Vulkan(_) => unreachable!("CPU fallback returned Vulkan"),
                    };
                    (Box::new(Runner::load(cpu_instance)?), false)
                }
                Err(err) => return Err(err),
            }
        }
        #[cfg(not(feature = "cuda"))]
        {
            (Box::new(Runner::load(instance)?), false)
        }
    } else {
        (Box::new(Runner::load(instance)?), false)
    };
    let moment_capture = if !collect_moments {
        taps::MomentCapture::None
    } else if let Some(dir) = spool_dir
        && (force_spool || dense_hessian_estimate > DENSE_HESSIAN_IN_MEMORY_CAP)
    {
        eprintln!(
            "probe: streaming dense activations to {} (avoiding {:.2} GiB of simultaneous Hessians in RAM)",
            dir.display(),
            dense_hessian_estimate as f64 / 1073741824.0
        );
        taps::MomentCapture::Spool(dir.to_path_buf())
    } else {
        taps::MomentCapture::InMemory
    };
    let session =
        taps::begin_with_moment_capture(&wanted, &stacked_specs, args.rows, moment_capture);
    let total: usize = windows.iter().map(|w| w.len() - 1).sum();
    let mut ran = 0usize;
    let start = std::time::Instant::now();
    eprintln!("probe: capturing {total} tokens");
    for window in &windows {
        let prompt = &window[..window.len() - 1];
        let chunk = if args.chunk == 0 {
            prompt.len()
        } else {
            args.chunk
        };
        for sequence in prompt.chunks(chunk) {
            model.reset();
            // Bound device scratch without resetting KV between batches.
            for batch in sequence.chunks(if used_cuda { 256 } else { sequence.len() }) {
                model.prefill(batch)?;
                ran += batch.len();
                eprintln!(
                    "probe: captured {ran}/{total} tokens in {:.1}s",
                    start.elapsed().as_secs_f32()
                );
            }
        }
    }
    let captured = session.finish();
    drop(model);
    if let Some(err) = captured.spool_error() {
        return Err(format!("probe: activation spool failed: {err}").into());
    }
    if captured.is_empty()
        && captured.spooled_moment_names().is_empty()
        && captured.stacked_names().is_empty()
    {
        return Err(
            "probe: no activations were captured; the model path is not instrumented".into(),
        );
    }
    Ok((captured, ran))
}

fn write_statistics(
    args: &ProbeArgs,
    captured: &taps::Captured,
    samples: &Samples<'_>,
) -> Result<(), Box<dyn std::error::Error>> {
    let importance_out = &samples.importance;
    if let Some(path) = &args.importance_out {
        crate::importance::write_map(path, importance_out)
            .map_err(|err| -> Box<dyn std::error::Error> { err })?;
        println!("{}", path.display());
    }
    if let Some(path) = &args.calibration_out {
        let moments: BTreeMap<String, _> = importance_out
            .keys()
            .filter_map(|name| Some((name.clone(), Arc::clone(captured.moments(name)?))))
            .collect();
        let spooled: BTreeMap<String, _> = importance_out
            .keys()
            .filter_map(|name| Some((name.clone(), Arc::clone(captured.spooled_moments(name)?))))
            .collect();
        let stacked: BTreeMap<String, &mantle_engine::taps::CapturedStacked> = importance_out
            .keys()
            .filter_map(|name| captured.stacked(name).map(|stack| (name.clone(), stack)))
            .collect();
        let missing = importance_out
            .keys()
            .filter(|name| {
                !moments.contains_key(*name)
                    && !spooled.contains_key(*name)
                    && !stacked.contains_key(*name)
            })
            .count();
        if missing > 0 {
            eprintln!(
                "probe: {missing} tensors have no calibration statistics (their input did not match the tensor they were fused with)"
            );
        }
        crate::importance::write_calibration_with_spooled(path, &moments, &spooled, &stacked)
            .map_err(|err| -> Box<dyn std::error::Error> { err })?;
        println!("{}", path.display());
    }

    Ok(())
}

type ProbeError = Box<dyn std::error::Error + Send + Sync>;

/// Activation statistics from other runs that the candidates are coded with,
/// as `quantize` would use them.
struct Statistics {
    importance: Option<HashMap<String, ImportanceTensor>>,
    calibration: Option<Calibration>,
}

/// Where the source tensors are read from.
#[derive(Clone, Copy)]
struct Store<'a> {
    set: &'a ContainerSet,
    data_sections: &'a [Option<mcf::Section>],
}

impl Store<'_> {
    fn read(&self, name: &str, info: &TensorInfo) -> Result<Vec<f32>, ProbeError> {
        let shard = self.set.shard(info.shard_index)?;
        let section = self
            .data_sections
            .get(info.shard_index as usize)
            .and_then(Option::as_ref)
            .ok_or("probe: missing tensor data section")?;
        Ok(crate::quantize::read_tensor_f32(
            shard, info, name, section,
        )?)
    }

    fn read_expert_slices(
        &self,
        name: &str,
        info: &TensorInfo,
        rows_per_expert: usize,
        cols: usize,
        selected: &[usize],
    ) -> Result<Vec<Vec<f32>>, ProbeError> {
        let shard = self.set.shard(info.shard_index)?;
        let section = self
            .data_sections
            .get(info.shard_index as usize)
            .and_then(Option::as_ref)
            .ok_or("probe: missing tensor data section")?;
        validate_payload(info, name, section)?;
        let slice_elems = rows_per_expert * cols;
        if let Some(format) = match info.dtype {
            mcf::DType::NVFP4 => Some(mcf::ExpertFormat::NvFp4),
            mcf::DType::MXFP8 => Some(mcf::ExpertFormat::MxFp8),
            mcf::DType::MXFP4 => Some(mcf::ExpertFormat::MxFp4),
            _ => None,
        } {
            let raw = shard.read_range(info.data_off, info.data_size)?;
            let layout = mcf::native_experts_layout(format, &shape_as_u64(&info.shape), raw.len())?;
            let mut out = Vec::with_capacity(selected.len());
            for &expert in selected {
                let mut slice = vec![0.0f32; slice_elems];
                mcf::decode_native_expert_slice_to_f32(&raw, &layout, expert, &mut slice)?;
                out.push(slice);
            }
            return Ok(out);
        }
        if matches!(
            info.dtype,
            mcf::DType::F32 | mcf::DType::BF16 | mcf::DType::F16
        ) {
            let elem_bytes = info
                .dtype
                .element_size()
                .ok_or("probe: float dtype missing element size")?;
            let slice_bytes = slice_elems
                .checked_mul(elem_bytes)
                .ok_or("probe: expert slice byte size overflows")?;
            let mut out = Vec::with_capacity(selected.len());
            for &expert in selected {
                let off = info
                    .data_off
                    .checked_add((expert * slice_bytes) as u64)
                    .ok_or("probe: expert slice offset overflows")?;
                let raw = shard.read_range(off, slice_bytes as u64)?;
                let vals = match info.dtype {
                    mcf::DType::F32 => raw
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .take(slice_elems)
                        .map(|c| f32::from_le_bytes(*c))
                        .collect(),
                    mcf::DType::BF16 => raw
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .take(slice_elems)
                        .map(|c| mcf::bf16_to_f32(u16::from_le_bytes(*c)))
                        .collect(),
                    mcf::DType::F16 => raw
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .take(slice_elems)
                        .map(|c| mcf::fp16_to_f32(u16::from_le_bytes(*c)))
                        .collect(),
                    _ => unreachable!(),
                };
                out.push(vals);
            }
            return Ok(out);
        }
        let source = crate::quantize::read_tensor_f32(shard, info, name, section)?;
        Ok(selected
            .iter()
            .map(|&expert| source[expert * slice_elems..(expert + 1) * slice_elems].to_vec())
            .collect())
    }
}

/// One tensor's outcome.
enum Scored {
    /// The forward never consumed it.
    Unseen,
    /// It can't be scored, and why.
    Skipped(String),
    Probed {
        row: Row,
        off_route: bool,
    },
}

/// Quantises one 2-D tensor with each method and measures the output error over
/// its captured rows.
fn score(
    name: &str,
    info: &TensorInfo,
    samples: &Samples<'_>,
    methods: &[QuantMethod],
    statistics: &Statistics,
    store: &Store<'_>,
) -> Result<Scored, ProbeError> {
    let Some(tensor) = samples.inputs.get(name) else {
        return Ok(Scored::Unseen);
    };
    let tensor_rows = info.shape[0];
    let cols = info.shape[1];
    let tensor = &tensor[0];
    let n = tensor.values.len() / cols;
    let source = store.read(name, info)?;
    if source.len() != tensor_rows * cols {
        return Ok(Scored::Skipped(format!(
            "{name}: source has the wrong element count"
        )));
    }
    let supplied = match statistics
        .importance
        .as_ref()
        .and_then(|vectors| vectors.get(name))
    {
        Some(tensor) if tensor.slices != 1 => {
            return Err(format!(
                "{name}: importance has {} slices, the tensor is 2-D",
                tensor.slices
            )
            .into());
        }
        Some(tensor) => tensor.slice(0),
        None => None,
    };
    if let Some(vector) = supplied
        && vector.len() != cols
    {
        return Err(format!(
            "{name}: importance has {} columns, the tensor {cols}",
            vector.len()
        )
        .into());
    }
    let reference = matvec_rows(&source, tensor_rows, cols, &tensor.values, n);
    let denominator: f64 = reference
        .iter()
        .map(|v| f64::from(*v) * f64::from(*v))
        .sum();
    if denominator == 0.0 {
        return Ok(Scored::Skipped(format!(
            "{name}: the reference output is all zeros"
        )));
    }

    let importance = &samples.importance[name].values;
    let factor = match &statistics.calibration {
        Some(calibration) if methods.iter().any(|m| matches!(m.family, 'n' | 't')) => {
            calibration.factor_slice(name, 0, cols)?
        }
        _ => None,
    };
    let factor_tc = match &statistics.calibration {
        Some(calibration) if methods.iter().any(|m| m.family == 'c') => {
            calibration.factor_fwht64_slice(name, 0, cols)?
        }
        _ => None,
    };
    let derived = match (&statistics.importance, &factor) {
        (Some(_), _) => None,
        (None, Some(factor)) => normalised(factor.diag()),
        (None, None) => normalised(importance),
    };
    let weighting = supplied.or(derived.as_deref());
    let mut candidates = Vec::with_capacity(methods.len());
    for method in methods {
        let method_factor = if method.family == 'c' {
            factor_tc.as_deref()
        } else {
            factor.as_deref()
        };
        if method.keep {
            candidates.push((
                method.name.clone(),
                Candidate {
                    bytes: info.data_size,
                    abs_mse: 0.0,
                    rel_mse: 0.0,
                },
            ));
            continue;
        }
        let (payload, _min_clip, _max_clip) = quantize_tensor_with_tc_cuda(
            name,
            source.as_slice(),
            tensor_rows,
            cols,
            method,
            None,
            None,
            weighting,
            method_factor,
            None,
        )?;
        let bytes = payload.len() as u64;
        let decoded = decode_payload(&payload, method, tensor_rows, cols)?;
        drop(payload);
        let output = matvec_rows(&decoded, tensor_rows, cols, &tensor.values, n);
        let mut error = 0.0f64;
        for (got, want) in output.iter().zip(reference.iter()) {
            let delta = f64::from(*got) - f64::from(*want);
            error += delta * delta;
        }
        let elements = (output.len().max(1)) as f64;
        candidates.push((
            method.name.clone(),
            Candidate {
                bytes,
                abs_mse: error / elements,
                rel_mse: error / denominator,
            },
        ));
    }
    Ok(Scored::Probed {
        row: Row {
            name: name.to_string(),
            shape: None,
            rows: tensor_rows,
            cols,
            candidates,
        },
        off_route: tensor.calls == 0,
    })
}

fn select_probe_experts(inputs: &[capture::Input<'_>], limit: usize) -> Vec<usize> {
    let mut active: Vec<usize> = inputs
        .iter()
        .enumerate()
        .filter_map(|(expert, input)| (!input.values.is_empty()).then_some(expert))
        .collect();
    if limit > 0 && active.len() > limit {
        active.sort_by(|&a, &b| {
            inputs[b]
                .calls
                .cmp(&inputs[a].calls)
                .then_with(|| a.cmp(&b))
        });
        active.truncate(limit);
        active.sort_unstable();
    }
    active
}

/// Quantises a bounded sample of active experts from a rank-3 stacked expert
/// tensor with each stacked method and measures call-weighted per-expert
/// output error while reporting full-stack byte sizes.
#[allow(clippy::too_many_arguments)]
fn score_stacked(
    name: &str,
    info: &TensorInfo,
    samples: &Samples<'_>,
    methods: &[QuantMethod],
    statistics: &Statistics,
    store: &Store<'_>,
    probe_experts: usize,
    mut tc_cuda: Option<&mut TcCudaState>,
) -> Result<Scored, ProbeError> {
    let &[experts, rows_per_expert, cols] = info.shape.as_slice() else {
        return Ok(Scored::Skipped(format!(
            "{name}: expected a rank-3 stacked expert shape"
        )));
    };
    let Some(inputs) = samples.inputs.get(name) else {
        return Ok(Scored::Unseen);
    };
    let allowed: Vec<&QuantMethod> = methods
        .iter()
        .filter(|method| method.keep || mcf::is_stacked_quant_dtype(method.dtype))
        .collect();
    if allowed.is_empty() {
        return Ok(Scored::Skipped(format!(
            "{name}: rank-3 stacked expert requires nq*/tq*/tc*"
        )));
    }
    let selected = select_probe_experts(inputs, probe_experts);
    if selected.is_empty() {
        return Ok(Scored::Skipped(format!(
            "{name}: no captured activation rows"
        )));
    }
    let supplied = statistics
        .importance
        .as_ref()
        .and_then(|vectors| vectors.get(name));
    if let Some(imp) = supplied
        && (imp.slices != experts || imp.cols != cols)
    {
        return Err(format!(
            "{name}: importance is [{} slices x {} cols], the tensor [{experts} x {cols}]",
            imp.slices, imp.cols
        )
        .into());
    }

    let expert_slices = store.read_expert_slices(name, info, rows_per_expert, cols, &selected)?;
    let slice_elems = rows_per_expert * cols;
    let mut reference_outputs: Vec<Vec<f32>> = Vec::with_capacity(selected.len());
    let mut off_route_any = false;
    for (slot, &expert) in selected.iter().enumerate() {
        let rows = inputs[expert].values.as_ref();
        if inputs[expert].calls == 0 {
            off_route_any = true;
        }
        if expert_slices[slot].len() != slice_elems {
            return Ok(Scored::Skipped(format!(
                "{name}: source has the wrong element count"
            )));
        }
        let n = rows.len() / cols;
        reference_outputs.push(matvec_rows(
            &expert_slices[slot],
            rows_per_expert,
            cols,
            rows,
            n,
        ));
    }

    let cal_ref = statistics.calibration.as_ref();
    let shared_cal = match cal_ref {
        Some(cal) if cal.has_shared_factor(name) => Some(cal),
        _ => None,
    };
    let shared_nt = match shared_cal {
        Some(cal) if allowed.iter().any(|m| matches!(m.family, 'n' | 't')) => {
            cal.factor_slice(name, 0, cols)?
        }
        _ => None,
    };
    let shared_tc = match shared_cal {
        Some(cal) if allowed.iter().any(|m| m.family == 'c') => {
            cal.factor_fwht64_slice(name, 0, cols)?
        }
        _ => None,
    };
    let shape_u64_vec = shape_as_u64(&info.shape);
    let mut candidates = Vec::with_capacity(allowed.len());
    for method in allowed {
        let bytes = if method.keep {
            info.data_size
        } else {
            mcf::expected_tensor_size(&shape_u64_vec, method.dtype)?
        };
        if method.keep {
            candidates.push((
                method.name.clone(),
                Candidate {
                    bytes,
                    abs_mse: 0.0,
                    rel_mse: 0.0,
                },
            ));
            continue;
        }

        let mut weighted_err = 0f64;
        let mut weighted_ref = 0f64;
        let mut weight_sum = 0f64;
        for (slot, &expert) in selected.iter().enumerate() {
            let per_expert_factor = if method.family == 'c' {
                match (&shared_tc, cal_ref) {
                    (Some(shared), _) => Some(Arc::clone(shared)),
                    (None, Some(cal)) => cal.factor_fwht64_slice(name, expert, cols)?,
                    _ => None,
                }
            } else if matches!(method.family, 'n' | 't') {
                match (&shared_nt, cal_ref) {
                    (Some(shared), _) => Some(Arc::clone(shared)),
                    (None, Some(cal)) => cal.factor_slice(name, expert, cols)?,
                    _ => None,
                }
            } else {
                None
            };
            let imp_slice = supplied.and_then(|imp| imp.slice(expert));
            let own_imp = match (imp_slice, &per_expert_factor) {
                (None, Some(factor)) => normalised(factor.diag()),
                (None, None) => samples
                    .importance
                    .get(name)
                    .and_then(|imp| imp.slice(expert))
                    .and_then(normalised),
                _ => None,
            };
            let (payload, _, _) = quantize_tensor_with_tc_cuda(
                name,
                expert_slices[slot].as_slice(),
                rows_per_expert,
                cols,
                method,
                None,
                None,
                imp_slice.or(own_imp.as_deref()),
                per_expert_factor.as_deref(),
                tc_cuda.as_deref_mut(),
            )?;
            let decoded = decode_payload(&payload, method, rows_per_expert, cols)?;
            drop(payload);
            let rows = inputs[expert].values.as_ref();
            let n = rows.len() / cols;
            let output = matvec_rows(&decoded, rows_per_expert, cols, rows, n);
            let reference = &reference_outputs[slot];
            let mut error = 0f64;
            let mut ref_sum = 0f64;
            for (got, want) in output.iter().zip(reference.iter()) {
                let delta = f64::from(*got) - f64::from(*want);
                error += delta * delta;
                ref_sum += f64::from(*want) * f64::from(*want);
            }
            let elements = output.len().max(1) as f64;
            let w = inputs[expert].calls.max(1) as f64;
            weighted_err += w * (error / elements);
            weighted_ref += w * (ref_sum / elements);
            weight_sum += w;
        }
        let denominator = weight_sum.max(1e-12);
        let abs_mse = weighted_err / denominator;
        let rel_mse = if weighted_ref > 0.0 {
            weighted_err / weighted_ref
        } else {
            0.0
        };
        candidates.push((
            method.name.clone(),
            Candidate {
                bytes,
                abs_mse,
                rel_mse,
            },
        ));
    }

    Ok(Scored::Probed {
        row: Row {
            name: name.to_string(),
            shape: Some(info.shape.clone()),
            rows: experts * rows_per_expert,
            cols,
            candidates,
        },
        off_route: off_route_any,
    })
}

fn choose_down_moment_mode(
    requested: &str,
    fits: bool,
    name: &str,
    estimate: u64,
    cap: u64,
) -> Result<StackedMomentMode, String> {
    match requested {
        "none" => Ok(StackedMomentMode::ImportanceOnly),
        "auto" => Ok(if fits {
            StackedMomentMode::PerExpertHessian
        } else {
            StackedMomentMode::ImportanceOnly
        }),
        "per-expert" => {
            if fits {
                Ok(StackedMomentMode::PerExpertHessian)
            } else {
                Err(format!(
                    "probe: --expert-calibration per-expert needs {estimate} bytes for {name}, exceeding the {cap}-byte Hessian cap; raise --expert-hessian-max-bytes or use auto"
                ))
            }
        }
        _ => Ok(StackedMomentMode::ImportanceOnly),
    }
}

fn stacked_is_gate_up(name: &str, cols: usize, hidden: Option<usize>) -> bool {
    if name.contains("down_proj")
        || name.contains("w2_weight")
        || name.ends_with(".experts.w2.weight")
    {
        return false;
    }
    if name.contains("gate_up")
        || name.contains("w13_weight")
        || name.ends_with(".experts.w1.weight")
    {
        return true;
    }
    hidden.is_some_and(|hidden| cols == hidden)
}

fn packed_hessian_bytes(experts: usize, cols: usize) -> Option<u64> {
    let per = cols.checked_mul(cols.checked_add(1)?)? / 2;
    let per_bytes = per.checked_mul(4)? as u64;
    (experts as u64).checked_mul(per_bytes)
}

fn stacked_capture_bytes(experts: usize, cols: usize, rows_per_expert: usize) -> Option<u64> {
    let rows = (experts as u64)
        .checked_mul(rows_per_expert as u64)?
        .checked_mul(cols as u64)?
        .checked_mul(4)?;
    let rows_both = rows.checked_mul(2)?;
    let sums = (experts as u64).checked_mul(cols as u64)?.checked_mul(16)?;
    let metadata = (experts as u64).checked_mul(256)?;
    rows_both.checked_add(sums)?.checked_add(metadata)
}

fn check_stacked_capture(
    name: &str,
    experts: usize,
    cols: usize,
    rows_per_expert: usize,
    used: &mut u64,
    cap: u64,
) -> Result<(), Box<dyn std::error::Error>> {
    let estimate = stacked_capture_bytes(experts, cols, rows_per_expert)
        .ok_or_else(|| format!("probe: {name}: stacked capture size overflow"))?;
    let total = used
        .checked_add(estimate)
        .ok_or_else(|| format!("probe: {name}: stacked capture size overflow"))?;
    if total > cap {
        return Err(format!(
            "probe: stacked capture needs {total} bytes, exceeding the {cap}-byte capture cap; lower --rows or --expert-rows"
        )
        .into());
    }
    *used = total;
    Ok(())
}

fn pooled_hessian_bytes(cols: usize) -> Option<u64> {
    let square = cols.checked_mul(cols)?.checked_mul(8)? as u64;
    let pending = 256u64.checked_mul(cols as u64)?.checked_mul(4)?;
    square.checked_add(pending)
}

fn default_expert_hessian_cap() -> u64 {
    const MAX_CAP: u64 = 16 * 1024 * 1024 * 1024;
    let available = std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|text| {
            text.lines().find_map(|line| {
                let rest = line.strip_prefix("MemAvailable:")?;
                let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
                kb.checked_mul(1024)
            })
        });
    match available {
        Some(bytes) => (bytes / 2).min(MAX_CAP),
        None => MAX_CAP,
    }
}

fn read_hidden_size(file: &File) -> Option<usize> {
    let bytes = file
        .read_metadata_section(SectionType::HF_CONFIG_JSON)
        .ok()??;
    let mut cfg = mantle_engine::load_hf_config_bytes(&bytes).ok()?;
    let _ = mantle_engine::detect_arch(&mut cfg);
    (cfg.hidden_size > 0).then_some(cfg.hidden_size as usize)
}

/// Loads calibration windows from text files, or renders the built-in corpus
/// when no text file was supplied.
pub(crate) fn load_probe_windows(
    file: &File,
    tokenizer: &Tokenizer,
    paths: &TokenizerPaths,
    text_files: &[PathBuf],
    corpus: Option<CorpusPreset>,
    total_tokens: usize,
) -> Result<Vec<Vec<i32>>, Box<dyn std::error::Error + Send + Sync>> {
    if !text_files.is_empty() {
        return load_token_windows(text_files, tokenizer, total_tokens);
    }
    let preset = corpus.unwrap_or(CorpusPreset::Mixed);
    let text = render_corpus_for_container(file, paths, tokenizer, preset)
        .map_err(|err| -> Box<dyn std::error::Error + Send + Sync> { err.to_string().into() })?;
    let tokens = encode(tokenizer, &text)
        .map_err(|err| -> Box<dyn std::error::Error + Send + Sync> { err.to_string().into() })?;
    if tokens.len() < 2 {
        return Err("probe: built-in corpus has fewer than two tokens".into());
    }
    let quota = total_tokens.max(1);
    Ok(vec![tokens[..tokens.len().min(quota + 1)].to_vec()])
}

/// Tokenises one or more calibration text files with equal per-file token
/// quotas (`sum <= total_tokens`), returning one independent window per file
/// (each with `quota + 1` tokens so the final token acts as the target for
/// KL scoring).
pub(crate) fn load_token_windows(
    files: &[PathBuf],
    tokenizer: &mantle_tokenizer::Tokenizer,
    total_tokens: usize,
) -> Result<Vec<Vec<i32>>, Box<dyn std::error::Error + Send + Sync>> {
    if files.is_empty() {
        return Err("probe: at least one text file is required".into());
    }
    let n = files.len();
    let base = total_tokens / n;
    let rem = total_tokens % n;
    let mut windows = Vec::with_capacity(n);
    for (idx, path) in files.iter().enumerate() {
        let quota = (base + usize::from(idx < rem)).max(1);
        let text = std::fs::read_to_string(path)?;
        let tokens = encode(tokenizer, &text)
            .map_err(|e| -> Box<dyn std::error::Error + Send + Sync> { e.to_string().into() })?;
        if tokens.len() < 2 {
            return Err(format!(
                "probe: text file {} has fewer than two tokens",
                path.display()
            )
            .into());
        }
        windows.push(tokens[..tokens.len().min(quota + 1)].to_vec());
    }
    Ok(windows)
}

/// The 2-D and rank-3 stacked float tensors `quantize` can act on, sorted by
/// name, narrowed to `filter` (comma-separated names, or prefixes ending in
/// `*`) when given.
pub(crate) fn quantizable_targets(
    index: &TensorIndex<'_>,
    filter: Option<&str>,
    roles: &ContainerRoles,
) -> Result<Vec<(String, TensorInfo)>, Box<dyn std::error::Error>> {
    let wanted: Option<Vec<&str>> = filter.map(|raw| {
        raw.split(',')
            .map(str::trim)
            .filter(|item| !item.is_empty())
            .collect()
    });
    let keep = |name: &str| {
        wanted.as_ref().is_none_or(|items| {
            items.iter().any(|item| match item.strip_suffix('*') {
                Some(prefix) => name.starts_with(prefix),
                None => name == *item,
            })
        })
    };
    let mut targets: Vec<(String, TensorInfo)> = Vec::new();
    for (name, position) in sorted_tensors(index)? {
        let info = tensor_info_at(index, position)?;
        if is_quantizable_dtype(info.dtype) && roles.is_quantizable(name, &info.shape) && keep(name)
        {
            targets.push((name.to_owned(), info));
        }
    }
    if targets.is_empty() {
        return Err("probe: no quantizable float tensors to probe".into());
    }
    Ok(targets)
}

/// `W * X` for the captured rows, row-major `[rows, cols]` activations.
///
/// Captured rows run in parallel, which matters for one large tensor such as an
/// embedding. Each element keeps its serial summation order, so the result is
/// identical to a serial run.
fn matvec_rows(w: &[f32], rows: usize, cols: usize, x: &[f32], n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n * rows];
    out.par_chunks_mut(rows.max(1))
        .take(n)
        .enumerate()
        .for_each(|(r, chunk)| {
            let row = &x[r * cols..(r + 1) * cols];
            for (i, slot) in chunk.iter_mut().enumerate() {
                let weights = &w[i * cols..(i + 1) * cols];
                let mut acc = 0.0f32;
                for (a, b) in weights.iter().zip(row.iter()) {
                    acc += a * b;
                }
                *slot = acc;
            }
        });
    out
}

/// Decodes a payload back to f32 with the same decoder the runtime uses.
fn decode_payload(
    payload: &[u8],
    method: &QuantMethod,
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>, ProbeError> {
    if matches!(method.family, 'u') {
        return Err(format!(
            "probe: method {} needs a codebook to decode; pass it through quantize instead",
            method.name
        )
        .into());
    }
    let mat = QuantMat {
        rows,
        cols,
        dtype: method.dtype,
        raw: payload,
        cache: None,
        packed4x8: None,
    };
    let mut out = vec![0.0f32; rows * cols];
    for row in 0..rows {
        dequantize_row(&mut out[row * cols..(row + 1) * cols], &mat, row)
            .map_err(|message| format!("probe: {message}"))?;
    }
    Ok(out)
}

fn json_escape(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

/// The cost table, as JSON.
fn table_json(
    model: &std::path::Path,
    args: &ProbeArgs,
    methods: &[String],
    rows: &[Row],
    skipped: &[String],
    off_route: &[String],
    tokens: usize,
) -> String {
    let mut out = String::new();
    out.push_str("{\n");
    out.push_str(&format!(
        "  \"model\": \"{}\",\n",
        json_escape(&model.display().to_string())
    ));
    out.push_str(&format!("  \"tokens\": {tokens},\n"));
    out.push_str(&format!("  \"rows\": {},\n", args.rows));
    let quoted: Vec<String> = methods
        .iter()
        .map(|name| format!("\"{}\"", json_escape(name)))
        .collect();
    out.push_str(&format!("  \"methods\": [{}],\n", quoted.join(", ")));
    out.push_str(
        "  \"metric\": \"abs_mse is the per-element layer-output mse; rel_mse divides it by the output energy\",\n",
    );
    out.push_str("  \"tensors\": [\n");
    for (index, row) in rows.iter().enumerate() {
        out.push_str("    {");
        out.push_str(&format!("\"name\": \"{}\", ", json_escape(&row.name)));
        if let Some(shape) = &row.shape {
            let dims: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
            out.push_str(&format!("\"shape\": [{}], ", dims.join(", ")));
        }
        out.push_str(&format!("\"rows\": {}, \"cols\": {}, ", row.rows, row.cols));
        out.push_str("\"candidates\": {");
        let mut by_name: HashMap<&str, &Candidate> = HashMap::new();
        for (method, candidate) in &row.candidates {
            by_name.insert(method.as_str(), candidate);
        }
        let parts: Vec<String> = methods
            .iter()
            .filter_map(|method| {
                let candidate = by_name.get(method.as_str())?;
                Some(format!(
                    "\"{}\": {{\"bytes\": {}, \"abs_mse\": {:.9e}, \"rel_mse\": {:.9e}}}",
                    json_escape(method),
                    candidate.bytes,
                    candidate.abs_mse,
                    candidate.rel_mse
                ))
            })
            .collect();
        out.push_str(&parts.join(", "));
        out.push('}');
        out.push('}');
        if index + 1 != rows.len() {
            out.push(',');
        }
        out.push('\n');
    }
    out.push_str("  ],\n");
    let quote_all = |items: &[String]| {
        items
            .iter()
            .map(|item| format!("\"{}\"", json_escape(item)))
            .collect::<Vec<_>>()
            .join(", ")
    };
    out.push_str(&format!("  \"off_route\": [{}],\n", quote_all(off_route)));
    out.push_str(&format!("  \"skipped\": [{}]\n", quote_all(skipped)));
    out.push_str("}\n");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_per_expert_calibration_errors_instead_of_falling_back() {
        assert_eq!(
            choose_down_moment_mode("none", true, "d", 10, 100).unwrap(),
            StackedMomentMode::ImportanceOnly
        );
        assert_eq!(
            choose_down_moment_mode("auto", true, "d", 10, 100).unwrap(),
            StackedMomentMode::PerExpertHessian
        );
        assert_eq!(
            choose_down_moment_mode("auto", false, "d", 10, 100).unwrap(),
            StackedMomentMode::ImportanceOnly
        );
        assert_eq!(
            choose_down_moment_mode("per-expert", true, "d", 10, 100).unwrap(),
            StackedMomentMode::PerExpertHessian
        );
        let err = choose_down_moment_mode("per-expert", false, "d", 10, 100).unwrap_err();
        assert!(
            err.contains("per-expert") && err.contains("100-byte"),
            "{err}"
        );
    }

    #[test]
    fn stacked_is_gate_up_classifies_mistral5_latent_experts() {
        assert!(stacked_is_gate_up(
            "layers.5.experts.w1.weight",
            1024,
            Some(4096)
        ));
        assert!(!stacked_is_gate_up(
            "layers.5.experts.w2.weight",
            4096,
            Some(4096)
        ));
    }

    #[test]
    fn stacked_capture_plan_is_capped_before_allocating() {
        let mut used = 0;
        assert!(check_stacked_capture("small", 2, 32, 4, &mut used, 1 << 20).is_ok());
        assert!(used > 0);
        let before = used;
        let err = check_stacked_capture("huge", 4096, 64, 8, &mut used, 1 << 20).unwrap_err();
        assert!(err.to_string().contains("capture cap"), "{err}");
        assert_eq!(used, before, "a rejected plan must not consume the cap");
    }

    #[test]
    fn capture_only_accepts_calibration_or_importance_without_capture_out_and_rejects_none() {
        use clap::Parser;

        #[derive(Parser)]
        struct Cli {
            #[command(flatten)]
            args: ProbeArgs,
        }

        let cal_only = Cli::try_parse_from([
            "probe",
            "model.mcf",
            "--capture-only",
            "--calibration-out",
            "cal.safetensors",
        ])
        .expect("parse --capture-only --calibration-out")
        .args;
        assert!(validate_capture_only(&cal_only).is_ok());

        let imp_only = Cli::try_parse_from([
            "probe",
            "model.mcf",
            "--capture-only",
            "--importance-out",
            "imp.safetensors",
        ])
        .expect("parse --capture-only --importance-out")
        .args;
        assert!(validate_capture_only(&imp_only).is_ok());

        let bare = Cli::try_parse_from(["probe", "model.mcf", "--capture-only"])
            .expect("parse bare --capture-only")
            .args;
        let err = validate_capture_only(&bare).expect_err("reject empty --capture-only");
        assert!(
            err.contains("--capture-out")
                && err.contains("--calibration-out")
                && err.contains("--importance-out"),
            "{err}"
        );
    }

    #[test]
    fn select_probe_experts_skips_inactive_and_picks_highest_call_counts() {
        let row = [1.0f32; 4];
        let inputs = vec![
            capture::Input {
                values: std::borrow::Cow::Borrowed(&[]),
                calls: 0,
            },
            capture::Input {
                values: std::borrow::Cow::Borrowed(&row),
                calls: 3,
            },
            capture::Input {
                values: std::borrow::Cow::Borrowed(&row),
                calls: 10,
            },
            capture::Input {
                values: std::borrow::Cow::Borrowed(&[]),
                calls: 0,
            },
            capture::Input {
                values: std::borrow::Cow::Borrowed(&row),
                calls: 10,
            },
            capture::Input {
                values: std::borrow::Cow::Borrowed(&row),
                calls: 0,
            },
        ];

        assert_eq!(select_probe_experts(&inputs, 0), vec![1, 2, 4, 5]);
        assert_eq!(select_probe_experts(&inputs, 2), vec![2, 4]);
        assert_eq!(select_probe_experts(&inputs, 3), vec![1, 2, 4]);
    }

    #[test]
    fn score_stacked_reports_full_stack_bytes_when_sampling_subset_of_experts() {
        let dir = std::env::temp_dir().join(format!("mantle-probe-sample-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let src = dir.join("stacked.mcf");

        let experts = 4usize;
        let rows = 16usize;
        let cols = 128usize;
        let shape = [experts as u64, rows as u64, cols as u64];
        let codes: Vec<u8> = (0..experts * rows * cols / 2)
            .map(|i| (((i * 7 + 3) & 0x0F) << 4) as u8 | ((i * 5 + 1) & 0x0F) as u8)
            .collect();
        let scales: Vec<u8> = (0..experts * rows * cols / 32)
            .map(|i| 125 + (i % 5) as u8)
            .collect();
        let mx_payload =
            mcf::encode_native_experts(mcf::ExpertFormat::MxFp4, &shape, &codes, &scales, None)
                .expect("encode mxfp4");
        let name = "layers.0.experts.w1.weight";

        let mut writer =
            mcf::Writer::new(std::fs::File::create(&src).expect("create src")).expect("writer");
        writer
            .add_flags(mcf::FLAG_TENSOR_DATA_ALIGNED64)
            .expect("flags");
        writer.require_minor(8).expect("minor 8");
        let mut data = writer
            .begin_section(SectionType::TENSOR_DATA, 1)
            .expect("begin");
        data.align(64).expect("align");
        let off = data.current_abs_offset().expect("off");
        data.write_all(&mx_payload).expect("write mx");
        data.end().expect("end");
        writer
            .write_section(
                SectionType::TENSOR_INDEX,
                mcf::TENSOR_INDEX_VERSION,
                &mcf::encode_tensor_index_section(&[mcf::TensorIndexRecord {
                    name: name.to_string(),
                    dtype: mcf::DType::MXFP4,
                    shape: shape.to_vec(),
                    shard_index: 0,
                    data_off: off,
                    data_size: mx_payload.len() as u64,
                }])
                .expect("idx"),
            )
            .expect("write idx");
        writer.finalise().expect("finalise");

        let set = ContainerSet::open(&src).expect("open");
        let primary = set.primary();
        let idx_bytes = primary
            .read_metadata_section(SectionType::TENSOR_INDEX)
            .expect("read idx")
            .expect("missing idx");
        let index = TensorIndex::parse(&idx_bytes).expect("parse idx");
        let info = tensor_info_at(&index, 0).expect("tensor info");
        let data_sections: Vec<Option<mcf::Section>> = (0..set.shard_count())
            .map(|s| {
                set.shard(s)
                    .ok()
                    .and_then(|f| f.section(SectionType::TENSOR_DATA).cloned())
            })
            .collect();
        let store = Store {
            set: &set,
            data_sections: &data_sections,
        };

        let act_row: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.01) - 0.5).collect();
        let mut samples = Samples::default();
        samples.inputs.insert(
            name.to_string(),
            vec![
                capture::Input {
                    values: std::borrow::Cow::Borrowed(&act_row),
                    calls: 2,
                },
                capture::Input {
                    values: std::borrow::Cow::Borrowed(&act_row),
                    calls: 9,
                },
                capture::Input {
                    values: std::borrow::Cow::Borrowed(&[]),
                    calls: 0,
                },
                capture::Input {
                    values: std::borrow::Cow::Borrowed(&act_row),
                    calls: 7,
                },
            ],
        );

        let tc2 = crate::quantize::parse_quant_method("tc2-64").expect("tc2");
        let methods = [tc2.clone()];
        let stats = Statistics {
            importance: None,
            calibration: None,
        };
        let scored = score_stacked(name, &info, &samples, &methods, &stats, &store, 2, None)
            .expect("score_stacked");
        let Scored::Probed { row, off_route } = scored else {
            panic!("expected Scored::Probed");
        };
        assert!(!off_route);
        assert_eq!(row.rows, experts * rows);
        assert_eq!(row.cols, cols);
        let want_bytes = mcf::expected_tensor_size(&shape, tc2.dtype).expect("expected tc2 size");
        let (_, cand) = row.candidates.first().expect("tc2 candidate");
        assert_eq!(cand.bytes, want_bytes);

        std::fs::remove_dir_all(&dir).ok();
    }
}
