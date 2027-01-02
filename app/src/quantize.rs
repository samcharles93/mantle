//! `mantle quantize`: rewrite an MCF container with quantized tensors.
//!
//! The same input and flags always produce a byte-identical container.

use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt;
use std::path::{Path, PathBuf};

use clap::Args;
use mcf::{
    ContainerSet, DType, FLAG_TENSOR_DATA_ALIGNED64, File, HessianFactor, Provenance,
    QUANT_BLOCK_SIZE, QUANT_SUPER_SIZE, QuantDomain, QuantRecord, Section, SectionType,
    TensorIndex, TensorIndexRecord, Writer, decode_model_info, encode_k_tensor_weighted,
    encode_model_info, encode_nq_tensor_calibrated, encode_nq_tensor_weighted, encode_q_tensor,
    encode_quant_info_section, encode_tc_tensor_calibrated, encode_tc_tensor_weighted,
    encode_tq_tensor_calibrated, encode_tq_tensor_weighted, expected_tensor_size,
    extract_chat_template_sha256, nq_dtype, nq_name, read_integrity_metadata, tc_dtype, tc_name,
    tq_dtype, tq_name, validate_split_tensor_store, validate_tensor_range,
};
#[cfg(test)]
use mcf::{
    QUANT_INFO_VERSION, TENSOR_INDEX_VERSION, encode_tensor_index_section, validate_tensor_store,
};

use crate::split_out::SplitTracker;

/// On-disk version of the rebuilt TensorData section.
const QUANT_TENSOR_DATA_VERSION: u32 = 1;

/// Log a debug line every this many tensors.
const PROGRESS: usize = 50;

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Errors from `mantle quantize`.
///
/// [`Self::Tensor`] adds `quantize: tensor <name>:` context; [`Self::Invalid`]
/// is a complete message.
#[derive(Debug)]
pub enum QuantizeError {
    /// A complete, already-formatted message.
    Invalid(String),
    /// A failure in one tensor; `message` is the inner error text.
    Tensor { name: String, message: String },
    /// An MCF reader or writer failure.
    Mcf(mcf::McfError),
    /// A tensor-scoped MCF encoder failure.
    TensorMcf { name: String, source: mcf::McfError },
    /// An I/O failure.
    Io(std::io::Error),
    /// A JSON parse failure, with a context prefix.
    Json {
        what: String,
        source: serde_json::Error,
    },
}

impl QuantizeError {
    fn invalid(message: impl Into<String>) -> Self {
        Self::Invalid(message.into())
    }

    fn tensor(name: &str, message: impl Into<String>) -> Self {
        Self::Tensor {
            name: name.to_string(),
            message: message.into(),
        }
    }

    fn tensor_mcf(name: &str, source: mcf::McfError) -> Self {
        Self::TensorMcf {
            name: name.to_string(),
            source,
        }
    }

    /// Prefixes the message. Tensor errors already have their context and are
    /// left alone.
    fn prefixed(self, prefix: &str) -> Self {
        match self {
            Self::Invalid(message) => Self::Invalid(format!("{prefix}{message}")),
            Self::Mcf(err) => Self::Invalid(format!("{prefix}{err}")),
            Self::Io(err) => Self::Invalid(format!("{prefix}{err}")),
            Self::Json { what, source } => Self::Invalid(format!("{prefix}{what}: {source}")),
            other => other,
        }
    }
}

impl fmt::Display for QuantizeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(message) => f.write_str(message),
            Self::Tensor { name, message } => {
                write!(f, "quantize: tensor {name}: {message}")
            }
            Self::Mcf(err) => write!(f, "{err}"),
            Self::TensorMcf { name, source } => {
                write!(f, "quantize: tensor {name}: {source}")
            }
            Self::Io(err) => write!(f, "{err}"),
            Self::Json { what, source } => write!(f, "{what}: {source}"),
        }
    }
}

impl std::error::Error for QuantizeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Mcf(err) => Some(err),
            Self::TensorMcf { source, .. } => Some(source),
            Self::Io(err) => Some(err),
            Self::Json { source, .. } => Some(source),
            Self::Invalid(_) | Self::Tensor { .. } => None,
        }
    }
}

impl From<mcf::McfError> for QuantizeError {
    fn from(err: mcf::McfError) -> Self {
        Self::Mcf(err)
    }
}

impl From<std::io::Error> for QuantizeError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

/// Arguments for `mantle quantize`.
#[derive(Args, Debug)]
pub struct QuantizeArgs {
    /// Input .mcf path
    #[arg(index = 1, value_name = "INPUT")]
    pub input_pos: Option<PathBuf>,

    /// Output .mcf path (default: <input-base>.quant.mcf)
    #[arg(index = 2, value_name = "OUTPUT")]
    pub output_pos: Option<PathBuf>,

    /// Input .mcf path
    #[arg(long = "input", alias = "in", value_name = "PATH")]
    pub input: Option<PathBuf>,

    /// Output .mcf path
    #[arg(long = "output", alias = "out", value_name = "PATH")]
    pub output: Option<PathBuf>,

    /// Quantisation method (nq4 / nq4-32/64/128, k4, k6, q8, tq-G, tc{2,3}-G, keep)
    ///
    /// Defaults to `nq4-64`; bare `nq4` is an alias for `nq4-64`.
    /// GPU-native (CPU & CUDA): keep, q8 (~8.5 bpw), k6 (~6.5 bpw), k4 (~4.3 bpw),
    /// nq4-{32,64,128} (~4.1..4.5 bpw, calibrated), tc3-{64,128} (~3.1..3.25 bpw,
    /// calibrated), tc2-{64,128} (~2.1..2.25 bpw, calibrated), tq-{64,128,256}
    /// (~1.7..1.9 bpw, calibrated).
    /// k4, k6, nq4, tq and tc consume --importance; nq4, tq and tc also consume --calibration.
    #[arg(long, default_value = "nq4-64", help_heading = "Precision")]
    pub method: String,

    /// Allocation recipe (`uniform`, or `mixed` to raise sensitive tensors)
    #[arg(long, default_value = "uniform", help_heading = "Precision")]
    pub recipe: String,

    /// Per-tensor method assignments from `mantle allocate`
    #[arg(long, value_name = "PATH", help_heading = "Precision")]
    pub assignments: Option<PathBuf>,

    /// Size budget in bytes for quantized tensors
    #[arg(
        long = "budget-bytes",
        value_name = "BYTES",
        help_heading = "Precision"
    )]
    pub budget_bytes: Option<u64>,

    /// Fit the quantised weights into this size (e.g. 20GiB)
    ///
    /// Selects a method per tensor so the quantised tensor payloads fit this
    /// size. Mutually exclusive with --assignments, --budget-bytes, --only and
    /// --recipe mixed; requires --methods.
    #[arg(long = "budget", value_name = "SIZE", help_heading = "Mixed Precision")]
    pub budget: Option<String>,

    /// Methods to choose from when fitting a target size (e.g. nq4-32,nq4-64,q8)
    #[arg(
        long = "methods",
        value_name = "LIST",
        help_heading = "Mixed Precision"
    )]
    pub methods: Option<String>,

    /// Measure activations and use them to guide quantisation
    #[arg(long = "calibrate", help_heading = "Calibration")]
    pub calibrate: bool,

    /// Built-in calibration text set (mixed, code, agent or prose)
    #[arg(long = "corpus", value_name = "PRESET", help_heading = "Calibration")]
    pub corpus: Option<String>,

    /// Read calibration text from this file
    ///
    /// Used by --calibrate, --budget, --compare and the uniform --keep/--pin
    /// paths; defaults to --corpus mixed.
    #[arg(long = "calib-text", value_name = "PATH", help_heading = "Calibration")]
    pub calib_text: Option<PathBuf>,

    /// Number of calibration tokens to process
    ///
    /// Used by --calibrate, --budget and --compare.
    #[arg(
        long = "calib-tokens",
        value_name = "N",
        default_value_t = 1024,
        help_heading = "Calibration"
    )]
    pub calib_tokens: usize,

    /// Process calibration text in chunks of this many tokens (0 keeps one sequence)
    #[arg(
        long = "calib-chunk",
        value_name = "N",
        default_value_t = 256,
        help_heading = "Calibration"
    )]
    pub calib_chunk: usize,

    /// Activation rows sampled per weight matrix when probing
    #[arg(
        long = "calib-rows",
        alias = "rows",
        value_name = "N",
        default_value_t = 64,
        help_heading = "Calibration"
    )]
    pub calib_rows: usize,

    /// Forward backend for calibration, probing and --compare
    ///
    /// Defaults to auto (uses CUDA when built with CUDA, otherwise CPU).
    #[arg(
        long = "backend",
        default_value = "auto",
        value_parser = ["auto", "cpu", "cuda"],
        help_heading = "Calibration"
    )]
    pub backend: String,

    /// Precision for dense stacked experts during CUDA capture (`source` or `q8`)
    ///
    /// Scoring still reads the original weights.
    #[arg(
        long = "capture-precision",
        default_value = "source",
        value_parser = ["source", "q8"],
        help_heading = "Calibration"
    )]
    pub capture_precision: String,

    /// Keep generated calibration files in this directory
    ///
    /// Used by --calibrate, --budget and the uniform --keep/--pin paths.
    #[arg(
        long = "save-calibration",
        value_name = "DIR",
        help_heading = "Calibration"
    )]
    pub save_calibration: Option<PathBuf>,

    /// Leave matching tensors at their original precision
    #[arg(long = "keep", value_name = "GLOB", help_heading = "Mixed Precision")]
    pub keep: Vec<String>,

    /// Force matching tensors to a chosen method (PATTERN=METHOD, repeatable)
    #[arg(
        long = "pin",
        value_name = "PATTERN=METHOD",
        help_heading = "Mixed Precision"
    )]
    pub pin: Vec<String>,

    /// Require matching tensors to be at least this precision (PATTERN=METHOD)
    ///
    /// Requires --budget.
    #[arg(
        long = "floor",
        value_name = "PATTERN=METHOD",
        help_heading = "Mixed Precision"
    )]
    pub floor: Vec<String>,

    /// Disable built-in role-based keep defaults under --budget
    #[arg(long = "no-arch-defaults", help_heading = "Mixed Precision")]
    pub no_arch_defaults: bool,

    /// Compare the quantised model with the input and report metrics
    #[arg(long = "compare", help_heading = "Verification")]
    pub compare: bool,

    /// Skip the post-write integrity verification
    #[arg(long = "no-verify", help_heading = "Verification")]
    pub no_verify: bool,

    /// Quantize only tensors matching this `*` glob (repeatable)
    ///
    /// All other tensors, including already-quantized ones, are carried over verbatim.
    #[arg(long = "only", value_name = "GLOB", help_heading = "Precision")]
    pub only: Vec<String>,

    /// Override minimum clip value for all tensors
    #[arg(
        long = "min-clip",
        value_name = "VAL",
        allow_hyphen_values = true,
        help_heading = "Precision"
    )]
    pub min_clip: Option<f64>,

    /// Override maximum clip value for all tensors
    #[arg(
        long = "max-clip",
        value_name = "VAL",
        allow_hyphen_values = true,
        help_heading = "Precision"
    )]
    pub max_clip: Option<f64>,

    /// Use saved column importance to guide quantisation
    ///
    /// Reads the file written by `mantle probe --importance-out`. The k4, k6,
    /// nq4, tq and tc encoders weigh each weight's error by the activation
    /// energy of its input column; rank-3 stacks may use one row per expert.
    /// Other methods ignore it.
    #[arg(long, value_name = "PATH", help_heading = "Calibration")]
    pub importance: Option<PathBuf>,

    /// Use saved activation statistics to guide error feedback
    ///
    /// Reads the file written by `mantle probe --calibration-out`. The nq4, tq
    /// and tc encoders carry each weight's rounding error onto the remaining
    /// weights (GPTQ); rank-3 stacks accept a shared 2-D matrix or a
    /// per-expert 3-D stack.
    #[arg(long, value_name = "PATH", help_heading = "Calibration")]
    pub calibration: Option<PathBuf>,

    /// GPTQ damping factor (with `--calibration`)
    ///
    /// Share of the inputs' mean energy added to every column before solving
    /// error feedback. Higher is steadier out-of-domain; lower fits tighter.
    #[arg(long, value_name = "VAL", default_value_t = mcf::DEFAULT_DAMP, help_heading = "Calibration")]
    pub damp: f64,

    /// Code highest-energy input columns first (with `--calibration`)
    #[arg(long = "act-order", help_heading = "Calibration")]
    pub act_order: bool,

    /// Omit the 0x0108 AuxData integrity manifest
    #[arg(long = "no-integrity", help_heading = "Container")]
    pub no_integrity: bool,

    /// Embed or replace tokenizer sections from this directory
    ///
    /// Reads tokenizer files from DIR, its `tokenizer-compat/` fallback, or a
    /// unique immediate subdirectory that holds a tokenizer.
    #[arg(long = "tokenizer-dir", value_name = "DIR", help_heading = "Container")]
    pub tokenizer_dir: Option<PathBuf>,

    /// Split output into shards of at most SIZE bytes (e.g. 4G, 4GiB, 512M)
    #[arg(
        long = "split-size",
        value_name = "SIZE",
        value_parser = crate::split_out::parse_byte_size,
        help_heading = "Container"
    )]
    pub split_size: Option<u64>,
}

/// Architecture metadata resolved once from a container's configured model.
#[derive(Default)]
pub(crate) struct ContainerRoles {
    cfg: Option<mantle_engine::HFConfig>,
    spec: Option<mantle_engine::ArchSpec>,
}

impl ContainerRoles {
    pub(crate) fn from_file(file: &File) -> Self {
        let mut cfg = file
            .read_metadata_section(SectionType::HF_CONFIG_JSON)
            .ok()
            .flatten()
            .and_then(|bytes| mantle_engine::load_hf_config_bytes(&bytes).ok());
        let spec = cfg
            .as_mut()
            .and_then(|cfg| mantle_engine::detect_arch(cfg).ok());
        Self { cfg, spec }
    }

    pub(crate) fn classify(
        &self,
        name: &str,
        shape: &[usize],
    ) -> mantle_engine::TensorClassification {
        mantle_engine::classify_tensor_role_shape(
            self.cfg.as_ref(),
            self.spec.as_ref(),
            name,
            shape,
        )
    }

    pub(crate) fn is_quantizable(&self, name: &str, shape: &[usize]) -> bool {
        self.classify(name, shape).default_action != mantle_engine::RoleAction::MandatoryKeep
    }
}

fn validate_pattern_rule(flag: &str, raw: &str) -> Result<(), QuantizeError> {
    let Some((pattern, method_name)) = raw.rsplit_once('=') else {
        return Err(QuantizeError::invalid(format!(
            "quantize: {flag} {raw:?} must have the form PATTERN=METHOD"
        )));
    };
    let pattern = pattern.trim();
    let method_name = method_name.trim();
    if pattern.is_empty() || method_name.is_empty() {
        return Err(QuantizeError::invalid(format!(
            "quantize: {flag} {raw:?} must have non-empty PATTERN and METHOD"
        )));
    }
    parse_quant_method(method_name).map_err(|err| err.prefixed("quantize: "))?;
    Ok(())
}

fn pin_keeps(raw: &str) -> bool {
    raw.rsplit_once('=')
        .and_then(|(_, method)| parse_quant_method(method.trim()).ok())
        .is_some_and(|method| method.keep)
}

/// Rank-3 tensors that budgeted quantisation still has to quantise.
fn container_rank3_tensors(path: &Path, args: &QuantizeArgs) -> Result<Vec<String>, QuantizeError> {
    let file = File::open(path)?;
    let roles = ContainerRoles::from_file(&file);
    let Some(bytes) = file.read_metadata_section(SectionType::TENSOR_INDEX)? else {
        return Ok(Vec::new());
    };
    let index = TensorIndex::parse(&bytes)?;
    let mut out = Vec::new();
    for (name, position) in sorted_tensors(&index)? {
        let info = tensor_info_at(&index, position)?;
        if info.shape.len() != 3 || !is_quantizable_dtype(info.dtype) {
            continue;
        }
        let classification = roles.classify(name, &info.shape);
        if classification.default_action == mantle_engine::RoleAction::MandatoryKeep {
            continue;
        }
        if !args.no_arch_defaults
            && classification.default_action == mantle_engine::RoleAction::DefaultKeep
        {
            continue;
        }
        if args
            .keep
            .iter()
            .any(|pattern| crate::allocate::glob_match(pattern, name))
            || args.pin.iter().any(|raw| {
                pin_keeps(raw) && {
                    let pattern = raw
                        .rsplit_once('=')
                        .map_or("", |(pattern, _)| pattern.trim());
                    crate::allocate::glob_match(pattern, name)
                }
            })
        {
            continue;
        }
        out.push(name.to_owned());
    }
    Ok(out)
}

fn tokenizer_paths_from_dir(dir: &Path) -> mantle_tokenizer::from_mcf::TokenizerPaths {
    let has_primary = |path: &Path| {
        path.join("tokenizer.json").is_file()
            || path.join("tekken.json").is_file()
            || path.join("tiktoken.model").is_file()
    };
    let resolved = crate::companion::tokenizer_dir(dir, has_primary);
    let json = resolved.join("tokenizer.json");
    let config = resolved.join("tokenizer_config.json");
    let tiktoken = resolved.join("tiktoken.model");
    let tekken = resolved.join("tekken.json");
    mantle_tokenizer::from_mcf::TokenizerPaths {
        tokenizer_json: json.is_file().then_some(json),
        tokenizer_config: config.is_file().then_some(config),
        tiktoken_model: tiktoken.is_file().then_some(tiktoken),
        tekken_json: tekken.is_file().then_some(tekken),
    }
}

/// Scratch directory that removes itself on drop.
struct ScratchDir {
    path: PathBuf,
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn scratch_dir_for(
    save: Option<&Path>,
    anchor: &Path,
    slot: &mut Option<ScratchDir>,
) -> Result<PathBuf, QuantizeError> {
    if let Some(dir) = save {
        std::fs::create_dir_all(dir)?;
        return Ok(dir.to_path_buf());
    }
    if let Some(existing) = slot.as_ref() {
        return Ok(existing.path.clone());
    }
    let dir = create_transient_dir_near(anchor, "mantle-quantize")?;
    let path = dir.path.clone();
    *slot = Some(dir);
    Ok(path)
}

fn create_transient_dir_near(anchor: &Path, prefix: &str) -> Result<ScratchDir, QuantizeError> {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let name = format!(".{prefix}-{}-{nanos}", std::process::id());
    let path = match anchor.parent().filter(|p| !p.as_os_str().is_empty()) {
        Some(parent) => {
            std::fs::create_dir_all(parent)?;
            parent.join(&name)
        }
        None => std::env::temp_dir().join(&name),
    };
    std::fs::create_dir_all(&path)?;
    Ok(ScratchDir { path })
}

/// Lists the quantizable tensors in `input` whose resolved method consumes
/// activation calibration (`nq4*`, `tq*`, `tc*`) and that the text forward pass
/// feeds an activation vector (see `TensorClassification::calibratable`).
///
/// This is the static, spec-derived half: it runs before the model loads, so a
/// run whose targets are all lookup tables skips the calibration pass. The
/// capture session narrows it further with the loaded model's exact matvec
/// inventory.
fn calibration_target_names(
    input: &Path,
    effective_method: &QuantMethod,
    recipe: Recipe,
    assignments: Option<&QuantAssignments>,
) -> Result<std::collections::HashSet<String>, QuantizeError> {
    let set = ContainerSet::open(input)?;
    let file = set.primary();
    let index_section = file
        .section(SectionType::TENSOR_INDEX)
        .ok_or_else(|| QuantizeError::invalid("mcf: missing tensor index section"))?;
    let index_limit = mcf::section_size_limit(SectionType::TENSOR_INDEX).unwrap_or(256 << 20);
    let index_bytes = file.read_section_bounded(index_section, index_limit)?;
    if index_bytes.is_empty() {
        return Err(QuantizeError::invalid("mcf: empty tensor index section"));
    }
    let index = TensorIndex::parse(&index_bytes)?;
    let roles = ContainerRoles::from_file(file);
    let names = sorted_tensors(&index)?;
    let recipe_plan = if recipe == Recipe::Mixed {
        plan_mixed_recipe_for_index(&roles, &index, &names, effective_method)?
    } else {
        HashMap::new()
    };
    let mut out = std::collections::HashSet::new();
    for &(name, pos) in &names {
        let info = tensor_info_at(&index, pos)?;
        let mut method = effective_method.clone();
        if let Some(assignments) = assignments {
            method = assignments.method_for(name);
        }
        if let Some(upgraded) = recipe_plan.get(name) {
            method = upgraded.clone();
        }
        let should_quantize = roles.is_quantizable(name, &info.shape)
            && is_quantizable_dtype(info.dtype)
            && !method.keep;
        if should_quantize
            && matches!(method.family, 'k' | 'n' | 't' | 'c')
            && roles.classify(name, &info.shape).calibratable
        {
            out.insert(name.to_string());
        }
    }
    Ok(out)
}

fn importance_from_captured(
    captured: &mantle_engine::taps::Captured,
) -> (
    std::collections::BTreeMap<String, crate::importance::ImportanceTensor>,
    HashMap<String, crate::importance::ImportanceTensor>,
) {
    let mut raw_map = std::collections::BTreeMap::new();
    let mut norm_map = HashMap::new();
    for name in captured.spooled_moment_names() {
        let Some(spooled) = captured.spooled_moments(name) else {
            continue;
        };
        if spooled.rows == 0 || spooled.cols == 0 {
            continue;
        }
        if let Some(norm) = crate::importance::normalised(&spooled.col_mean_sq) {
            raw_map.insert(
                name.to_string(),
                crate::importance::ImportanceTensor::single(spooled.col_mean_sq.clone()),
            );
            norm_map.insert(
                name.to_string(),
                crate::importance::ImportanceTensor::single(norm),
            );
        }
    }
    for name in captured.stacked_names() {
        let Some(stack) = captured.stacked(name) else {
            continue;
        };
        let mut raw_vals = Vec::with_capacity(stack.experts * stack.cols);
        let mut norm_vals = Vec::with_capacity(stack.experts * stack.cols);
        for expert in 0..stack.experts {
            let mut weights = stack.importance(expert);
            if weights.iter().all(|v| *v == 0.0) {
                weights.fill(1.0);
            }
            let norm =
                crate::importance::normalised(&weights).unwrap_or_else(|| vec![1.0; stack.cols]);
            raw_vals.extend_from_slice(&weights);
            norm_vals.extend_from_slice(&norm);
        }
        raw_map.insert(
            name.to_string(),
            crate::importance::ImportanceTensor {
                slices: stack.experts,
                cols: stack.cols,
                values: raw_vals,
            },
        );
        norm_map.insert(
            name.to_string(),
            crate::importance::ImportanceTensor {
                slices: stack.experts,
                cols: stack.cols,
                values: norm_vals,
            },
        );
    }
    (raw_map, norm_map)
}

/// Runs `mantle quantize`.
pub fn run(mut args: QuantizeArgs) -> Result<(), QuantizeError> {
    let mut free = crate::Positionals::new(
        "quantize",
        [args.input_pos.take(), args.output_pos.take()]
            .into_iter()
            .flatten(),
    );
    let input = free
        .require(args.input.take(), "INPUT", "--input")
        .map_err(QuantizeError::invalid)?;
    let output = free.fill(args.output.take());
    free.finish().map_err(QuantizeError::invalid)?;
    let (out_path, defaulted) = resolve_quant_out(&input, output.as_deref())
        .map_err(|err| err.prefixed("quantize: resolve output: "))?;
    if defaulted {
        eprintln!("using default output path path={}", out_path.display());
    }

    let method = parse_quant_method(&args.method).map_err(|err| err.prefixed("quantize: "))?;

    let (min_clip, max_clip) = match (args.min_clip, args.max_clip) {
        (None, None) => (None, None),
        (Some(min), Some(max)) => (Some(min as f32), Some(max as f32)),
        _ => {
            return Err(QuantizeError::invalid(
                "quantize: both --min-clip and --max-clip must be set",
            ));
        }
    };

    if same_path(&input, &out_path) {
        return Err(QuantizeError::invalid(
            "quantize: input and output paths must differ",
        ));
    }
    if args.calibrate && (args.importance.is_some() || args.calibration.is_some()) {
        return Err(QuantizeError::invalid(
            "quantize: --calibrate and --importance/--calibration are mutually exclusive",
        ));
    }
    if args.calib_text.is_some() && args.corpus.is_some() {
        return Err(QuantizeError::invalid(
            "quantize: --calib-text and --corpus are mutually exclusive",
        ));
    }

    let recipe = parse_recipe(&args.recipe).map_err(|err| err.prefixed("quantize: "))?;
    let had_budget = args.budget.is_some();
    if had_budget {
        if args.assignments.is_some() {
            return Err(QuantizeError::invalid(
                "quantize: --budget and --assignments are mutually exclusive",
            ));
        }
        if args.budget_bytes.is_some() {
            return Err(QuantizeError::invalid(
                "quantize: --budget and --budget-bytes are mutually exclusive",
            ));
        }
        if !args.only.is_empty() {
            return Err(QuantizeError::invalid(
                "quantize: --budget and --only are mutually exclusive",
            ));
        }
        if recipe != Recipe::Uniform {
            return Err(QuantizeError::invalid(
                "quantize: --budget and --recipe mixed are mutually exclusive",
            ));
        }
        if args.methods.is_none() {
            return Err(QuantizeError::invalid(
                "quantize: --budget requires --methods (e.g. --methods nq4-32,nq4-64,q8)",
            ));
        }
    } else {
        if args.methods.is_some() {
            return Err(QuantizeError::invalid(
                "quantize: --methods requires --budget",
            ));
        }
        if !args.floor.is_empty() || args.no_arch_defaults {
            return Err(QuantizeError::invalid(
                "quantize: --floor and --no-arch-defaults require --budget",
            ));
        }
        if recipe != Recipe::Uniform && args.assignments.is_some() {
            return Err(QuantizeError::invalid(
                "quantize: --recipe and --assignments are mutually exclusive",
            ));
        }
    }
    if !args.only.is_empty() {
        if args.assignments.is_some() {
            return Err(QuantizeError::invalid(
                "quantize: --only and --assignments are mutually exclusive",
            ));
        }
        if recipe != Recipe::Uniform {
            return Err(QuantizeError::invalid(
                "quantize: --only and --recipe mixed are mutually exclusive",
            ));
        }
    }
    if !args.keep.is_empty() || !args.pin.is_empty() {
        if !args.only.is_empty() {
            return Err(QuantizeError::invalid(
                "quantize: --keep/--pin and --only are mutually exclusive",
            ));
        }
        if !had_budget && args.assignments.is_some() {
            return Err(QuantizeError::invalid(
                "quantize: --keep/--pin and --assignments are mutually exclusive",
            ));
        }
        if recipe != Recipe::Uniform {
            return Err(QuantizeError::invalid(
                "quantize: --keep/--pin and --recipe mixed are mutually exclusive",
            ));
        }
        for raw in &args.pin {
            validate_pattern_rule("--pin", raw)?;
        }
    }
    for raw in &args.floor {
        validate_pattern_rule("--floor", raw)?;
    }
    let tokenizer_paths = args
        .tokenizer_dir
        .as_deref()
        .map(tokenizer_paths_from_dir)
        .unwrap_or_default();

    let mut scratch_dir: Option<ScratchDir> = None;

    if had_budget {
        let methods = args.methods.clone().expect("validated above");
        let budget_size = crate::parse_byte_size(args.budget.as_deref().unwrap_or_default())
            .map_err(|err| QuantizeError::invalid(format!("quantize: --budget: {err}")))?;
        let rank3_names = container_rank3_tensors(&input, &args)?;
        let method_list: Vec<&str> = methods
            .split(',')
            .map(str::trim)
            .filter(|method| !method.is_empty())
            .collect();
        if method_list.is_empty() {
            return Err(QuantizeError::invalid(
                "quantize: --budget requires at least one method in --methods",
            ));
        }
        if !rank3_names.is_empty()
            && !method_list.iter().any(|raw| {
                parse_quant_method(raw)
                    .is_ok_and(|method| method.keep || mcf::is_stacked_quant_dtype(method.dtype))
            })
        {
            return Err(QuantizeError::invalid(
                "quantize: --budget on a container with rank-3 stacked experts requires a stacked method (q8, nq4-*, tq-*, tc*-*) or keep in --methods",
            ));
        }
        let dir = scratch_dir_for(
            args.save_calibration.as_deref(),
            &out_path,
            &mut scratch_dir,
        )?;
        let importance_path = dir.join("importance.safetensors");
        let calibration_path = dir.join("calibration.safetensors");
        let probe_path = dir.join("probe.json");
        let assign_path = dir.join("assignments.json");
        let probe_args = crate::probe::ProbeArgs {
            model_pos: Some(input.clone()),
            text_file_pos: None,
            out_pos: None,
            model: None,
            text_file: args
                .calib_text
                .as_ref()
                .map(|path| vec![path.clone()])
                .unwrap_or_default(),
            out: Some(probe_path.clone()),
            tokens: args.calib_tokens.max(2),
            chunk: args.calib_chunk,
            rows: args.calib_rows,
            methods: Some(methods),
            score: "output".to_string(),
            per_expert: false,
            tensors: None,
            capture_precision: args.capture_precision.clone(),
            backend: args.backend.clone(),
            capture_in: None,
            capture_out: None,
            capture_only: false,
            importance_out: args.calibrate.then(|| importance_path.clone()),
            calibration_out: args.calibrate.then(|| calibration_path.clone()),
            importance: args.importance.clone(),
            calibration: args.calibration.clone(),
            damp: args.damp,
            act_order: args.act_order,
            corpus: if args.calib_text.is_some() {
                None
            } else {
                Some(args.corpus.clone().unwrap_or_else(|| "mixed".to_string()))
            },
            expert_rows: None,
            expert_calibration: "auto".to_string(),
            expert_hessian_max_bytes: None,
            probe_experts: 16,
            tokenizer_json: tokenizer_paths.tokenizer_json.clone(),
            tokenizer_config: tokenizer_paths.tokenizer_config.clone(),
            tiktoken_model: tokenizer_paths.tiktoken_model.clone(),
            tekken_json: tokenizer_paths.tekken_json.clone(),
        };
        crate::probe::run(probe_args)
            .map_err(|err| QuantizeError::invalid(format!("quantize: probe failed: {err}")))?;
        if !rank3_names.is_empty() {
            let raw = std::fs::read_to_string(&probe_path)?;
            let table: serde_json::Value = serde_json::from_str(&raw)
                .map_err(|err| QuantizeError::invalid(format!("quantize: probe json: {err}")))?;
            let mut scored: std::collections::HashSet<String> = std::collections::HashSet::new();
            if let Some(tensors) = table.get("tensors").and_then(serde_json::Value::as_array) {
                for tensor in tensors {
                    if let Some(name) = tensor.get("name").and_then(serde_json::Value::as_str) {
                        scored.insert(name.to_string());
                    }
                    if let Some(members) =
                        tensor.get("members").and_then(serde_json::Value::as_array)
                    {
                        for member in members.iter().filter_map(serde_json::Value::as_str) {
                            scored.insert(member.to_string());
                        }
                    }
                }
            }
            for name in &rank3_names {
                if !scored.contains(name) {
                    return Err(QuantizeError::invalid(format!(
                        "quantize: probe did not score rank-3 stacked tensor {name}; ensure --methods includes a stacked method and the calibration text reaches its layer"
                    )));
                }
            }
        }
        let alloc_importance = if args.calibrate {
            Some(importance_path.clone())
        } else {
            args.importance.clone()
        };
        let alloc_calibration = if args.calibrate {
            Some(calibration_path.clone())
        } else {
            args.calibration.clone()
        };
        let alloc_args = crate::allocate::AllocateArgs {
            probe_pos: Some(probe_path),
            out_pos: Some(assign_path.clone()),
            probe: None,
            out: None,
            budget: None,
            budget_bytes: Some(budget_size),
            model: Some(input.clone()),
            default: "q8".to_string(),
            no_arch_defaults: args.no_arch_defaults,
            keep_role: Vec::new(),
            pin_role: Vec::new(),
            allow: None,
            metric: "auto".to_string(),
            keep: args.keep.clone(),
            floor: args.floor.clone(),
            pin: args.pin.clone(),
            refine_model: None,
            refine_text: Vec::new(),
            refine_tokens: 64,
            refine_steps: 16,
            refine_backend: args.backend.clone(),
            importance: alloc_importance,
            calibration: alloc_calibration,
            damp: args.damp,
            act_order: args.act_order,
        };
        crate::allocate::run(alloc_args)
            .map_err(|err| QuantizeError::invalid(format!("quantize: allocate failed: {err}")))?;
        args.assignments = Some(assign_path);
        if args.calibrate {
            args.importance = Some(importance_path);
            args.calibration = Some(calibration_path);
        }
        args.budget = None;
    }

    let only_mode = !args.only.is_empty();
    if !only_mode && args.assignments.is_none() && (!args.keep.is_empty() || !args.pin.is_empty()) {
        let dir = scratch_dir_for(
            args.save_calibration.as_deref(),
            &out_path,
            &mut scratch_dir,
        )?;
        let assign_path = dir.join("uniform-assignments.json");
        let mut tensors = serde_json::Map::new();
        for pattern in &args.keep {
            tensors.insert(
                pattern.clone(),
                serde_json::Value::String("keep".to_string()),
            );
        }
        for raw in &args.pin {
            let Some((pattern, method_name)) = raw.rsplit_once('=') else {
                return Err(QuantizeError::invalid(format!(
                    "quantize: --pin {raw:?} must have the form PATTERN=METHOD"
                )));
            };
            let pattern = pattern.trim();
            let method_name = method_name.trim();
            let parsed =
                parse_quant_method(method_name).map_err(|err| err.prefixed("quantize: "))?;
            if pattern.is_empty() || method_name.is_empty() {
                return Err(QuantizeError::invalid(format!(
                    "quantize: --pin {raw:?} must have non-empty PATTERN and METHOD"
                )));
            }
            tensors.insert(pattern.to_string(), serde_json::Value::String(parsed.name));
        }
        let document = serde_json::json!({
            "default": method.name,
            "budget_bytes": 0,
            "tensors": serde_json::Value::Object(tensors),
        });
        let body = serde_json::to_string_pretty(&document)
            .map_err(|err| QuantizeError::invalid(format!("quantize: assignments json: {err}")))?;
        std::fs::write(&assign_path, body)?;
        args.assignments = Some(assign_path);
    }

    let assignments = if only_mode {
        Some(assignments_for_only(&args.only, &method)?)
    } else {
        match args.assignments.as_deref() {
            Some(path) => {
                Some(load_quant_assignments(path).map_err(|err| err.prefixed("quantize: "))?)
            }
            None => None,
        }
    };
    let provenance_method = method.name.clone();
    let effective_method = if only_mode {
        parse_quant_method("keep")?
    } else {
        method
    };

    let mut _spool_dir_guard: Option<ScratchDir> = None;
    let (importance, calibration) = if args.calibrate
        && args.importance.is_none()
        && args.calibration.is_none()
    {
        let target_names =
            calibration_target_names(&input, &effective_method, recipe, assignments.as_ref())?;
        if target_names.is_empty() {
            eprintln!(
                "quantize: note: no targeted tensor consumes activation calibration (lookup tables and unexercised sub-models have no input activations); skipping the calibration pass"
            );
            (None, None)
        } else {
            let spool_anchor = args.save_calibration.as_deref().unwrap_or(&out_path);
            let spool_guard = create_transient_dir_near(spool_anchor, "mantle-calib-spool")?;
            let text_files = args
                .calib_text
                .as_ref()
                .map(|path| vec![path.clone()])
                .unwrap_or_default();
            let corpus_preset = if text_files.is_empty() {
                let raw = args.corpus.as_deref().unwrap_or("mixed");
                Some(
                    crate::corpus::CorpusPreset::parse(raw)
                        .map_err(|err| QuantizeError::invalid(format!("quantize: {err}")))?,
                )
            } else {
                None
            };
            let (captured, _ran) = crate::probe::capture_calibration_for_quantize(
                &input,
                &text_files,
                corpus_preset,
                args.calib_tokens.max(2),
                args.calib_chunk,
                &args.backend,
                &args.capture_precision,
                &tokenizer_paths,
                &target_names,
                &spool_guard.path,
            )
            .map_err(|err| {
                QuantizeError::invalid(format!("quantize: calibration capture failed: {err}"))
            })?;
            let (raw_imp, norm_imp) = importance_from_captured(&captured);
            if let Some(save_dir) = args.save_calibration.as_deref() {
                std::fs::create_dir_all(save_dir)?;
                let imp_path = save_dir.join("importance.safetensors");
                let cal_path = save_dir.join("calibration.safetensors");
                crate::importance::write_map(&imp_path, &raw_imp)
                    .map_err(|err| QuantizeError::invalid(format!("quantize: {err}")))?;
                let spooled: std::collections::BTreeMap<String, _> = captured
                    .spooled_moment_names()
                    .into_iter()
                    .filter_map(|n| {
                        Some((
                            n.to_string(),
                            std::sync::Arc::clone(captured.spooled_moments(n)?),
                        ))
                    })
                    .collect();
                let stacked: std::collections::BTreeMap<String, _> = captured
                    .stacked_names()
                    .into_iter()
                    .filter_map(|n| Some((n.to_string(), captured.stacked(n)?)))
                    .collect();
                crate::importance::write_calibration_with_spooled(
                    &cal_path,
                    &std::collections::BTreeMap::new(),
                    &spooled,
                    &stacked,
                )
                .map_err(|err| QuantizeError::invalid(format!("quantize: {err}")))?;
            }
            let cal =
                crate::importance::Calibration::from_captured(&captured, args.damp, args.act_order);
            _spool_dir_guard = Some(spool_guard);
            (Some(norm_imp), Some(cal))
        }
    } else {
        let importance = match args.importance.as_deref() {
            Some(path) => Some(
                crate::importance::read(path)
                    .map_err(|err| QuantizeError::invalid(format!("quantize: {err}")))?,
            ),
            None => None,
        };
        let calibration = match args.calibration.as_deref() {
            Some(path) => Some(
                crate::importance::Calibration::open(path, args.damp, args.act_order)
                    .map_err(|err| QuantizeError::invalid(format!("quantize: {err}")))?,
            ),
            None => None,
        };
        (importance, calibration)
    };

    let verify_after = !args.no_verify;
    let compare_after = args.compare;
    let compare_tokens = args.calib_tokens.max(2);
    let compare_text_path = args.calib_text.clone();
    let compare_corpus = args.corpus.clone();
    let compare_backend = args.backend.clone();
    let compare_tokenizer_paths = tokenizer_paths;

    let opts = QuantizeOptions {
        input,
        output: out_path,
        method: effective_method,
        provenance_method,
        recipe,
        assignments,
        require_assignment_match: only_mode,
        budget_bytes: args.budget_bytes,
        min_clip,
        max_clip,
        importance,
        calibration,
        backend: args.backend,
        progress: PROGRESS,
        include_integrity: !args.no_integrity,
        tokenizer_dir: args.tokenizer_dir,
        split_size: args.split_size,
    };
    let primary = run_quantize(&opts)?;
    if verify_after {
        let set = ContainerSet::open(&primary)?;
        mcf::verify_container_set(&set, mcf::VerifyMode::Full)
            .map_err(|err| QuantizeError::invalid(format!("quantize: verify failed: {err}")))?;
    }
    if compare_after {
        let stats = match &compare_text_path {
            Some(path) => {
                let text = std::fs::read_to_string(path).map_err(|err| {
                    QuantizeError::invalid(format!("quantize: --calib-text: {err}"))
                })?;
                crate::compare::evaluate_text_with_paths(
                    &opts.input,
                    &primary,
                    &text,
                    compare_tokens,
                    &compare_backend,
                    &compare_tokenizer_paths,
                )
            }
            None => {
                let raw = compare_corpus.as_deref().unwrap_or("mixed");
                let preset = crate::corpus::CorpusPreset::parse(raw)
                    .map_err(|err| QuantizeError::invalid(format!("quantize: {err}")))?;
                crate::compare::evaluate_corpus_with_paths(
                    &opts.input,
                    &primary,
                    preset,
                    compare_tokens,
                    &compare_backend,
                    &compare_tokenizer_paths,
                )
            }
        }
        .map_err(|err| QuantizeError::invalid(format!("quantize: compare failed: {err}")))?;
        println!(
            "compare mean_kl {:.6} top1_agree {:.4} ppl {:.4}",
            stats.mean_kl, stats.top1_agree, stats.model_ppl
        );
        let corpus_label = Some(if compare_text_path.is_some() {
            "custom"
        } else {
            compare_corpus.as_deref().unwrap_or("mixed")
        });
        crate::compare::record_quality_receipt(
            &opts.input,
            &primary,
            corpus_label,
            &compare_backend,
            None,
            false,
            &stats,
        )
        .map_err(|err| {
            QuantizeError::invalid(format!("quantize: record quality receipt failed: {err}"))
        })?;
    }
    drop(scratch_dir);
    Ok(())
}

// ---------------------------------------------------------------------------
// Methods
// ---------------------------------------------------------------------------

/// A parsed quantization method.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct QuantMethod {
    pub(crate) name: String,
    /// Copy the tensor unchanged. `dtype` is unused.
    pub(crate) keep: bool,
    pub(crate) dtype: DType,
    pub(crate) bits: u32,
    pub(crate) block_size: u32,
    pub(crate) super_size: u32,
    pub(crate) family: char,
}

/// Parses a `--method` value. The caller adds the `quantize:` prefix to
/// errors.
pub(crate) fn parse_quant_method(value: &str) -> Result<QuantMethod, QuantizeError> {
    let block_size = QUANT_BLOCK_SIZE as u32;
    let super_size = QUANT_SUPER_SIZE as u32;
    let lower_trimmed = value.to_lowercase();
    let trimmed = lower_trimmed.trim();
    if trimmed == "keep" {
        // Placeholder dtype; a kept tensor never reaches an encoder.
        return Ok(QuantMethod {
            name: "keep".to_string(),
            keep: true,
            dtype: DType::BF16,
            bits: 0,
            block_size: 0,
            super_size: 0,
            family: 'x',
        });
    }

    let fixed = match trimmed {
        "k6" => Some(("k6", DType::K6, 6, 'k')),
        "k4" => Some(("k4", DType::K4, 4, 'k')),
        "q8" => Some(("q8", DType::Q8, 8, 'q')),
        _ => None,
    };
    if trimmed == "q4" {
        return Err(QuantizeError::invalid(
            "method \"q4\" was removed: k4 runs on the same 4-bit kernels at 4.31 bits per \
             weight instead of 4.50; use k4 or nq4-32",
        ));
    }
    if trimmed == "k3" {
        return Err(QuantizeError::invalid(
            "method \"k3\" was removed: tc3-64 runs natively on CUDA and uses calibration; \
             use tc3-64 or tc3-128",
        ));
    }
    if trimmed == "k2" {
        return Err(QuantizeError::invalid(
            "method \"k2\" was removed: tc2-64 and tq-64 run natively on CUDA and use calibration; \
             use tc2-64 or tq-64",
        ));
    }
    if let Some((name, dtype, bits, family)) = fixed {
        return Ok(QuantMethod {
            keep: false,
            name: name.to_string(),
            dtype,
            bits,
            block_size,
            super_size: if family == 'q' { 0 } else { super_size },
            family,
        });
    }
    if trimmed == "int8" || trimmed == "int4" {
        return Err(QuantizeError::invalid(format!(
            "method {value:?} was removed: int8 and int4 were never implemented and their dtype codes are reserved"
        )));
    }

    if trimmed.starts_with("gq") {
        return Err(QuantizeError::invalid(format!(
            "method {value:?} was removed: gq* was CPU-only; use nq4-32, tc2-64, tc3-64, k4, k6 or q8"
        )));
    }
    if trimmed.starts_with("nq") || trimmed.starts_with("tq") || trimmed.starts_with("tc") {
        return parse_table_method(trimmed);
    }

    if trimmed.starts_with("uq") {
        return Err(QuantizeError::invalid(format!(
            "method {value:?} was removed: tc2-64, tc3-64 and nq4-32 run natively on CUDA \
             without codebook overhead; use tc2-64, tc3-64 or nq4-32"
        )));
    }

    Err(QuantizeError::invalid(format!(
        "unsupported method {value:?}"
    )))
}

/// Parses the fixed-table families: `nq4` (alias for `nq4-64`), `nq4-G`
/// (G 32, 64 or 128), `tq-G` (G 64, 128 or 256), and `tc{2,3}-G` (G 64 or
/// 128). Other table families require an explicit group because it sets the bits
/// per weight.
fn parse_table_method(name: &str) -> Result<QuantMethod, QuantizeError> {
    let unsupported = || {
        QuantizeError::invalid(format!(
            "unsupported method {name:?} (use nq4, nq4-32, nq4-64, nq4-128, tq-64, tq-128, tq-256, tc2-64, tc2-128, tc3-64 or tc3-128)"
        ))
    };
    let normalized = if name == "nq4" { "nq4-64" } else { name };
    let (family_part, group_part) = normalized.split_once('-').ok_or_else(unsupported)?;
    let group: u32 = group_part.parse().map_err(|_| unsupported())?;
    let (dtype, method_name, bits, family, super_size) = match family_part {
        "nq4" => {
            let dtype = nq_dtype(group).map_err(|_| unsupported())?;
            (dtype, nq_name(dtype), 4, 'n', 0)
        }
        "tq" => {
            let dtype = tq_dtype(group).map_err(|_| unsupported())?;
            (dtype, tq_name(dtype), 2, 't', 256)
        }
        "tc2" => {
            let dtype = tc_dtype(2, group).map_err(|_| unsupported())?;
            (dtype, tc_name(dtype), 2, 'c', mcf::TC_BLOCK_SIZE as u32)
        }
        "tc3" => {
            let dtype = tc_dtype(3, group).map_err(|_| unsupported())?;
            (dtype, tc_name(dtype), 3, 'c', mcf::TC_BLOCK_SIZE as u32)
        }
        _ => return Err(unsupported()),
    };
    Ok(QuantMethod {
        keep: false,
        name: method_name.ok_or_else(unsupported)?,
        dtype,
        bits,
        block_size: group,
        super_size,
        family,
    })
}

pub(crate) fn is_quantizable_dtype(dtype: DType) -> bool {
    matches!(
        dtype,
        DType::F32 | DType::F16 | DType::BF16 | DType::NVFP4 | DType::MXFP8 | DType::MXFP4
    ) || dtype.is_aq()
}

// ---------------------------------------------------------------------------
// Recipes
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Recipe {
    Uniform,
    Mixed,
}

fn parse_recipe(value: &str) -> Result<Recipe, QuantizeError> {
    match value.to_lowercase().trim() {
        "" | "uniform" => Ok(Recipe::Uniform),
        "mixed" => Ok(Recipe::Mixed),
        _ => Err(QuantizeError::invalid(format!(
            "unsupported recipe {value:?} (use uniform|mixed)"
        ))),
    }
}

/// The higher-precision method the mixed recipe uses for sensitive tensors.
fn upgraded_method(base: &QuantMethod) -> Option<QuantMethod> {
    let name = match base.family {
        'x' => return None,
        'k' | 'n' | 't' | 'c' if base.bits < 6 => "k6".to_string(),
        _ => return None,
    };
    parse_quant_method(&name).ok()
}

/// Builds the per-tensor mixed-recipe overrides for an indexed container.
fn plan_mixed_recipe_for_index(
    roles: &ContainerRoles,
    index: &TensorIndex<'_>,
    names: &[(&str, usize)],
    base: &QuantMethod,
) -> Result<HashMap<String, QuantMethod>, QuantizeError> {
    let mut entries = Vec::with_capacity(names.len());
    for &(name, pos) in names {
        let info = tensor_info_at(index, pos)?;
        entries.push((name, info.shape));
    }
    Ok(plan_mixed_recipe_with_roles(
        roles,
        entries
            .iter()
            .map(|(name, shape)| (*name, shape.as_slice())),
        base,
    ))
}

#[cfg(test)]
fn plan_mixed_recipe<'a>(
    names: impl Iterator<Item = &'a str> + Clone,
    base: &QuantMethod,
) -> HashMap<String, QuantMethod> {
    const DEFAULT_2D: &[usize] = &[64, 64];
    plan_mixed_recipe_with_roles(
        &ContainerRoles::default(),
        names.map(|name| (name, DEFAULT_2D)),
        base,
    )
}

/// Returns the tensors the mixed recipe protects or upgrades, mapped to their
/// override method.
///
/// Architecture-derived `ControlGate` tensors (such as Gated DeltaNet decay/beta
/// projections and sparse-attention indexers) and MoE `Router` tensors stay in
/// float (`keep`); `PredictionHead` sidecars move up to `q8`; output heads (or
/// tied token embeddings) and `_M`-selected 2-D mixer/FFN output projections
/// move up to `k6`.
fn plan_mixed_recipe_with_roles<'a>(
    roles: &ContainerRoles,
    tensors: impl Iterator<Item = (&'a str, &'a [usize])> + Clone,
    base: &QuantMethod,
) -> HashMap<String, QuantMethod> {
    if base.keep {
        return HashMap::new();
    }
    let keep_method = parse_quant_method("keep").ok();
    let q8_method = (base.bits < 8)
        .then(|| parse_quant_method("q8").ok())
        .flatten();
    let upgraded = upgraded_method(base);

    let mut plan: HashMap<String, QuantMethod> = HashMap::new();
    let mut layer_count: HashMap<&str, usize> = HashMap::new();
    let mut v_proj_count: HashMap<&str, usize> = HashMap::new();
    let mut has_head = false;
    for (name, _) in tensors.clone() {
        if let Some((prefix, index)) = layer_of(name) {
            let count = layer_count.entry(prefix).or_insert(0);
            *count = (*count).max(index + 1);
            if name.ends_with(".self_attn.v_proj.weight") {
                *v_proj_count.entry(prefix).or_insert(0) += 1;
            }
        }
        if is_output_head(name) {
            has_head = true;
        }
    }

    for (name, shape) in tensors {
        let cls = roles.classify(name, shape);
        if cls.default_action == mantle_engine::RoleAction::MandatoryKeep {
            continue;
        }
        match cls.role {
            mantle_engine::TensorRole::ControlGate | mantle_engine::TensorRole::Router => {
                if let Some(ref keep) = keep_method {
                    plan.insert(name.to_owned(), keep.clone());
                }
                continue;
            }
            mantle_engine::TensorRole::PredictionHead => {
                if let Some(ref q8) = q8_method {
                    plan.insert(name.to_owned(), q8.clone());
                }
                continue;
            }
            mantle_engine::TensorRole::RoutedExpert => {
                continue;
            }
            _ => {}
        }

        if shape.len() != 2 {
            continue;
        }
        let Some(ref up) = upgraded else {
            continue;
        };
        if is_output_head(name) || (!has_head && is_tied_embedding_candidate(name)) {
            plan.insert(name.to_owned(), up.clone());
            continue;
        }
        if is_value_or_down_projection(name)
            && let Some((prefix, index)) = layer_of(name)
        {
            let total_layers = *layer_count.get(prefix).unwrap_or(&0);
            let is_v = name.ends_with(".self_attn.v_proj.weight");
            let sparse_or_gqa_v = is_v
                && (shape[0].saturating_mul(2) <= shape[1]
                    || v_proj_count
                        .get(prefix)
                        .copied()
                        .unwrap_or(0)
                        .saturating_mul(2)
                        <= total_layers);
            if sparse_or_gqa_v || use_more_bits(index, total_layers) {
                plan.insert(name.to_owned(), up.clone());
            }
        }
    }
    plan
}

fn is_output_head(name: &str) -> bool {
    const HEADS: &[(&str, &str)] = &[
        ("lm_head.weight", ".lm_head.weight"),
        ("output.weight", ".output.weight"),
        ("diffusion_head.weight", ".diffusion_head.weight"),
        ("ar_head.weight", ".ar_head.weight"),
    ];
    HEADS
        .iter()
        .any(|&(exact, suffix)| name == exact || name.ends_with(suffix))
}

fn is_tied_embedding_candidate(name: &str) -> bool {
    name == "embed_tokens.weight"
        || name.ends_with(".embed_tokens.weight")
        || name == "tok_embeddings.weight"
        || name.ends_with(".tok_embeddings.weight")
}

fn is_value_or_down_projection(name: &str) -> bool {
    name.ends_with(".self_attn.v_proj.weight")
        || name.ends_with(".linear_attn.out_proj.weight")
        || name.ends_with(".mamba.out_proj.weight")
        || name.ends_with(".ssm.out_proj.weight")
        || name.ends_with(".down_proj.weight")
        || name.ends_with(".feed_forward.w2.weight")
}

/// Splits `"<prefix>.layers.<i>.<rest>"` into prefix and `i`.
fn layer_of(name: &str) -> Option<(&str, usize)> {
    let (prefix, start) = match name.rfind(".layers.") {
        Some(index) => (&name[..index], index + ".layers.".len()),
        None => {
            if !name.starts_with("layers.") {
                return None;
            }
            ("", "layers.".len())
        }
    };
    let rest = name.get(start..)?;
    let end = rest.find('.')?;
    if end == 0 {
        return None;
    }
    let index: i64 = rest.get(..end)?.parse().ok()?;
    if index < 0 {
        return None;
    }
    Some((prefix, index as usize))
}

/// llama.cpp's layer selection for its `_M` recipes.
fn use_more_bits(index: usize, count: usize) -> bool {
    let eighth = count / 8;
    index < eighth || index >= 7 * count / 8 || (index - eighth) % 3 == 2
}

// ---------------------------------------------------------------------------
// Assignments and codebooks
// ---------------------------------------------------------------------------

struct QuantAssignments {
    default_method: QuantMethod,
    globs: Vec<QuantGlob>,
    budget: u64,
}

struct QuantGlob {
    pattern: String,
    literal_len: usize,
    is_glob: bool,
    method: QuantMethod,
}

fn glob_match(pattern: &str, text: &str) -> bool {
    let (p, t) = (pattern.as_bytes(), text.as_bytes());
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star_p, mut star_t) = (None, 0usize);
    while ti < t.len() {
        if pi < p.len() && p[pi] == t[ti] {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == b'*' {
            star_p = Some(pi);
            pi += 1;
            star_t = ti;
        } else if let Some(sp) = star_p {
            pi = sp + 1;
            star_t += 1;
            ti = star_t;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == b'*' {
        pi += 1;
    }
    pi == p.len()
}

impl QuantGlob {
    fn new(pattern: String, method: QuantMethod) -> Self {
        let is_glob = pattern.contains('*');
        let literal_len = pattern.bytes().filter(|&b| b != b'*').count();
        Self {
            pattern,
            literal_len,
            is_glob,
            method,
        }
    }

    fn matches(&self, name: &str) -> bool {
        if self.is_glob {
            glob_match(&self.pattern, name)
        } else {
            name == self.pattern
        }
    }
}

impl QuantAssignments {
    fn method_for(&self, name: &str) -> QuantMethod {
        for glob in &self.globs {
            if glob.matches(name) {
                return glob.method.clone();
            }
        }
        self.default_method.clone()
    }

    fn matches_any(&self, name: &str) -> bool {
        self.globs.iter().any(|glob| glob.matches(name))
    }
}

fn assignments_for_only(
    patterns: &[String],
    method: &QuantMethod,
) -> Result<QuantAssignments, QuantizeError> {
    let mut globs = Vec::with_capacity(patterns.len());
    for pattern in patterns {
        if pattern.trim().is_empty() {
            return Err(QuantizeError::invalid(
                "quantize: --only pattern cannot be empty",
            ));
        }
        globs.push(QuantGlob::new(pattern.clone(), method.clone()));
    }
    Ok(QuantAssignments {
        default_method: parse_quant_method("keep")?,
        globs,
        budget: 0,
    })
}

fn json_string(
    object: &serde_json::Map<String, serde_json::Value>,
    key: &str,
    what: &str,
) -> Result<Option<String>, QuantizeError> {
    match object.get(key) {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::String(value)) => Ok(Some(value.clone())),
        Some(_) => Err(QuantizeError::invalid(format!(
            "{what}: {key} is not a string"
        ))),
    }
}

/// Reads and validates a per-tensor assignment file.
fn load_quant_assignments(path: &Path) -> Result<QuantAssignments, QuantizeError> {
    let raw = std::fs::read(path)
        .map_err(|err| QuantizeError::invalid(format!("read assignments: {err}")))?;
    let value: serde_json::Value =
        serde_json::from_slice(&raw).map_err(|source| QuantizeError::Json {
            what: format!("parse assignments {}", path.display()),
            source,
        })?;
    let object = value.as_object().ok_or_else(|| {
        QuantizeError::invalid(format!(
            "parse assignments {}: not a JSON object",
            path.display()
        ))
    })?;

    let default_name = json_string(object, "default", "assignments")?
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| "nq4-64".to_string());
    let default_method =
        parse_quant_method(&default_name).map_err(|err| err.prefixed("assignments default: "))?;

    let budget = match object.get("budget_bytes") {
        None | Some(serde_json::Value::Null) => 0,
        Some(serde_json::Value::Number(number)) => number.as_u64().ok_or_else(|| {
            QuantizeError::invalid("assignments: budget_bytes is not an unsigned integer")
        })?,
        Some(_) => {
            return Err(QuantizeError::invalid(
                "assignments: budget_bytes is not an unsigned integer",
            ));
        }
    };

    let mut globs = Vec::new();
    if let Some(tensors) = object.get("tensors")
        && !tensors.is_null()
    {
        let tensors = tensors
            .as_object()
            .ok_or_else(|| QuantizeError::invalid("assignments: tensors is not a JSON object"))?;
        for (pattern, method_value) in tensors {
            let method_name = method_value.as_str().ok_or_else(|| {
                QuantizeError::invalid(format!("assignments {pattern:?}: method is not a string"))
            })?;
            let method = parse_quant_method(method_name)
                .map_err(|err| err.prefixed(&format!("assignments {pattern:?}: ")))?;
            globs.push(QuantGlob::new(pattern.clone(), method));
        }
    }
    globs.sort_by(|a, b| {
        a.is_glob
            .cmp(&b.is_glob)
            .then_with(|| b.literal_len.cmp(&a.literal_len))
            .then_with(|| a.pattern.cmp(&b.pattern))
    });

    Ok(QuantAssignments {
        default_method,
        globs,
        budget,
    })
}

// ---------------------------------------------------------------------------
// Paths
// ---------------------------------------------------------------------------

/// Resolves the output path: `--output`, else `<input stem>.quant.mcf` next to
/// the input.
fn resolve_quant_out(
    input: &Path,
    output: Option<&Path>,
) -> Result<(PathBuf, bool), QuantizeError> {
    if input.as_os_str().is_empty() {
        return Err(QuantizeError::invalid("input path required"));
    }
    if let Some(output) = output.filter(|output| !output.as_os_str().is_empty()) {
        return Ok((output.to_path_buf(), false));
    }
    let stem = match input.extension() {
        Some(ext) if ext.eq_ignore_ascii_case("mcf") => input.file_stem(),
        _ => input.file_name(),
    };
    let mut name = stem.unwrap_or_default().to_os_string();
    name.push(".quant.mcf");
    Ok((input.with_file_name(name), true))
}

fn same_path(a: &Path, b: &Path) -> bool {
    match (std::path::absolute(a), std::path::absolute(b)) {
        (Ok(left), Ok(right)) => left == right,
        _ => a == b,
    }
}

fn resolve_shared_factor(
    name: &str,
    cols: usize,
    method: &QuantMethod,
    calibration: Option<&crate::importance::Calibration>,
) -> Result<Option<std::sync::Arc<HessianFactor>>, QuantizeError> {
    match calibration {
        Some(cal) if cal.has_shared_factor(name) => match method.family {
            'n' | 't' => cal
                .factor_slice(name, 0, cols)
                .map_err(|err| QuantizeError::tensor(name, err.to_string())),
            'c' => cal
                .factor_fwht64_slice(name, 0, cols)
                .map_err(|err| QuantizeError::tensor(name, err.to_string())),
            _ => Ok(None),
        },
        _ => Ok(None),
    }
}

fn validate_stacked_shape_and_importance(
    name: &str,
    [experts, rows_per_expert, cols]: [usize; 3],
    method: &QuantMethod,
    min_override: Option<f32>,
    max_override: Option<f32>,
    importance: Option<&crate::importance::ImportanceTensor>,
) -> Result<(), QuantizeError> {
    if experts == 0 || rows_per_expert == 0 || cols == 0 {
        return Err(QuantizeError::invalid("invalid tensor shape"));
    }
    if method.keep || !mcf::is_stacked_quant_dtype(method.dtype) {
        return Err(QuantizeError::tensor(
            name,
            format!(
                "method {} ({}) cannot quantize a rank-3 stacked tensor (use nq4-*, tq-*, tc*-*, or keep)",
                method.name, method.dtype
            ),
        ));
    }
    if let Some(imp) = importance {
        if imp.slices != experts {
            return Err(QuantizeError::tensor(
                name,
                format!("importance has {} slices, the tensor {experts}", imp.slices),
            ));
        }
        if imp.cols != cols {
            return Err(QuantizeError::tensor(
                name,
                format!("importance has {} columns, the tensor {cols}", imp.cols),
            ));
        }
    }
    if let (Some(minimum), Some(maximum)) = (min_override, max_override)
        && minimum > maximum
    {
        return Err(QuantizeError::invalid("min-clip greater than max-clip"));
    }
    Ok(())
}

fn build_stacked_slice_calibration<'a>(
    name: &str,
    cols: usize,
    method: &QuantMethod,
    importance: Option<&'a crate::importance::ImportanceTensor>,
    calibration: Option<&'a crate::importance::Calibration>,
    shared_factor: Option<&'a HessianFactor>,
    expert: usize,
) -> mcf::Result<mcf::SliceCalibration<'a>> {
    let factor = if let Some(shared) = shared_factor {
        Some(Cow::Borrowed(shared))
    } else {
        let per_expert = match calibration {
            Some(cal) if matches!(method.family, 'n' | 't') => cal
                .factor_slice(name, expert, cols)
                .map_err(|err| mcf::McfError::Import(err.to_string()))?,
            Some(cal) if method.family == 'c' => cal
                .factor_fwht64_slice(name, expert, cols)
                .map_err(|err| mcf::McfError::Import(err.to_string()))?,
            _ => None,
        };
        per_expert
            .map(|arc| Cow::Owned(std::sync::Arc::try_unwrap(arc).unwrap_or_else(|a| (*a).clone())))
    };
    let importance = match importance {
        Some(imp) => Some(
            imp.slice(expert)
                .ok_or(mcf::McfError::InvalidInput("importance slice out of range"))?,
        ),
        None => None,
    };
    let own_importance = match (importance, &factor) {
        (None, Some(factor)) => crate::importance::normalised(factor.diag()),
        _ => None,
    };
    Ok(mcf::SliceCalibration {
        importance,
        own_importance,
        factor,
    })
}

/// Encodes one rank-3 `[experts, rows_per_expert, cols]` stacked tensor.
///
/// Per-expert importance and calibration factors are sliced from the supplied
/// files by expert index; a shared 2-D calibration factor applies to every
/// expert.
#[allow(clippy::too_many_arguments)]
pub(crate) fn quantize_stacked_tensor<'a>(
    name: &str,
    source: &[f32],
    experts: usize,
    rows_per_expert: usize,
    cols: usize,
    method: &QuantMethod,
    min_override: Option<f32>,
    max_override: Option<f32>,
    importance: Option<&'a crate::importance::ImportanceTensor>,
    calibration: Option<&'a crate::importance::Calibration>,
) -> Result<(Vec<u8>, f32, f32), QuantizeError> {
    quantize_stacked_tensor_with_tc_cuda(
        name,
        source,
        experts,
        rows_per_expert,
        cols,
        method,
        min_override,
        max_override,
        importance,
        calibration,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn quantize_stacked_tensor_with_tc_cuda<'a>(
    name: &str,
    source: &[f32],
    experts: usize,
    rows_per_expert: usize,
    cols: usize,
    method: &QuantMethod,
    min_override: Option<f32>,
    max_override: Option<f32>,
    importance: Option<&'a crate::importance::ImportanceTensor>,
    calibration: Option<&'a crate::importance::Calibration>,
    tc_cuda: Option<&mut TcCudaState>,
) -> Result<(Vec<u8>, f32, f32), QuantizeError> {
    validate_stacked_shape_and_importance(
        name,
        [experts, rows_per_expert, cols],
        method,
        min_override,
        max_override,
        importance,
    )?;
    let expected = experts
        .checked_mul(rows_per_expert)
        .and_then(|n| n.checked_mul(cols))
        .ok_or_else(|| QuantizeError::invalid("tensor too large"))?;
    if source.len() != expected {
        return Err(QuantizeError::invalid("tensor size mismatch"));
    }
    let (minimum, maximum) = min_max_finite(source)?;
    let (mut min_clip, mut max_clip) = (minimum, maximum);
    if let (Some(minimum), Some(maximum)) = (min_override, max_override) {
        min_clip = minimum;
        max_clip = maximum;
    }
    let clipped;
    let source = if min_override.is_none() || max_override.is_none() {
        let largest = minimum.abs().max(maximum.abs());
        min_clip = -largest;
        max_clip = largest;
        source
    } else if minimum < min_clip || maximum > max_clip {
        clipped = source
            .iter()
            .map(|&value| clamp_value(value, min_clip, max_clip))
            .collect::<Vec<_>>();
        clipped.as_slice()
    } else {
        source
    };
    let shared_factor = resolve_shared_factor(name, cols, method, calibration)?;
    let calibrated = |expert: usize| -> mcf::Result<mcf::SliceCalibration<'_>> {
        build_stacked_slice_calibration(
            name,
            cols,
            method,
            importance,
            calibration,
            shared_factor.as_deref(),
            expert,
        )
    };
    let group = method.block_size;
    let encoded = match method.family {
        'q' if method.dtype == DType::Q8 => {
            let total_rows = experts
                .checked_mul(rows_per_expert)
                .ok_or_else(|| QuantizeError::invalid("tensor too large"))?;
            encode_q_tensor(source, total_rows, cols, method.bits)
                .map(|payload| (DType::Q8, payload))
        }
        'n' => {
            mcf::encode_nq_tensor_stacked(source, experts, rows_per_expert, cols, group, calibrated)
        }
        't' => {
            mcf::encode_tq_tensor_stacked(source, experts, rows_per_expert, cols, group, calibrated)
        }
        'c' => {
            let slice_elems = rows_per_expert * cols;
            if let Some(cuda_state) = tc_cuda
                && let Some((dt, payload)) = cuda_state.encode_stacked_from_slices(
                    name,
                    experts,
                    rows_per_expert,
                    cols,
                    method.bits,
                    group,
                    shared_factor.as_deref(),
                    |expert, dst| {
                        let start = expert * slice_elems;
                        dst.copy_from_slice(&source[start..start + slice_elems]);
                        Ok(())
                    },
                    &calibrated,
                )?
            {
                Ok((dt, payload))
            } else {
                mcf::encode_tc_tensor_stacked(
                    source,
                    experts,
                    rows_per_expert,
                    cols,
                    method.bits,
                    group,
                    calibrated,
                )
            }
        }
        _ => {
            return Err(QuantizeError::tensor(
                name,
                format!(
                    "method {} ({}) cannot quantize a rank-3 stacked tensor (use q8, nq4-*, tq-*, tc*-*, or keep)",
                    method.name, method.dtype
                ),
            ));
        }
    };
    let (dtype, payload) = encoded.map_err(|err| match err {
        mcf::McfError::Import(message) => QuantizeError::tensor(name, message),
        other => QuantizeError::tensor_mcf(name, other),
    })?;
    if dtype != method.dtype {
        return Err(QuantizeError::invalid(format!(
            "{} dtype mismatch: encoded {}",
            method.name, dtype.0
        )));
    }
    Ok((payload, min_clip, max_clip))
}

/// Streams a rank-3 native expert payload (`NVFP4`, `MXFP8`, or `MXFP4`) into a
/// stacked `nq4`/`tq`/`tc` tensor one expert slice at a time without
/// materializing the full `[experts, rows, cols]` f32 buffer in RAM.
#[allow(clippy::too_many_arguments)]
fn quantize_stacked_native_tensor(
    name: &str,
    raw: &[u8],
    format: mcf::ExpertFormat,
    shape: &[u64],
    method: &QuantMethod,
    min_override: Option<f32>,
    max_override: Option<f32>,
    importance: Option<&crate::importance::ImportanceTensor>,
    calibration: Option<&crate::importance::Calibration>,
    tc_cuda: Option<&mut TcCudaState>,
) -> Result<(Vec<u8>, f32, f32), QuantizeError> {
    let experts = shape[0] as usize;
    let rows_per_expert = shape[1] as usize;
    let cols = shape[2] as usize;
    validate_stacked_shape_and_importance(
        name,
        [experts, rows_per_expert, cols],
        method,
        min_override,
        max_override,
        importance,
    )?;
    let layout = mcf::native_experts_layout(format, shape, raw.len())
        .map_err(|source| QuantizeError::tensor_mcf(name, source))?;
    let shared_factor = resolve_shared_factor(name, cols, method, calibration)?;
    let extrema = std::sync::Mutex::new((f32::INFINITY, f32::NEG_INFINITY));
    let load_slice = |expert: usize, dst: &mut [f32]| -> mcf::Result<()> {
        mcf::decode_native_expert_slice_to_f32(raw, &layout, expert, dst)?;
        let (s_min, s_max) =
            min_max_finite(dst).map_err(|e| mcf::McfError::Import(e.to_string()))?;
        if let Ok(mut guard) = extrema.lock() {
            guard.0 = guard.0.min(s_min);
            guard.1 = guard.1.max(s_max);
        }
        if let (Some(lo), Some(hi)) = (min_override, max_override)
            && (s_min < lo || s_max > hi)
        {
            for value in dst.iter_mut() {
                *value = clamp_value(*value, lo, hi);
            }
        }
        Ok(())
    };
    let slice_cal = |expert: usize| -> mcf::Result<mcf::SliceCalibration<'_>> {
        build_stacked_slice_calibration(
            name,
            cols,
            method,
            importance,
            calibration,
            shared_factor.as_deref(),
            expert,
        )
    };
    let group = method.block_size;
    let encoded = match method.family {
        'n' => mcf::encode_nq_tensor_stacked_from_slices(
            experts,
            rows_per_expert,
            cols,
            group,
            load_slice,
            slice_cal,
        ),
        't' => mcf::encode_tq_tensor_stacked_from_slices(
            experts,
            rows_per_expert,
            cols,
            group,
            load_slice,
            slice_cal,
        ),
        'c' => {
            let gpu_res = if let Some(cuda_state) = tc_cuda {
                cuda_state.encode_stacked_from_slices(
                    name,
                    experts,
                    rows_per_expert,
                    cols,
                    method.bits,
                    group,
                    shared_factor.as_deref(),
                    &load_slice,
                    &slice_cal,
                )?
            } else {
                None
            };
            if let Some((dt, payload)) = gpu_res {
                Ok((dt, payload))
            } else {
                if let Ok(mut guard) = extrema.lock() {
                    *guard = (f32::INFINITY, f32::NEG_INFINITY);
                }
                mcf::encode_tc_tensor_stacked_from_slices(
                    experts,
                    rows_per_expert,
                    cols,
                    method.bits,
                    group,
                    load_slice,
                    slice_cal,
                )
            }
        }
        _ => {
            return Err(QuantizeError::tensor(
                name,
                format!(
                    "method {} ({}) cannot stream native experts (use nq4-*, tq-*, or tc*-*)",
                    method.name, method.dtype
                ),
            ));
        }
    };
    let (dtype, payload) = encoded.map_err(|err| match err {
        mcf::McfError::Import(message) => QuantizeError::tensor(name, message),
        other => QuantizeError::tensor_mcf(name, other),
    })?;
    if dtype != method.dtype {
        return Err(QuantizeError::invalid(format!(
            "{} dtype mismatch: encoded {}",
            method.name, dtype.0
        )));
    }
    let (min_clip, max_clip) = match (min_override, max_override) {
        (Some(lo), Some(hi)) => (lo, hi),
        _ => {
            let (lo, hi) = *extrema
                .lock()
                .map_err(|_| QuantizeError::invalid("extrema lock poisoned"))?;
            let largest = lo.abs().max(hi.abs());
            (-largest, largest)
        }
    };
    Ok((payload, min_clip, max_clip))
}

fn validate_tensor_method(
    name: &str,
    info: &TensorInfo,
    method: &QuantMethod,
) -> Result<(), QuantizeError> {
    if info.shape.len() == 3 && !method.keep && !mcf::is_stacked_quant_dtype(method.dtype) {
        return Err(QuantizeError::tensor(
            name,
            format!(
                "method {} ({}) cannot quantize a rank-3 stacked tensor (use q8, nq4-*, tq-*, tc*-*, or keep)",
                method.name, method.dtype
            ),
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Tensor reading
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub(crate) struct TensorInfo {
    pub(crate) dtype: DType,
    pub(crate) shape: Vec<usize>,
    pub(crate) shard_index: u32,
    pub(crate) data_off: u64,
    pub(crate) data_size: u64,
}

pub(crate) fn sorted_tensors<'a>(
    index: &TensorIndex<'a>,
) -> Result<Vec<(&'a str, usize)>, QuantizeError> {
    let mut names = Vec::with_capacity(index.count());
    for position in 0..index.count() {
        names.push((index.name(position)?, position));
    }
    if !index.is_sorted_by_name() {
        names.sort_unstable();
    }
    Ok(names)
}

pub(crate) fn tensor_info_at(
    index: &TensorIndex<'_>,
    position: usize,
) -> Result<TensorInfo, QuantizeError> {
    let entry = index.entry(position)?;
    let shape_u64 = index.shape(position)?;
    let mut shape = Vec::with_capacity(shape_u64.len());
    for dimension in shape_u64 {
        if dimension == 0 {
            return Err(QuantizeError::invalid("invalid dim 0"));
        }
        if dimension > (usize::MAX >> 1) as u64 {
            return Err(QuantizeError::invalid("dimension too large"));
        }
        shape.push(dimension as usize);
    }
    Ok(TensorInfo {
        dtype: entry.dtype,
        shape,
        shard_index: entry.shard_index,
        data_off: entry.data_off,
        data_size: entry.data_size,
    })
}

pub(crate) fn tensor_info(
    index: &TensorIndex<'_>,
    name: &str,
) -> Result<TensorInfo, QuantizeError> {
    let position = index
        .find(name)
        .ok_or_else(|| QuantizeError::invalid("mcfstore: tensor not found"))?;
    tensor_info_at(index, position)
}

pub(crate) fn shape_as_u64(shape: &[usize]) -> Vec<u64> {
    shape.iter().map(|dimension| *dimension as u64).collect()
}

pub(crate) fn num_elements_usize(shape: &[usize]) -> Result<usize, QuantizeError> {
    if shape.is_empty() {
        return Ok(1);
    }
    let mut count: usize = 1;
    for dimension in shape {
        if *dimension == 0 {
            return Err(QuantizeError::invalid("invalid dim 0"));
        }
        count = count
            .checked_mul(*dimension)
            .ok_or_else(|| QuantizeError::invalid("tensor too large"))?;
    }
    Ok(count)
}

pub(crate) fn validate_payload(
    info: &TensorInfo,
    name: &str,
    data: &Section,
) -> Result<(), QuantizeError> {
    validate_tensor_range(info.data_off, info.data_size, data)
        .map_err(|source| QuantizeError::tensor_mcf(name, source))?;

    let wanted = expected_tensor_size(&shape_as_u64(&info.shape), info.dtype)
        .map_err(|source| QuantizeError::tensor_mcf(name, source))?;
    if wanted != info.data_size {
        return Err(QuantizeError::tensor(
            name,
            format!(
                "tensor {name}: data size mismatch (want {wanted}, have {})",
                info.data_size
            ),
        ));
    }
    Ok(())
}

pub(crate) fn read_tensor_f32(
    file: &File,
    info: &TensorInfo,
    name: &str,
    data: &Section,
) -> Result<Vec<f32>, QuantizeError> {
    validate_payload(info, name, data)?;
    let raw = file
        .read_range(info.data_off, info.data_size)
        .map_err(|source| QuantizeError::tensor_mcf(name, source))?;
    let elements = num_elements_usize(&info.shape)
        .map_err(|err| QuantizeError::tensor(name, format!("tensor {name}: {err}")))?;

    match info.dtype {
        DType::F32 => Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .take(elements)
            .map(|chunk| f32::from_le_bytes(*chunk))
            .collect()),
        DType::BF16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .take(elements)
            .map(|chunk| mcf::bf16_to_f32(u16::from_le_bytes(*chunk)))
            .collect()),
        DType::F16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .take(elements)
            .map(|chunk| mcf::fp16_to_f32(u16::from_le_bytes(*chunk)))
            .collect()),
        DType::NVFP4 | DType::MXFP8 | DType::MXFP4 => {
            let format = match info.dtype {
                DType::MXFP8 => mcf::ExpertFormat::MxFp8,
                DType::MXFP4 => mcf::ExpertFormat::MxFp4,
                _ => mcf::ExpertFormat::NvFp4,
            };
            let layout = mcf::native_experts_layout(format, &shape_as_u64(&info.shape), raw.len())
                .map_err(|source| QuantizeError::tensor_mcf(name, source))?;
            let mut out = vec![0.0f32; elements];
            mcf::decode_native_experts_to_f32(&raw, &layout, &mut out)
                .map_err(|source| QuantizeError::tensor_mcf(name, source))?;
            Ok(out)
        }
        other if other.is_aq() => {
            let shape_u64 = shape_as_u64(&info.shape);
            let layout = mcf::aq_payload_layout_for(&shape_u64, other)
                .map_err(|source| QuantizeError::tensor_mcf(name, source))?;
            let rows = layout.rows as usize;
            let cols = layout.cols as usize;
            let mut out = vec![0.0f32; elements];
            for r in 0..rows {
                mcf::decode_aq_row(&raw, &layout, r, &mut out[r * cols..(r + 1) * cols])
                    .map_err(|source| QuantizeError::tensor_mcf(name, source))?;
            }
            Ok(out)
        }
        other => Err(QuantizeError::tensor(
            name,
            format!("tensor {name}: unsupported dtype {}", other.0),
        )),
    }
}

// ---------------------------------------------------------------------------
// Quantization
// ---------------------------------------------------------------------------

fn min_max_finite(source: &[f32]) -> Result<(f32, f32), QuantizeError> {
    if source.is_empty() {
        return Err(QuantizeError::invalid("empty tensor"));
    }
    let mut minimum = f32::INFINITY;
    let mut maximum = f32::NEG_INFINITY;
    for value in source {
        if value.is_nan() || value.is_infinite() {
            return Err(QuantizeError::invalid("tensor contains NaN or Inf"));
        }
        if *value < minimum {
            minimum = *value;
        }
        if *value > maximum {
            maximum = *value;
        }
    }
    Ok((minimum, maximum))
}

fn clamp_value(value: f32, minimum: f32, maximum: f32) -> f32 {
    if value < minimum {
        minimum
    } else if value > maximum {
        maximum
    } else {
        value
    }
}

/// Lazy CUDA encoder wrapper for `tc2`/`tc3` trellis quantisation.
pub(crate) struct TcCudaState {
    try_cuda: bool,
    allow_fallback: bool,
    #[cfg(feature = "cuda")]
    encoder: Option<mantle_cuda::TcCudaEncoder>,
    #[cfg(feature = "cuda")]
    failed: bool,
    #[cfg(feature = "cuda")]
    logged: bool,
}

impl TcCudaState {
    pub(crate) fn from_backend(requested: &str) -> Result<Self, QuantizeError> {
        let (try_cuda, allow_fallback) =
            crate::probe::resolve_backend(requested).map_err(QuantizeError::invalid)?;
        Ok(Self {
            try_cuda,
            allow_fallback,
            #[cfg(feature = "cuda")]
            encoder: None,
            #[cfg(feature = "cuda")]
            failed: false,
            #[cfg(feature = "cuda")]
            logged: false,
        })
    }

    #[cfg(feature = "cuda")]
    fn encoder_mut(&mut self) -> Result<Option<&mut mantle_cuda::TcCudaEncoder>, QuantizeError> {
        if !self.try_cuda || self.failed {
            return Ok(None);
        }
        if self.encoder.is_none() {
            match mantle_cuda::TcCudaEncoder::new() {
                Ok(enc) => self.encoder = Some(enc),
                Err(err) => {
                    if self.allow_fallback {
                        eprintln!("quantize: tc CUDA unavailable ({err}); using CPU encoder");
                        self.failed = true;
                        return Ok(None);
                    }
                    return Err(QuantizeError::invalid(format!(
                        "quantize: cuda init: {err}"
                    )));
                }
            }
        }
        if !self.logged {
            eprintln!("quantize: using CUDA encoder for tc2/tc3 tensors");
            self.logged = true;
        }
        Ok(self.encoder.as_mut())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_tensor(
        &mut self,
        name: &str,
        src: &[f32],
        rows: usize,
        cols: usize,
        bits: u32,
        group: u32,
        importance: Option<&[f32]>,
        factor: Option<&HessianFactor>,
    ) -> Result<Option<(DType, Vec<u8>)>, QuantizeError> {
        if factor.is_some_and(|f| f.is_act_order() || !cols.is_multiple_of(mcf::TC_BLOCK_SIZE)) {
            return Ok(None);
        }
        #[cfg(feature = "cuda")]
        {
            if let Some(enc) = self.encoder_mut()? {
                match enc.encode_tc_tensor(src, rows, cols, bits, group, importance, factor) {
                    Ok(res) => return Ok(Some(res)),
                    Err(err) if self.allow_fallback => {
                        eprintln!(
                            "quantize: {name}: tc CUDA encode failed ({err}); falling back to CPU"
                        );
                        self.failed = true;
                        self.encoder = None;
                    }
                    Err(err) => return Err(QuantizeError::tensor(name, err.to_string())),
                }
            }
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (
                self.try_cuda,
                self.allow_fallback,
                name,
                src,
                rows,
                cols,
                bits,
                group,
                importance,
                factor,
            );
        }
        Ok(None)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_stacked_from_slices<'a, L, F>(
        &mut self,
        name: &str,
        experts: usize,
        rows_per_expert: usize,
        cols: usize,
        bits: u32,
        group: u32,
        shared_factor: Option<&HessianFactor>,
        load_slice: L,
        slice_cal: F,
    ) -> Result<Option<(DType, Vec<u8>)>, QuantizeError>
    where
        L: FnMut(usize, &mut [f32]) -> mcf::Result<()>,
        F: FnMut(usize) -> mcf::Result<mcf::SliceCalibration<'a>>,
    {
        if shared_factor
            .is_some_and(|f| f.is_act_order() || !cols.is_multiple_of(mcf::TC_BLOCK_SIZE))
        {
            return Ok(None);
        }
        #[cfg(feature = "cuda")]
        {
            if let Some(enc) = self.encoder_mut()? {
                match enc.encode_tc_stacked_from_slices(
                    experts,
                    rows_per_expert,
                    cols,
                    bits,
                    group,
                    shared_factor,
                    load_slice,
                    slice_cal,
                ) {
                    Ok(res) => return Ok(Some(res)),
                    Err(err) if self.allow_fallback => {
                        eprintln!(
                            "quantize: {name}: tc CUDA encode failed ({err}); falling back to CPU"
                        );
                        self.failed = true;
                        self.encoder = None;
                    }
                    Err(err) => return Err(QuantizeError::tensor(name, err.to_string())),
                }
            }
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (
                self.try_cuda,
                self.allow_fallback,
                name,
                experts,
                rows_per_expert,
                cols,
                bits,
                group,
                shared_factor,
                load_slice,
                slice_cal,
            );
        }
        Ok(None)
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn quantize_tensor<'a>(
    name: &str,
    source: impl Into<Cow<'a, [f32]>>,
    rows: usize,
    cols: usize,
    method: &QuantMethod,
    min_override: Option<f32>,
    max_override: Option<f32>,
    importance: Option<&[f32]>,
    factor: Option<&HessianFactor>,
) -> Result<(Vec<u8>, f32, f32), QuantizeError> {
    quantize_tensor_with_tc_cuda(
        name,
        source,
        rows,
        cols,
        method,
        min_override,
        max_override,
        importance,
        factor,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn quantize_tensor_with_tc_cuda<'a>(
    name: &str,
    source: impl Into<Cow<'a, [f32]>>,
    rows: usize,
    cols: usize,
    method: &QuantMethod,
    min_override: Option<f32>,
    max_override: Option<f32>,
    importance: Option<&[f32]>,
    factor: Option<&HessianFactor>,
    tc_cuda: Option<&mut TcCudaState>,
) -> Result<(Vec<u8>, f32, f32), QuantizeError> {
    if rows == 0 || cols == 0 {
        return Err(QuantizeError::invalid("invalid tensor shape"));
    }
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| QuantizeError::invalid("tensor too large"))?;
    let mut source = source.into();
    if source.len() != expected {
        return Err(QuantizeError::invalid("tensor size mismatch"));
    }

    let (minimum, maximum) = min_max_finite(&source)?;
    let mut min_clip = minimum;
    let mut max_clip = maximum;
    if let (Some(minimum), Some(maximum)) = (min_override, max_override) {
        min_clip = minimum;
        max_clip = maximum;
    }
    if min_clip > max_clip {
        return Err(QuantizeError::invalid("min-clip greater than max-clip"));
    }

    if !matches!(method.family, 'q' | 'k' | 'g' | 'n' | 't' | 'c') {
        return Err(QuantizeError::invalid("unsupported quantization family"));
    }

    if min_override.is_none() || max_override.is_none() {
        let largest = minimum.abs().max(maximum.abs());
        min_clip = -largest;
        max_clip = largest;
    } else if minimum < min_clip || maximum > max_clip {
        // The converter owns its input and clips in place. Probes share a
        // borrowed source across candidates and normally never need a copy.
        for value in source.to_mut() {
            *value = clamp_value(*value, min_clip, max_clip);
        }
    }

    let source = source.as_ref();
    match method.family {
        'q' => {
            let payload = encode_q_tensor(source, rows, cols, method.bits)
                .map_err(|source| QuantizeError::tensor_mcf(name, source))?;
            Ok((payload, min_clip, max_clip))
        }
        'k' => {
            let payload = encode_k_tensor_weighted(source, rows, cols, method.bits, importance)
                .map_err(|source| QuantizeError::tensor_mcf(name, source))?;
            Ok((payload, min_clip, max_clip))
        }
        'n' | 't' | 'c' => {
            let group = method.block_size;
            let encoded = match (method.family, factor) {
                ('n', None) => encode_nq_tensor_weighted(source, rows, cols, group, importance),
                ('n', Some(f)) => {
                    encode_nq_tensor_calibrated(source, rows, cols, group, importance, f)
                }
                ('t', None) => encode_tq_tensor_weighted(source, rows, cols, group, importance),
                ('t', Some(f)) => {
                    encode_tq_tensor_calibrated(source, rows, cols, group, importance, f)
                }
                ('c', _) => {
                    let gpu_res = match tc_cuda {
                        Some(cuda_state) => cuda_state.encode_tensor(
                            name,
                            source,
                            rows,
                            cols,
                            method.bits,
                            group,
                            importance,
                            factor,
                        )?,
                        None => None,
                    };
                    if let Some((dt, payload)) = gpu_res {
                        Ok((dt, payload))
                    } else if let Some(f) = factor {
                        encode_tc_tensor_calibrated(
                            source,
                            rows,
                            cols,
                            method.bits,
                            group,
                            importance,
                            f,
                        )
                    } else {
                        encode_tc_tensor_weighted(
                            source,
                            rows,
                            cols,
                            method.bits,
                            group,
                            importance,
                        )
                    }
                }
                _ => unreachable!("handled by outer match"),
            };
            let (dtype, payload) =
                encoded.map_err(|source| QuantizeError::tensor_mcf(name, source))?;
            if dtype != method.dtype {
                return Err(QuantizeError::invalid(format!(
                    "{} dtype mismatch: encoded {}",
                    method.name, dtype.0
                )));
            }
            Ok((payload, min_clip, max_clip))
        }
        _ => Err(QuantizeError::invalid("unsupported quantization family")),
    }
}

// ---------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------

struct QuantizeOptions {
    input: PathBuf,
    output: PathBuf,
    method: QuantMethod,
    provenance_method: String,
    recipe: Recipe,
    assignments: Option<QuantAssignments>,
    require_assignment_match: bool,
    budget_bytes: Option<u64>,
    min_clip: Option<f32>,
    max_clip: Option<f32>,
    importance: Option<HashMap<String, crate::importance::ImportanceTensor>>,
    calibration: Option<crate::importance::Calibration>,
    backend: String,
    progress: usize,
    include_integrity: bool,
    tokenizer_dir: Option<PathBuf>,
    split_size: Option<u64>,
}

impl QuantizeOptions {
    fn effective_budget(&self) -> Option<u64> {
        let budget = self.budget_bytes?;
        match &self.assignments {
            Some(assignments) if assignments.budget != 0 => Some(assignments.budget),
            _ => Some(budget),
        }
    }
}

fn run_quantize(opts: &QuantizeOptions) -> Result<PathBuf, QuantizeError> {
    let set = ContainerSet::open(&opts.input)?;
    let file = set.primary();

    let index_section = file
        .section(SectionType::TENSOR_INDEX)
        .ok_or_else(|| QuantizeError::invalid("mcf: missing tensor index section"))?;
    let index_limit = mcf::section_size_limit(SectionType::TENSOR_INDEX).unwrap_or(256 << 20);
    let index_bytes = file.read_section_bounded(index_section, index_limit)?;
    if index_bytes.is_empty() {
        return Err(QuantizeError::invalid("mcf: empty tensor index section"));
    }
    let index = TensorIndex::parse(&index_bytes)?;
    let data_sections = validate_split_tensor_store(&set, &index)?;
    let roles = ContainerRoles::from_file(file);

    let names = sorted_tensors(&index)?;

    if opts.require_assignment_match
        && let Some(assignments) = &opts.assignments
        && !names.iter().any(|&(name, _)| assignments.matches_any(name))
    {
        return Err(QuantizeError::invalid(
            "quantize: --only pattern(s) matched no tensors",
        ));
    }

    let recipe_plan = if opts.recipe == Recipe::Mixed {
        let plan = plan_mixed_recipe_for_index(&roles, &index, &names, &opts.method)?;
        eprintln!("mixed recipe upgraded_tensors={}", plan.len());
        plan
    } else {
        HashMap::new()
    };

    let (staged, output) = crate::staged::StagedOutput::create(&opts.output)?;
    let mut tracker = SplitTracker::new(opts.output.clone(), staged, opts.split_size)?;
    let mut writer = Writer::new(output)?;
    // A per-tensor plan can pick a 64-byte-aligned dtype that the global
    // method does not, so check every method the plan can use.
    let plan_quantizes = opts.method.dtype.requires_aligned64()
        || recipe_plan
            .values()
            .any(|method| method.dtype.requires_aligned64())
        || opts.assignments.as_ref().is_some_and(|assignments| {
            assignments.default_method.dtype.requires_aligned64()
                || assignments
                    .globs
                    .iter()
                    .any(|glob| glob.method.dtype.requires_aligned64())
        });
    if plan_quantizes {
        writer.add_flags(FLAG_TENSOR_DATA_ALIGNED64)?;
    }

    let prior_provenance = read_integrity_metadata(file).ok().and_then(|(_, p)| p);
    let mut chat_template_sha256 = extract_chat_template_sha256(file);
    let mut scratch = Vec::new();

    for section in file.sections() {
        match section.ty {
            SectionType::TENSOR_INDEX
            | SectionType::TENSOR_DATA
            | SectionType::QUANT_INFO
            | SectionType::AUX_DATA
            | SectionType::SPLIT_MANIFEST => {
                continue;
            }
            SectionType::TOKENIZER_JSON
            | SectionType::TOKENIZER_CONFIG_JSON
            | SectionType::TEKKEN_JSON
            | SectionType::TIKTOKEN_MODEL
            | SectionType::VOCAB_JSON
            | SectionType::MERGES_TXT
                if opts.tokenizer_dir.is_some() =>
            {
                continue;
            }
            SectionType::MODEL_INFO => {
                let bytes = file.read_section(section)?;
                let mut info = decode_model_info(&bytes)?;
                if info.model_role().is_none() {
                    let hf = file
                        .read_metadata_section(SectionType::HF_CONFIG_JSON)?
                        .unwrap_or_default();
                    crate::pack::apply_model_role(&mut info, &hf)
                        .map_err(|err| QuantizeError::invalid(format!("quantize: {err}")))?;
                }
                let encoded = encode_model_info(&info)?;
                let mut dst = writer.begin_section(section.ty, section.version)?;
                dst.write_all(&encoded)?;
                dst.end()?;
            }
            _ => {
                let mut dst = writer.begin_section(section.ty, section.version)?;
                crate::pack::copy_payload(
                    &mut dst,
                    section.offset,
                    section.size,
                    &mut scratch,
                    |at, buf| file.read_range_into(at, buf),
                )?;
                dst.end()?;
            }
        }
    }
    if let Some(dir) = &opts.tokenizer_dir {
        chat_template_sha256 = crate::pack::write_tokenizer_sections_from_dir(&mut writer, dir)
            .map_err(|err| QuantizeError::invalid(format!("quantize: {err}")))?;
    }

    let mut records: Vec<TensorIndexRecord> = Vec::with_capacity(names.len());
    let mut quant_records: Vec<QuantRecord> = Vec::with_capacity(names.len());
    let mut quantized_bytes: u64 = 0;

    // Records for tensors the source already coded, by source index
    // position, so a kept tensor keeps its block geometry and clip range.
    let mut prior_quant: HashMap<usize, QuantRecord> = HashMap::new();
    if let Some(section) = file.section(SectionType::QUANT_INFO) {
        let quant_limit = mcf::section_size_limit(SectionType::QUANT_INFO).unwrap_or(64 << 20);
        let bytes = file.read_section_bounded(section, quant_limit)?;
        for record in mcf::QuantInfo::parse(&bytes)?.records() {
            let record = record?;
            prior_quant.insert(record.tensor_index as usize, record);
        }
    }

    let has_untied_head = names.iter().any(|&(n, _)| is_output_head(n));

    let mut tc_cuda = TcCudaState::from_backend(&opts.backend)?;

    let mut tensor_data =
        writer.begin_section(SectionType::TENSOR_DATA, QUANT_TENSOR_DATA_VERSION)?;

    for (position, &(name, source_position)) in names.iter().enumerate() {
        if opts.progress > 0 && position % opts.progress == 0 {
            eprintln!(
                "quantizing tensor progress={}/{} name={name}",
                position,
                names.len()
            );
        }

        let info = tensor_info_at(&index, source_position)?;
        let src_shard = set.shard(info.shard_index)?;
        let src_data_section = data_sections
            .get(info.shard_index as usize)
            .and_then(|s| s.as_ref())
            .ok_or_else(|| QuantizeError::invalid("mcf: missing tensor data section"))?;
        let shape = shape_as_u64(&info.shape);

        let mut method = opts.method.clone();
        if let Some(assignments) = &opts.assignments {
            method = assignments.method_for(name);
        }
        if let Some(upgraded) = recipe_plan.get(name) {
            method = upgraded.clone();
        }
        let quantizable = roles.is_quantizable(name, &info.shape);
        if quantizable && is_quantizable_dtype(info.dtype) {
            validate_tensor_method(name, &info, &method)?;
        }
        // `keep` copies the payload unchanged, for leave-one-out tests.
        let should_quantize = quantizable && is_quantizable_dtype(info.dtype) && !method.keep;
        // A coded tensor can only be carried over: coding it again would
        // round the already-rounded values a second time. Native NVFP4,
        // MXFP8, and QAT aq4 weights may be re-quantized, or carried over
        // with any existing QuantInfo record preserved.
        let is_native_quant_source =
            matches!(info.dtype, DType::NVFP4 | DType::MXFP8 | DType::MXFP4) || info.dtype.is_aq();
        let carried = if info.dtype.requires_aligned64() && !is_native_quant_source {
            if !method.keep {
                return Err(QuantizeError::tensor(
                    name,
                    format!(
                        "already quantized as {}; assign it keep to carry it over",
                        info.dtype
                    ),
                ));
            }
            Some(prior_quant.get(&source_position).copied().ok_or_else(|| {
                QuantizeError::tensor(name, "quantized without a QuantInfo record")
            })?)
        } else if is_native_quant_source && !should_quantize {
            prior_quant.get(&source_position).copied()
        } else {
            None
        };

        let (data_size, out_dtype, min_clip, max_clip, offset) = if should_quantize {
            let importance_entry = opts
                .importance
                .as_ref()
                .and_then(|vectors| vectors.get(name));
            let (payload, min_clip, max_clip) = if info.shape.len() == 3
                && matches!(info.dtype, DType::NVFP4 | DType::MXFP8 | DType::MXFP4)
                && matches!(method.family, 'n' | 't' | 'c')
            {
                validate_payload(&info, name, src_data_section)?;
                let raw = src_shard
                    .read_range(info.data_off, info.data_size)
                    .map_err(|source| QuantizeError::tensor_mcf(name, source))?;
                let format = match info.dtype {
                    DType::MXFP8 => mcf::ExpertFormat::MxFp8,
                    DType::MXFP4 => mcf::ExpertFormat::MxFp4,
                    _ => mcf::ExpertFormat::NvFp4,
                };
                quantize_stacked_native_tensor(
                    name,
                    &raw,
                    format,
                    &shape,
                    &method,
                    opts.min_clip,
                    opts.max_clip,
                    importance_entry,
                    opts.calibration.as_ref(),
                    Some(&mut tc_cuda),
                )
                .map_err(|err| match err {
                    QuantizeError::Invalid(message) => QuantizeError::tensor(name, message),
                    other => other,
                })?
            } else {
                let values = read_tensor_f32(src_shard, &info, name, src_data_section)?;
                if info.shape.len() == 3 {
                    quantize_stacked_tensor_with_tc_cuda(
                        name,
                        &values,
                        info.shape[0],
                        info.shape[1],
                        info.shape[2],
                        &method,
                        opts.min_clip,
                        opts.max_clip,
                        importance_entry,
                        opts.calibration.as_ref(),
                        Some(&mut tc_cuda),
                    )
                    .map_err(|err| match err {
                        QuantizeError::Invalid(message) => QuantizeError::tensor(name, message),
                        other => other,
                    })?
                } else {
                    let (rows, cols) = (info.shape[0], info.shape[1]);
                    let importance = importance_entry.and_then(|imp| imp.slice(0));
                    if let Some(vector) = importance_entry
                        && vector.slices != 1
                    {
                        return Err(QuantizeError::tensor(
                            name,
                            format!("importance has {} slices, the tensor is 2-D", vector.slices),
                        ));
                    }
                    if let Some(vector) = importance
                        && vector.len() != cols
                    {
                        return Err(QuantizeError::tensor(
                            name,
                            format!("importance has {} columns, the tensor {cols}", vector.len()),
                        ));
                    }
                    // A tied token-embedding table acts as both the Layer-0 row
                    // lookup and the final lm_head projection. Running Cholesky
                    // GPTQ feedback against final_norm(h) pushes rounding error
                    // into final_norm(h)'s nullspace, corrupting Layer-0 input
                    // embeddings, so tied tables blend uniform lookup weight
                    // with lm_head importance and omit cross-column feedback.
                    let is_tied_lookup = !has_untied_head
                        && is_tied_embedding_candidate(name)
                        && roles
                            .cfg
                            .as_ref()
                            .is_none_or(|hf| hf.tie_word_embeddings != Some(false));
                    let raw_factor = match &opts.calibration {
                        Some(calibration)
                            if matches!(method.family, 'k' | 'n' | 't') && !is_tied_lookup =>
                        {
                            calibration
                                .factor_slice(name, 0, cols)
                                .map_err(|err| QuantizeError::tensor(name, err.to_string()))?
                        }
                        Some(calibration) if method.family == 'c' && !is_tied_lookup => calibration
                            .factor_fwht64_slice(name, 0, cols)
                            .map_err(|err| QuantizeError::tensor(name, err.to_string()))?,
                        _ => None,
                    };
                    let factor = if method.family == 'k' {
                        None
                    } else {
                        raw_factor.clone()
                    };
                    // Without an importance file, the diagonal the factor was
                    // built from is the same statistic.
                    let derived = match (importance, &raw_factor) {
                        (None, Some(f)) => crate::importance::normalised(f.diag()),
                        (None, None) if is_tied_lookup => opts
                            .calibration
                            .as_ref()
                            .and_then(|cal| cal.factor_slice(name, 0, cols).ok().flatten())
                            .and_then(|f| crate::importance::normalised(f.diag())),
                        _ => None,
                    };
                    let base_imp = importance.or(derived.as_deref());
                    let blended_tied: Option<Vec<f32>> = if is_tied_lookup {
                        base_imp.map(|imp| imp.iter().map(|&v| 0.5 + 0.5 * v).collect())
                    } else {
                        None
                    };
                    let effective_imp = blended_tied.as_deref().or(base_imp);
                    let encoded = quantize_tensor_with_tc_cuda(
                        name,
                        values,
                        rows,
                        cols,
                        &method,
                        opts.min_clip,
                        opts.max_clip,
                        effective_imp,
                        factor.as_deref(),
                        Some(&mut tc_cuda),
                    )
                    .map_err(|err| match err {
                        QuantizeError::Invalid(message) => QuantizeError::tensor(name, message),
                        other => other,
                    })?;
                    drop(factor);
                    drop(raw_factor);
                    if let Some(cal) = &opts.calibration {
                        cal.release_tensor(name);
                    }
                    encoded
                }
            };
            let size = payload.len() as u64;
            quantized_bytes = quantized_bytes
                .checked_add(size)
                .ok_or_else(|| QuantizeError::tensor(name, "quantized payload size overflow"))?;
            if let Some(budget) = opts.effective_budget()
                && quantized_bytes > budget
            {
                return Err(QuantizeError::invalid(format!(
                    "quantize: quantized payloads total {quantized_bytes} bytes after {name}, exceeding budget {budget} bytes"
                )));
            }
            if tracker.needs_roll(tensor_data.current_abs_offset()?, 64, size) {
                tensor_data.end()?;
                writer = tracker.advance_shard(writer)?;
                tensor_data =
                    writer.begin_section(SectionType::TENSOR_DATA, QUANT_TENSOR_DATA_VERSION)?;
            }
            tensor_data.align(64)?;
            let offset = tensor_data.current_abs_offset()?;
            tensor_data.write_all(&payload)?;
            (size, method.dtype, min_clip, max_clip, offset)
        } else {
            validate_payload(&info, name, src_data_section)?;
            if tracker.needs_roll(tensor_data.current_abs_offset()?, 64, info.data_size) {
                tensor_data.end()?;
                writer = tracker.advance_shard(writer)?;
                tensor_data =
                    writer.begin_section(SectionType::TENSOR_DATA, QUANT_TENSOR_DATA_VERSION)?;
            }
            tensor_data.align(64)?;
            let offset = tensor_data.current_abs_offset()?;
            crate::pack::copy_payload(
                &mut tensor_data,
                info.data_off,
                info.data_size,
                &mut scratch,
                |at, buf| src_shard.read_range_into(at, buf),
            )
            .map_err(|source| QuantizeError::tensor_mcf(name, source))?;
            (info.data_size, info.dtype, 0.0, 0.0, offset)
        };

        tracker.record_tensor(out_dtype);
        let tensor_index = records.len() as u32;
        records.push(TensorIndexRecord {
            name: name.to_owned(),
            dtype: out_dtype,
            shape,
            shard_index: tracker.current_shard(),
            data_off: offset,
            data_size,
        });

        if let Some(record) = carried {
            quant_records.push(QuantRecord {
                tensor_index,
                ..record
            });
        } else if should_quantize {
            quant_records.push(QuantRecord {
                tensor_index,
                method: out_dtype.0 as u8,
                domain: QuantDomain::Weights as u8,
                block_size: method.block_size as u16,
                super_size: method.super_size as u16,
                min_clip,
                max_clip,
            });
        }
    }

    tensor_data.end()?;

    if let Some(budget) = opts.effective_budget() {
        if quantized_bytes > budget {
            return Err(QuantizeError::invalid(format!(
                "quantize: quantized payloads total {quantized_bytes} bytes, exceeding budget {budget} bytes"
            )));
        }
        eprintln!("quantized payload budget used={quantized_bytes} budget={budget}");
    }

    let quant_payload = encode_quant_info_section(&quant_records)?;
    let preserved_aux = mcf::extract_preserved_aux_entries(file)?;
    let provenance = Provenance {
        source_repo: prior_provenance
            .as_ref()
            .and_then(|p| p.source_repo.clone()),
        source_revision: prior_provenance
            .as_ref()
            .and_then(|p| p.source_revision.clone()),
        tool: Some(format!("mantle {}", mantle_app::VERSION)),
        operation: Some("quantize".to_string()),
        quant_method: Some(opts.provenance_method.clone()),
        chat_template_sha256,
    };
    let committed = tracker.finalise_all(
        writer,
        &records,
        Some(&quant_payload),
        &preserved_aux,
        opts.include_integrity,
        Some(&provenance),
    )?;
    if committed.len() > 1 {
        eprintln!("quantize: wrote {} split shards", committed.len());
    }
    committed
        .into_iter()
        .next()
        .ok_or_else(|| QuantizeError::invalid("quantize: missing primary output"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_methods() {
        let method = parse_quant_method("K4").expect("k4");
        assert_eq!(method.name, "k4");
        assert_eq!(method.family, 'k');

        for removed in [
            "q4", "k2", "k3", "int4", "int8", "uq2", "uq3", "uq4", "uq5", "uq6", "uq7", "uq8",
            "gq4", "gq2-32", "gq4-128",
        ] {
            let err = parse_quant_method(removed)
                .expect_err("method must be removed")
                .to_string();
            assert!(
                err.contains("removed"),
                "{removed} error should say removed: {err}"
            );
        }

        let method = parse_quant_method("nq4").expect("bare nq4 alias");
        assert_eq!(method.name, "nq4-64");
        assert_eq!((method.family, method.block_size), ('n', 64));
        assert_eq!(method.dtype, mcf::nq_dtype(64).unwrap());

        let method = parse_quant_method("NQ4").expect("uppercase bare nq4 alias");
        assert_eq!(method.name, "nq4-64");
        assert_eq!(method.dtype, mcf::nq_dtype(64).unwrap());

        let method = parse_quant_method("NQ4-64").expect("nq4-64");
        assert_eq!(method.name, "nq4-64");
        assert_eq!((method.family, method.block_size), ('n', 64));
        assert_eq!(method.dtype, mcf::nq_dtype(64).unwrap());

        let method = parse_quant_method("tq-256").expect("tq-256");
        assert_eq!(method.name, "tq-256");
        assert_eq!(
            (method.family, method.block_size, method.super_size),
            ('t', 256, 256)
        );

        let method = parse_quant_method("tc2-64").expect("tc2-64");
        assert_eq!(method.name, "tc2-64");
        assert_eq!(
            (
                method.family,
                method.bits,
                method.block_size,
                method.super_size
            ),
            ('c', 2, 64, 64)
        );
        let method = parse_quant_method("TC3-128").expect("tc3-128");
        assert_eq!(method.name, "tc3-128");
        assert_eq!(
            (
                method.family,
                method.bits,
                method.block_size,
                method.super_size
            ),
            ('c', 3, 128, 64)
        );

        // Other table families require an explicit group because it sets the size.
        for bad in [
            "tq", "tc2", "tc3", "nq4-16", "tq-32", "tc2-32", "tc4-64", "nq3-32", "tq-x",
        ] {
            assert!(parse_quant_method(bad).is_err(), "{bad} must be refused");
        }
    }

    #[test]
    fn default_method_is_nq4_64() {
        use clap::Parser;

        #[derive(Parser)]
        struct Wrapper {
            #[command(flatten)]
            args: QuantizeArgs,
        }

        let parsed = Wrapper::try_parse_from(["mantle", "in.mcf", "out.mcf"]).expect("parse args");
        assert_eq!(parsed.args.method, "nq4-64");

        let dir = std::env::temp_dir().join(format!("mantle-quantize-def-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("assignments.json");
        std::fs::write(&path, r#"{"tensors": {}}"#).unwrap();
        let assignments = load_quant_assignments(&path).expect("assignments");
        assert_eq!(assignments.default_method.name, "nq4-64");
        assert_eq!(assignments.default_method.dtype, mcf::nq_dtype(64).unwrap());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The mixed recipe's upgrade must reach the table families too, or
    /// `--recipe mixed` would quietly do nothing for them.
    #[test]
    fn mixed_recipe_upgrades_the_table_families() {
        for base in ["nq4-32", "tq-128", "tc2-64", "tc3-128"] {
            let method = parse_quant_method(base).expect("method");
            assert_eq!(upgraded_method(&method).expect("upgrade").name, "k6");
        }
    }

    /// `keep` copies a tensor unchanged, so one tensor can be quantised and the
    /// rest left identical.
    #[test]
    fn keep_is_a_method_of_its_own() {
        let method = parse_quant_method("KEEP").expect("keep");
        assert!(method.keep);
        assert_eq!(method.name, "keep");
        assert_eq!(method.family, 'x');
        assert!(!method.dtype.requires_aligned64());
        assert!(
            upgraded_method(&method).is_none(),
            "the mixed recipe cannot upgrade a kept tensor"
        );
        // A keep base must not make the writer claim 64-byte alignment.
        assert!(!parse_quant_method("k4").expect("k4").keep);
    }

    /// An assignment of `keep` leaves that tensor alone while the others are
    /// quantised.
    #[test]
    fn assignments_can_keep_one_tensor() {
        let dir = std::env::temp_dir().join(format!("mantle-quantize-keep-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("assignments.json");
        std::fs::write(
            &path,
            r#"{
              "default": "keep",
              "tensors": {"model.layers.0.self_attn.q_proj.weight": "k4"}
            }"#,
        )
        .unwrap();
        let assignments = load_quant_assignments(&path).expect("assignments");
        assert!(assignments.default_method.keep);
        assert!(assignments.method_for("model.norm.weight").keep);
        let chosen = assignments.method_for("model.layers.0.self_attn.q_proj.weight");
        assert_eq!(chosen.name, "k4");
        assert!(!chosen.keep);
    }

    #[test]
    fn parse_method_errors() {
        for bad in ["gq", "gq1", "gq9", "gq4-16", "gq4-x", "gqx"] {
            assert!(parse_quant_method(bad).is_err(), "{bad} accepted");
        }
        for bad in ["uq5", "uq6", "uq7", "uq8"] {
            assert!(parse_quant_method(bad).is_err(), "{bad} accepted");
        }
        assert!(parse_quant_method("int8").is_err());
        assert!(parse_quant_method("bogus").is_err());
    }

    #[test]
    fn mixed_recipe_head_and_layers() {
        let mut names = vec![
            "lm_head.weight".to_string(),
            "model.embed_tokens.weight".to_string(),
            "model.norm.weight".to_string(),
        ];
        for layer in 0..16 {
            for suffix in [
                "self_attn.q_proj.weight",
                "self_attn.v_proj.weight",
                "mlp.down_proj.weight",
                "mlp.up_proj.weight",
            ] {
                names.push(format!("model.layers.{layer}.{suffix}"));
            }
        }
        let base = parse_quant_method("k4").expect("k4");
        let plan = plan_mixed_recipe(names.iter().map(String::as_str), &base);
        assert_eq!(
            plan.get("lm_head.weight").map(|m| m.name.as_str()),
            Some("k6")
        );
        for layer in [0, 1, 4, 7, 10, 13, 14, 15] {
            assert!(plan.contains_key(&format!("model.layers.{layer}.self_attn.v_proj.weight")));
            assert!(plan.contains_key(&format!("model.layers.{layer}.mlp.down_proj.weight")));
        }
        assert!(!plan.contains_key("model.layers.2.self_attn.v_proj.weight"));
    }

    #[test]
    fn mixed_recipe_tied_head_and_stacks() {
        let mut names = vec![
            "model.language_model.embed_tokens.weight".to_string(),
            "model.language_model.embed_tokens_per_layer.weight".to_string(),
        ];
        for layer in 0..8 {
            for suffix in ["self_attn.v_proj.weight", "feed_forward.w2.weight"] {
                names.push(format!("model.language_model.layers.{layer}.{suffix}"));
            }
        }
        for layer in 0..3 {
            names.push(format!(
                "model.vision_tower.encoder.layers.{layer}.self_attn.v_proj.weight"
            ));
        }
        let base = parse_quant_method("k4").expect("k4");
        let plan = plan_mixed_recipe(names.iter().map(String::as_str), &base);
        assert!(plan.contains_key("model.language_model.embed_tokens.weight"));
        for layer in [0, 3, 6, 7] {
            assert!(plan.contains_key(&format!(
                "model.language_model.layers.{layer}.self_attn.v_proj.weight"
            )));
            assert!(plan.contains_key(&format!(
                "model.language_model.layers.{layer}.feed_forward.w2.weight"
            )));
        }
        assert_eq!(
            plan.get("model.vision_tower.encoder.layers.2.self_attn.v_proj.weight")
                .map(|m| m.name.as_str()),
            Some("k6")
        );
        assert!(!plan.contains_key("model.vision_tower.encoder.layers.1.self_attn.v_proj.weight"));
    }

    #[test]
    fn mixed_recipe_protects_control_gates_routers_and_hybrid_out_proj() {
        let mut tensors: Vec<(&str, &[usize])> = vec![
            ("model.language_model.embed_tokens.weight", &[248320, 1024]),
            ("mtp.layers.0.self_attn.q_proj.weight", &[1024, 1024]),
        ];
        let mut dynamic: Vec<String> = Vec::new();
        for layer in 0..8 {
            dynamic.push(format!(
                "model.language_model.layers.{layer}.linear_attn.in_proj_a.weight"
            ));
            dynamic.push(format!(
                "model.language_model.layers.{layer}.linear_attn.in_proj_b.weight"
            ));
            dynamic.push(format!(
                "model.language_model.layers.{layer}.linear_attn.out_proj.weight"
            ));
            dynamic.push(format!(
                "model.language_model.layers.{layer}.mlp.gate.weight"
            ));
            dynamic.push(format!(
                "model.language_model.layers.{layer}.mlp.shared_expert_gate.weight"
            ));
            dynamic.push(format!(
                "model.language_model.layers.{layer}.mlp.experts.down_proj"
            ));
        }
        for name in &dynamic {
            let shape: &[usize] = if name.ends_with(".experts.down_proj") {
                &[8, 64, 64]
            } else {
                &[64, 64]
            };
            tensors.push((name.as_str(), shape));
        }

        let base = parse_quant_method("nq4-32").expect("nq4-32");
        let plan =
            plan_mixed_recipe_with_roles(&ContainerRoles::default(), tensors.into_iter(), &base);

        // Tied embedding moves to k6; MTP prediction head moves to q8.
        assert_eq!(
            plan.get("model.language_model.embed_tokens.weight")
                .map(|m| m.name.as_str()),
            Some("k6")
        );
        assert_eq!(
            plan.get("mtp.layers.0.self_attn.q_proj.weight")
                .map(|m| m.name.as_str()),
            Some("q8")
        );

        // Control gates and routers stay in float on every layer; rank-3 routed
        // experts are never assigned 2-D-only k6; hybrid linear_attn.out_proj
        // upgrades to k6 on _M layers [0, 3, 6, 7].
        for layer in 0..8 {
            for gate in [
                "linear_attn.in_proj_a.weight",
                "linear_attn.in_proj_b.weight",
                "mlp.gate.weight",
                "mlp.shared_expert_gate.weight",
            ] {
                let key = format!("model.language_model.layers.{layer}.{gate}");
                assert_eq!(
                    plan.get(&key).map(|m| m.name.as_str()),
                    Some("keep"),
                    "{key} must stay in float"
                );
            }
            let expert = format!("model.language_model.layers.{layer}.mlp.experts.down_proj");
            assert!(
                !plan.contains_key(&expert),
                "rank-3 routed expert {expert} must not upgrade to k6"
            );
        }
        for layer in [0, 3, 6, 7] {
            let out_proj =
                format!("model.language_model.layers.{layer}.linear_attn.out_proj.weight");
            assert_eq!(plan.get(&out_proj).map(|m| m.name.as_str()), Some("k6"));
        }
        assert!(!plan.contains_key("model.language_model.layers.1.linear_attn.out_proj.weight"));
    }

    #[test]
    fn q4_is_not_produced() {
        let err = parse_quant_method("q4").expect_err("q4 was removed");
        assert!(err.to_string().contains("was removed"), "{err}");
        assert!(err.to_string().contains("use k4 or nq4-32"), "{err}");
        assert!(parse_quant_method("k4").is_ok());
    }

    #[test]
    fn upgraded_method_maps_low_bits_to_k6() {
        let base = parse_quant_method("k4").expect("k4");
        let upgraded = upgraded_method(&base).expect("upgrade");
        assert_eq!(upgraded.name, "k6");
        assert!(upgraded_method(&parse_quant_method("k6").expect("k6")).is_none());
    }

    #[test]
    fn layer_of_splits_stacks() {
        assert_eq!(
            layer_of("model.layers.7.self_attn.v_proj.weight"),
            Some(("model", 7))
        );
        assert_eq!(layer_of("layers.3.attn.weight"), Some(("", 3)));
        assert_eq!(layer_of("model.layers..attn.weight"), None);
        assert_eq!(layer_of("model.layers.x.attn.weight"), None);
        assert_eq!(layer_of("model.norm.weight"), None);
    }

    #[test]
    fn relative_inputs_and_other_extensions() {
        let resolve = |input: &str| {
            resolve_quant_out(Path::new(input), None)
                .expect("resolve")
                .0
        };
        assert_eq!(resolve("foo.mcf"), PathBuf::from("foo.quant.mcf"));
        assert_eq!(
            resolve("dir/model.bin"),
            PathBuf::from("dir/model.bin.quant.mcf")
        );
        assert!(same_path(Path::new("a/./b.mcf"), Path::new("a/b.mcf")));
        assert!(!same_path(Path::new("a/b.mcf"), Path::new("a/c.mcf")));
    }

    #[test]
    fn output_resolution() {
        let input = Path::new("/models/foo.MCF");
        let (output, defaulted) = resolve_quant_out(input, None).expect("resolve");
        assert_eq!(output, PathBuf::from("/models/foo.quant.mcf"));
        assert!(defaulted);

        let explicit = Path::new("/tmp/out.mcf");
        let (output, defaulted) = resolve_quant_out(input, Some(explicit)).expect("resolve");
        assert_eq!(output, explicit);
        assert!(!defaulted);
    }

    fn sample_values(rows: usize, cols: usize) -> Vec<f32> {
        (0..rows * cols)
            .map(|index| ((index as f32 * 7.0) % 11.0 - 5.0) / 4.0)
            .collect()
    }

    #[test]
    fn quantize_tensor_records_symmetric_clip() {
        let method = parse_quant_method("k4").expect("k4");
        let mut values = sample_values(2, 70);
        values[3] = -3.5;
        values[17] = 2.25;
        let (payload, min_clip, max_clip) = quantize_tensor(
            "t",
            values.as_slice(),
            2,
            70,
            &method,
            None,
            None,
            None,
            None,
        )
        .expect("quantize");
        assert_eq!(min_clip, -3.5);
        assert_eq!(max_clip, 3.5);
        let expected = mcf::quant_payload_size(&[2, 70], method.dtype).expect("size");
        assert_eq!(payload.len() as u64, expected);
    }

    #[test]
    fn quantize_tensor_clamps_with_overrides() {
        let method = parse_quant_method("q8").expect("q8");
        let mut values = sample_values(1, 70);
        values[0] = 9.0;
        values[1] = -9.0;
        let (payload, min_clip, max_clip) = quantize_tensor(
            "t",
            values.as_slice(),
            1,
            70,
            &method,
            Some(-2.0),
            Some(2.0),
            None,
            None,
        )
        .expect("quantize");
        assert_eq!(min_clip, -2.0);
        assert_eq!(max_clip, 2.0);
        assert_eq!(&values[..2], &[9.0, -9.0], "borrowed inputs stay intact");
        values[0] = 2.0;
        values[1] = -2.0;
        assert_eq!(
            payload,
            encode_q_tensor(&values, 1, 70, method.bits).unwrap()
        );
    }

    #[test]
    fn quantize_tensor_rejects_bad_input() {
        let method = parse_quant_method("k4").expect("k4");
        let mut nan = vec![0.0f32; 4];
        nan[2] = f32::NAN;
        assert!(quantize_tensor("t", nan, 2, 2, &method, None, None, None, None).is_err());

        let short = vec![0.0f32; 3];
        assert!(quantize_tensor("t", short, 2, 2, &method, None, None, None, None).is_err());

        let values = sample_values(1, 70);
        let error = quantize_tensor(
            "t",
            values,
            1,
            70,
            &method,
            Some(2.0),
            Some(-2.0),
            None,
            None,
        )
        .expect_err("min above max");
        assert_eq!(error.to_string(), "min-clip greater than max-clip");
    }

    #[test]
    fn quantize_decodes_and_quantizes_rank3_native_experts() {
        let dir = std::env::temp_dir().join(format!("mantle-q-rank3-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let src = dir.join("src.mcf");
        let dst = dir.join("dst.mcf");

        let experts = 2usize;
        let rows = 2usize;
        let cols = 32usize;
        let shape = [experts as u64, rows as u64, cols as u64];
        let nv_codes = vec![0x31u8; experts * rows * cols / 2];
        let nv_scales = vec![0x38u8; experts * rows * cols / 16];
        let nv_payload = mcf::encode_native_experts(
            mcf::ExpertFormat::NvFp4,
            &shape,
            &nv_codes,
            &nv_scales,
            Some(&[1.0f32, 0.5f32]),
        )
        .expect("encode nvfp4");
        let mx_codes = vec![0x40u8; experts * rows * cols];
        let mx_scales = vec![127u8; experts * rows * cols / 32];
        let mx_payload = mcf::encode_native_experts(
            mcf::ExpertFormat::MxFp8,
            &shape,
            &mx_codes,
            &mx_scales,
            None,
        )
        .expect("encode mxfp8");

        let mut writer =
            mcf::Writer::new(std::fs::File::create(&src).expect("create src")).expect("writer");
        writer
            .add_flags(mcf::FLAG_TENSOR_DATA_ALIGNED64)
            .expect("flags");
        let mut data = writer
            .begin_section(mcf::SectionType::TENSOR_DATA, 1)
            .expect("begin");
        data.align(64).expect("align");
        let nv_off = data.current_abs_offset().expect("off");
        data.write_all(&nv_payload).expect("write nv");
        data.align(64).expect("align");
        let mx_off = data.current_abs_offset().expect("off");
        data.write_all(&mx_payload).expect("write mx");
        data.end().expect("end data");

        let records = vec![
            mcf::TensorIndexRecord {
                name: "layers.0.mlp.experts.gate_up_proj".to_string(),
                dtype: DType::NVFP4,
                shape: shape.to_vec(),
                shard_index: 0,
                data_off: nv_off,
                data_size: nv_payload.len() as u64,
            },
            mcf::TensorIndexRecord {
                name: "layers.20.mlp.experts.down_proj".to_string(),
                dtype: DType::MXFP8,
                shape: shape.to_vec(),
                shard_index: 0,
                data_off: mx_off,
                data_size: mx_payload.len() as u64,
            },
        ];
        let idx_bytes = encode_tensor_index_section(&records).expect("encode idx");
        writer
            .write_section(
                mcf::SectionType::TENSOR_INDEX,
                mcf::TENSOR_INDEX_VERSION,
                &idx_bytes,
            )
            .expect("write idx");
        writer.finalise().expect("finish src");

        let kept = dir.join("kept.mcf");
        quantize_with(&src, &kept, "keep", None).expect("keep native experts");
        {
            let file = File::map(&kept).unwrap();
            let index = TensorIndex::parse(
                file.section_data(file.section(SectionType::TENSOR_INDEX).unwrap())
                    .unwrap(),
            )
            .unwrap();
            validate_tensor_store(&file, &index).expect("native alignment and flag preserved");
            assert_eq!(index.tensor_data(&file, 0).unwrap(), nv_payload);
            assert_eq!(index.tensor_data(&file, 1).unwrap(), mx_payload);
        }

        run(QuantizeArgs {
            input_pos: None,
            input: Some(src.clone()),
            output_pos: None,
            output: Some(dst.clone()),
            method: "nq4-32".to_string(),
            recipe: "uniform".to_string(),
            min_clip: None,
            max_clip: None,
            assignments: None,
            importance: None,
            calibration: None,
            damp: mcf::DEFAULT_DAMP,
            act_order: false,
            budget_bytes: None,
            no_integrity: false,
            tokenizer_dir: None,
            only: Vec::new(),
            split_size: None,
            budget: None,
            methods: None,
            calibrate: false,
            corpus: None,
            calib_text: None,
            calib_tokens: 1024,
            calib_chunk: 256,
            calib_rows: 64,
            backend: "cpu".to_string(),
            capture_precision: "source".to_string(),
            save_calibration: None,
            keep: Vec::new(),
            pin: Vec::new(),
            floor: Vec::new(),
            no_arch_defaults: false,
            compare: false,
            no_verify: false,
        })
        .expect("quantize rank3 native experts");

        let out_file = mcf::File::map(&dst).expect("open dst");
        let idx_sec = out_file
            .section(mcf::SectionType::TENSOR_INDEX)
            .expect("idx sec");
        let out_idx = mcf::TensorIndex::parse(out_file.section_data(idx_sec).expect("idx data"))
            .expect("parse idx");
        assert_eq!(out_idx.count(), 2);
        let want_dtype = mcf::nq_dtype(32).expect("nq4-32 dtype");
        for i in 0..2 {
            let entry = out_idx.entry(i).expect("entry");
            assert_eq!(entry.dtype, want_dtype);
            assert_eq!(out_idx.shape(i).expect("shape"), shape);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn is_quantizable_shape_excludes_depthwise_convs() {
        let quantizable = |shape: &[usize]| {
            mantle_engine::classify_tensor_role_shape(None, None, "w", shape).role
                != mantle_engine::TensorRole::NonMatrix
        };
        assert!(!quantizable(&[2048]));
        assert!(quantizable(&[2048, 2048]));
        assert!(!quantizable(&[2048, 1, 7]));
        assert!(!quantizable(&[6144, 1, 4]));
        assert!(quantizable(&[128, 2304, 1152]));
        assert!(quantizable(&[2, 2, 32]));
        assert!(!quantizable(&[32, 3, 7, 7]));
    }

    #[test]
    fn quantize_preserves_rank3_depthwise_conv_kernel() {
        let dir = std::env::temp_dir().join(format!("mantle-q-conv-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let src = dir.join("src.mcf");
        let dst = dir.join("dst.mcf");

        let proj_shape = [4u64, 32u64];
        let proj_bytes: Vec<u8> = (0..(4 * 32))
            .flat_map(|i| (0x3c00u16.wrapping_add(i as u16)).to_le_bytes())
            .collect();
        let conv_shape = [75_001u64, 1, 7];
        let conv_bytes: Vec<u8> = (0..conv_shape.iter().product::<u64>())
            .flat_map(|i| (0x3f80u16 + (i % 251) as u16).to_le_bytes())
            .collect();

        let mut writer =
            mcf::Writer::new(std::fs::File::create(&src).expect("create src")).expect("writer");
        let mut data = writer
            .begin_section(mcf::SectionType::TENSOR_DATA, 1)
            .expect("begin");
        let proj_off = data.current_abs_offset().expect("off");
        data.write_all(&proj_bytes).expect("write proj");
        let conv_off = data.current_abs_offset().expect("off");
        data.write_all(&conv_bytes).expect("write conv");
        data.end().expect("end data");

        let records = vec![
            mcf::TensorIndexRecord {
                name: "model.layers.0.conv.conv.weight".to_string(),
                dtype: DType::BF16,
                shape: conv_shape.to_vec(),
                shard_index: 0,
                data_off: conv_off,
                data_size: conv_bytes.len() as u64,
            },
            mcf::TensorIndexRecord {
                name: "model.layers.0.self_attn.q_proj.weight".to_string(),
                dtype: DType::BF16,
                shape: proj_shape.to_vec(),
                shard_index: 0,
                data_off: proj_off,
                data_size: proj_bytes.len() as u64,
            },
        ];
        let idx_bytes = encode_tensor_index_section(&records).expect("encode idx");
        writer
            .write_section(
                mcf::SectionType::TENSOR_INDEX,
                mcf::TENSOR_INDEX_VERSION,
                &idx_bytes,
            )
            .expect("write idx");
        writer.finalise().expect("finish src");

        run(QuantizeArgs {
            input_pos: None,
            input: Some(src),
            output_pos: None,
            output: Some(dst.clone()),
            method: "q8".to_string(),
            recipe: "uniform".to_string(),
            min_clip: None,
            max_clip: None,
            assignments: None,
            importance: None,
            calibration: None,
            damp: mcf::DEFAULT_DAMP,
            act_order: false,
            budget_bytes: Some(mcf::quant_payload_size(&proj_shape, DType::Q8).unwrap()),
            no_integrity: false,
            tokenizer_dir: None,
            only: Vec::new(),
            split_size: None,
            budget: None,
            methods: None,
            calibrate: false,
            corpus: None,
            calib_text: None,
            calib_tokens: 1024,
            calib_chunk: 256,
            calib_rows: 64,
            backend: "cpu".to_string(),
            capture_precision: "source".to_string(),
            save_calibration: None,
            keep: Vec::new(),
            pin: Vec::new(),
            floor: Vec::new(),
            no_arch_defaults: false,
            compare: false,
            no_verify: false,
        })
        .expect("quantize preserves conv kernel");

        let out_file = mcf::File::map(&dst).expect("open dst");
        let idx_sec = out_file
            .section(mcf::SectionType::TENSOR_INDEX)
            .expect("idx sec");
        let out_idx = mcf::TensorIndex::parse(out_file.section_data(idx_sec).expect("idx data"))
            .expect("parse idx");
        let data_sec = out_file
            .section(mcf::SectionType::TENSOR_DATA)
            .expect("data sec");
        let out_data = out_file.section_data(data_sec).expect("data bytes");

        let conv_pos = out_idx
            .find("model.layers.0.conv.conv.weight")
            .expect("conv");
        let conv_entry = out_idx.entry(conv_pos).expect("conv entry");
        assert_eq!(conv_entry.dtype, DType::BF16);
        assert_eq!(conv_entry.data_off % 64, 0);
        assert_eq!(out_idx.shape(conv_pos).expect("conv shape"), conv_shape);
        let conv_start = (conv_entry.data_off - data_sec.offset) as usize;
        assert_eq!(
            &out_data[conv_start..conv_start + conv_entry.data_size as usize],
            conv_bytes.as_slice()
        );

        let proj_pos = out_idx
            .find("model.layers.0.self_attn.q_proj.weight")
            .expect("proj");
        assert_eq!(
            out_idx.entry(proj_pos).expect("proj entry").dtype,
            DType::Q8
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `--importance` and `--calibration` must reach the activation-aware
    /// encoders: the same method with and without either gives different
    /// payloads, a scalar method ignores both, and statistics of the wrong
    /// width are refused, not stretched.
    #[test]
    fn activation_files_reach_the_encoders_and_their_width_is_checked() {
        let dir = std::env::temp_dir().join(format!("mantle-q-imp-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let src = dir.join("src.mcf");
        let name = "model.layers.0.mlp.up_proj.weight";
        let (rows, cols) = (8usize, 256usize);
        let bytes: Vec<u8> = (0..rows * cols)
            .flat_map(|i| mcf::bf16_from_f32(((i * 37) % 101) as f32 / 50.0 - 1.0).to_le_bytes())
            .collect();
        let mut writer =
            mcf::Writer::new(std::fs::File::create(&src).expect("create src")).expect("writer");
        let mut data = writer
            .begin_section(mcf::SectionType::TENSOR_DATA, 1)
            .expect("begin");
        let off = data.current_abs_offset().expect("off");
        data.write_all(&bytes).expect("write");
        data.end().expect("end data");
        let records = vec![mcf::TensorIndexRecord {
            name: name.to_string(),
            dtype: DType::BF16,
            shape: vec![rows as u64, cols as u64],
            shard_index: 0,
            data_off: off,
            data_size: bytes.len() as u64,
        }];
        let idx_bytes = encode_tensor_index_section(&records).expect("encode idx");
        writer
            .write_section(
                mcf::SectionType::TENSOR_INDEX,
                mcf::TENSOR_INDEX_VERSION,
                &idx_bytes,
            )
            .expect("write idx");
        writer.finalise().expect("finish src");

        // One loud column, as a massive-activation channel gives.
        let mut loud = vec![1.0f32; cols];
        loud[5] = 1000.0;
        let imp = dir.join("imp.safetensors");
        let mut vectors = std::collections::BTreeMap::new();
        vectors.insert(
            name.to_string(),
            crate::importance::ImportanceTensor::single(loud),
        );
        crate::importance::write_map(&imp, &vectors).expect("write importance");
        let narrow = dir.join("narrow.safetensors");
        let mut short = std::collections::BTreeMap::new();
        short.insert(
            name.to_string(),
            crate::importance::ImportanceTensor::single(vec![1.0f32; cols - 1]),
        );
        crate::importance::write_map(&narrow, &short).expect("write narrow");

        // Input statistics from correlated rows, shared by a second tensor
        // that reads the same input, and a set one column short.
        let samples = 64usize;
        let moments_of = |width: usize| {
            let x: Vec<f32> = (0..samples * width)
                .map(|k| ((k / width * 7 + k % width % 9 * 3) % 23) as f32 / 11.0 - 1.0)
                .collect();
            let mut h = vec![0f32; width * width];
            for row in x.chunks_exact(width) {
                for i in 0..width {
                    for j in 0..width {
                        h[i * width + j] += row[i] * row[j] / samples as f32;
                    }
                }
            }
            std::sync::Arc::new(mantle_engine::taps::CapturedMoments {
                cols: width,
                rows: samples as u64,
                h,
            })
        };
        let calib = dir.join("calib.safetensors");
        let shared = moments_of(cols);
        let mut set = std::collections::BTreeMap::new();
        set.insert(name.to_string(), std::sync::Arc::clone(&shared));
        let alias = "model.layers.0.mlp.gate_proj.weight";
        set.insert(alias.to_string(), shared);
        // A square matrix that cannot be factored must not spoil other tensors.
        set.insert(
            "unused".into(),
            std::sync::Arc::new(mantle_engine::taps::CapturedMoments {
                cols: 1,
                rows: 1,
                h: vec![0.0],
            }),
        );
        crate::importance::write_calibration(&calib, &set).expect("write calibration");
        let raw = mcf::SafetensorsFile::open(&calib).expect("open calibration");
        assert_eq!(raw.tensors.len(), 2, "a shared input is stored once");
        let read = crate::importance::Calibration::open(&calib, mcf::DEFAULT_DAMP, false)
            .expect("read calibration");
        assert!(read.factor_slice("unused", 0, 1).is_err());
        let original = read
            .factor_slice(name, 0, cols)
            .unwrap()
            .expect("original factor");
        let rotated = read
            .factor_fwht64_slice(name, 0, cols)
            .unwrap()
            .expect("rotated factor");
        assert_ne!(original.diag(), rotated.diag());
        let aliased = read
            .factor_slice(alias, 0, cols)
            .unwrap()
            .expect("alias factor");
        assert_eq!(original.diag(), aliased.diag());
        assert!(read.factor_slice(alias, 0, cols - 1).is_err());
        assert!(
            read.factor_fwht64_slice(alias, 0, cols - 1)
                .unwrap()
                .is_none()
        );
        let narrow_calib = dir.join("narrow-calib.safetensors");
        let mut set = std::collections::BTreeMap::new();
        set.insert(name.to_string(), moments_of(cols - 1));
        crate::importance::write_calibration(&narrow_calib, &set).expect("write narrow rows");
        let with = |method: &str,
                    importance: Option<&std::path::Path>,
                    calibration: Option<&std::path::Path>| {
            let dst = dir.join(format!(
                "{method}-{}-{}.mcf",
                importance.is_some(),
                calibration.is_some()
            ));
            run(QuantizeArgs {
                input_pos: None,
                input: Some(src.clone()),
                output_pos: None,
                output: Some(dst.clone()),
                method: method.to_string(),
                recipe: "uniform".to_string(),
                min_clip: None,
                max_clip: None,
                assignments: None,
                importance: importance.map(std::path::Path::to_path_buf),
                calibration: calibration.map(std::path::Path::to_path_buf),
                damp: mcf::DEFAULT_DAMP,
                act_order: false,
                budget_bytes: None,
                no_integrity: true,
                tokenizer_dir: None,
                only: Vec::new(),
                split_size: None,
                budget: None,
                methods: None,
                calibrate: false,
                corpus: None,
                calib_text: None,
                calib_tokens: 1024,
                calib_chunk: 256,
                calib_rows: 64,
                backend: "cpu".to_string(),
                capture_precision: "source".to_string(),
                save_calibration: None,
                keep: Vec::new(),
                pin: Vec::new(),
                floor: Vec::new(),
                no_arch_defaults: false,
                compare: false,
                no_verify: false,
            })
            .map(|()| {
                let file = mcf::File::map(&dst).expect("open dst");
                let idx = mcf::TensorIndex::parse(
                    file.section_data(file.section(mcf::SectionType::TENSOR_INDEX).unwrap())
                        .unwrap(),
                )
                .unwrap();
                let entry = idx.entry(0).unwrap();
                file.data().unwrap()
                    [entry.data_off as usize..(entry.data_off + entry.data_size) as usize]
                    .to_vec()
            })
        };
        let payload =
            |method: &str, importance: Option<&std::path::Path>| with(method, importance, None);
        for method in ["k4", "nq4-32", "tq-64"] {
            let plain = payload(method, None).expect("plain");
            let weighted = payload(method, Some(&imp)).expect("weighted");
            assert_ne!(plain, weighted, "{method} ignored --importance");
            assert!(
                payload(method, Some(&narrow)).is_err(),
                "{method} took a narrow vector"
            );
            let calibrated = with(method, None, Some(&calib)).expect("calibrated");
            assert_ne!(plain, calibrated, "{method} ignored --calibration");
            assert!(
                with(method, None, Some(&narrow_calib)).is_err(),
                "{method} took narrow calibration rows"
            );
        }
        assert_eq!(
            payload("q8", None).expect("q8"),
            with("q8", None, Some(&calib)).expect("q8 calibrated"),
            "q8 ignores calibration"
        );
        assert_eq!(
            payload("q8", None).expect("q8"),
            payload("q8", Some(&imp)).expect("q8 weighted"),
            "q8 ignores importance"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// One `[8, 256]` BF16 projection in a fresh container at `dir/src.mcf`.
    fn write_bf16_source(dir: &Path) -> PathBuf {
        let src = dir.join("src.mcf");
        let shape = [8u64, 256u64];
        let bytes: Vec<u8> = (0..8 * 256)
            .flat_map(|i| mcf::bf16_from_f32(((i * 37) % 101) as f32 / 50.0 - 1.0).to_le_bytes())
            .collect();
        let mut writer =
            mcf::Writer::new(std::fs::File::create(&src).expect("create src")).expect("writer");
        let mut data = writer
            .begin_section(mcf::SectionType::TENSOR_DATA, 1)
            .expect("begin");
        let off = data.current_abs_offset().expect("off");
        data.write_all(&bytes).expect("write");
        data.end().expect("end data");
        let records = vec![mcf::TensorIndexRecord {
            name: "model.layers.0.mlp.up_proj.weight".to_string(),
            dtype: DType::BF16,
            shape: shape.to_vec(),
            shard_index: 0,
            data_off: off,
            data_size: bytes.len() as u64,
        }];
        let idx_bytes = encode_tensor_index_section(&records).expect("encode idx");
        writer
            .write_section(
                mcf::SectionType::TENSOR_INDEX,
                mcf::TENSOR_INDEX_VERSION,
                &idx_bytes,
            )
            .expect("write idx");
        writer.finalise().expect("finish src");
        src
    }

    /// A container is raised to the header minor of the newest dtype it
    /// writes, and only then: a k4 output stays v1.2 and readable by older
    /// readers, an nq4 or tq output is v1.4, and every written quant record
    /// passes the reader's validation.
    #[test]
    fn header_minor_follows_the_dtypes_written() {
        let dir = std::env::temp_dir().join(format!("mantle-q-minor-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let src = write_bf16_source(&dir);

        for (method, minor) in [
            ("k4", 2u16),
            ("nq4-32", 4),
            ("tq-128", 4),
            ("tc2-64", 5),
            ("tc3-128", 5),
        ] {
            let dst = dir.join(format!("{method}.mcf"));
            run(QuantizeArgs {
                input_pos: None,
                input: Some(src.clone()),
                output_pos: None,
                output: Some(dst.clone()),
                method: method.to_string(),
                recipe: "uniform".to_string(),
                min_clip: None,
                max_clip: None,
                assignments: None,
                importance: None,
                calibration: None,
                damp: mcf::DEFAULT_DAMP,
                act_order: false,
                budget_bytes: None,
                no_integrity: false,
                tokenizer_dir: None,
                only: Vec::new(),
                split_size: None,
                budget: None,
                methods: None,
                calibrate: false,
                corpus: None,
                calib_text: None,
                calib_tokens: 1024,
                calib_chunk: 256,
                calib_rows: 64,
                backend: "cpu".to_string(),
                capture_precision: "source".to_string(),
                save_calibration: None,
                keep: Vec::new(),
                pin: Vec::new(),
                floor: Vec::new(),
                no_arch_defaults: false,
                compare: false,
                no_verify: false,
            })
            .unwrap_or_else(|err| panic!("quantize {method}: {err}"));
            let out = mcf::File::map(&dst).expect("open dst");
            assert_eq!(out.header().minor, minor, "{method}");
            let quant = out
                .section(mcf::SectionType::QUANT_INFO)
                .expect("quant info");
            let info = mcf::QuantInfo::parse(out.section_data(quant).expect("quant data"))
                .expect("parse quant info");
            let record = info.record(0).expect("record");
            mcf::validate_quant_record(&record).unwrap_or_else(|err| panic!("{method}: {err}"));
            assert_eq!(
                DType(u16::from(record.method)),
                parse_quant_method(method).unwrap().dtype
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn quantize_with(
        src: &Path,
        dst: &Path,
        method: &str,
        assignments: Option<&Path>,
    ) -> Result<(), QuantizeError> {
        run(QuantizeArgs {
            input_pos: None,
            input: Some(src.to_path_buf()),
            output_pos: None,
            output: Some(dst.to_path_buf()),
            method: method.to_string(),
            recipe: "uniform".to_string(),
            min_clip: None,
            max_clip: None,
            assignments: assignments.map(Path::to_path_buf),
            importance: None,
            calibration: None,
            damp: mcf::DEFAULT_DAMP,
            act_order: false,
            budget_bytes: None,
            no_integrity: false,
            tokenizer_dir: None,
            only: Vec::new(),
            split_size: None,
            budget: None,
            methods: None,
            calibrate: false,
            corpus: None,
            calib_text: None,
            calib_tokens: 1024,
            calib_chunk: 256,
            calib_rows: 64,
            backend: "cpu".to_string(),
            capture_precision: "source".to_string(),
            save_calibration: None,
            keep: Vec::new(),
            pin: Vec::new(),
            floor: Vec::new(),
            no_arch_defaults: false,
            compare: false,
            no_verify: false,
        })
    }

    /// The bytes, dtype and quant record of the only tensor in `path`.
    fn only_tensor(path: &Path) -> (Vec<u8>, DType, QuantRecord) {
        let file = mcf::File::map(path).expect("map");
        let index_bytes = file
            .read_section(file.section(SectionType::TENSOR_INDEX).expect("index"))
            .expect("index bytes");
        let index = TensorIndex::parse(&index_bytes).expect("parse index");
        let entry = index.entry(0).expect("entry");
        let mapped = file.mapped().expect("mapped");
        let bytes =
            mapped[entry.data_off as usize..(entry.data_off + entry.data_size) as usize].to_vec();
        let quant = file.section(SectionType::QUANT_INFO).expect("quant info");
        let info =
            mcf::QuantInfo::parse(file.section_data(quant).expect("quant data")).expect("parse");
        assert_eq!(info.count(), 1);
        (bytes, entry.dtype, info.record(0).expect("record"))
    }

    /// A second pass over a quantized container copies a coded tensor
    /// assigned `keep` byte for byte with its quant record, so passes can be
    /// stacked (experts first, the trunk later). Any other method refuses,
    /// because coding coded values rounds twice.
    #[test]
    fn keep_carries_an_already_quantized_tensor_over() {
        let dir = std::env::temp_dir().join(format!("mantle-q-carry-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let src = write_bf16_source(&dir);
        let coded = dir.join("nq4.mcf");
        quantize_with(&src, &coded, "nq4-32", None).expect("first pass");

        let kept = dir.join("kept.mcf");
        quantize_with(&coded, &kept, "keep", None).expect("keep pass");
        let (want_bytes, want_dtype, want_record) = only_tensor(&coded);
        let (got_bytes, got_dtype, got_record) = only_tensor(&kept);
        assert_eq!(got_dtype, want_dtype);
        assert_eq!(got_bytes, want_bytes);
        assert_eq!(got_record, want_record);
        let header = mcf::File::map(&kept).expect("map").header().flags;
        assert_ne!(
            header & FLAG_TENSOR_DATA_ALIGNED64,
            0,
            "aligned flag carried"
        );

        let again = dir.join("again.mcf");
        let err = quantize_with(&coded, &again, "q8", None).expect_err("second coding");
        assert!(err.to_string().contains("already quantized"), "{err}");
        assert!(!again.exists(), "a failed pass leaves no output");
        let leftovers: Vec<_> = std::fs::read_dir(&dir)
            .expect("read_dir")
            .filter_map(|entry| entry.ok())
            .filter(|entry| entry.file_name().to_string_lossy().contains("partial"))
            .collect();
        assert!(leftovers.is_empty(), "temporary file removed");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn tokenizer_dir_embeds_and_replaces_tokenizer_sections() {
        let dir = std::env::temp_dir().join(format!("mantle-q-tokdir-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let tok_dir = dir.join("tok");
        std::fs::create_dir_all(&tok_dir).expect("mkdir");
        let src = write_bf16_source(&dir);
        let coded = dir.join("coded.mcf");
        quantize_with(&src, &coded, "nq4-32", None).expect("encode");

        std::fs::write(tok_dir.join("tokenizer.json"), br#"{"version":"1.0"}"#).expect("tok");
        std::fs::write(
            tok_dir.join("tokenizer_config.json"),
            br#"{"eos_token":"</s>"}"#,
        )
        .expect("cfg");
        std::fs::write(tok_dir.join("chat_template.jinja"), b"{{ messages }}").expect("tpl");

        let out = dir.join("with-tok.mcf");
        run(QuantizeArgs {
            input_pos: None,
            input: Some(coded.clone()),
            output_pos: None,
            output: Some(out.clone()),
            method: "keep".to_string(),
            recipe: "uniform".to_string(),
            min_clip: None,
            max_clip: None,
            assignments: None,
            importance: None,
            calibration: None,
            damp: mcf::DEFAULT_DAMP,
            act_order: false,
            budget_bytes: None,
            no_integrity: false,
            tokenizer_dir: Some(tok_dir),
            only: Vec::new(),
            split_size: None,
            budget: None,
            methods: None,
            calibrate: false,
            corpus: None,
            calib_text: None,
            calib_tokens: 1024,
            calib_chunk: 256,
            calib_rows: 64,
            backend: "cpu".to_string(),
            capture_precision: "source".to_string(),
            save_calibration: None,
            keep: Vec::new(),
            pin: Vec::new(),
            floor: Vec::new(),
            no_arch_defaults: false,
            compare: false,
            no_verify: false,
        })
        .expect("quantize with tokenizer dir");

        let file = mcf::File::open(&out).expect("open");
        assert_eq!(
            file.read_section(file.section(SectionType::TOKENIZER_JSON).expect("tok sec"))
                .expect("tok data"),
            br#"{"version":"1.0"}"#
        );
        let cfg: serde_json::Value = serde_json::from_slice(
            &file
                .read_section(
                    file.section(SectionType::TOKENIZER_CONFIG_JSON)
                        .expect("cfg sec"),
                )
                .expect("cfg data"),
        )
        .expect("parse cfg");
        assert_eq!(cfg["chat_template"], "{{ messages }}");
        let verify = mcf::verify_container(&file, mcf::VerifyMode::Full).expect("verify passes");
        assert_eq!(verify.status, mcf::IntegrityStatus::VerifiedFull);
        assert_eq!(only_tensor(&coded), only_tensor(&out));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn tokenizer_paths_from_dir_finds_a_unique_companion_directory() {
        let dir = std::env::temp_dir().join(format!("mantle-q-tok-path-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("hf-tokenizer")).expect("mkdir");
        std::fs::write(dir.join("hf-tokenizer/tokenizer.json"), "{}").expect("write");
        let paths = tokenizer_paths_from_dir(&dir);
        assert_eq!(
            paths.tokenizer_json,
            Some(dir.join("hf-tokenizer/tokenizer.json"))
        );

        std::fs::create_dir_all(dir.join("tokenizer-compat")).expect("mkdir");
        std::fs::write(dir.join("tokenizer-compat/tokenizer.json"), "{}").expect("write");
        let paths = tokenizer_paths_from_dir(&dir);
        assert_eq!(
            paths.tokenizer_json,
            Some(dir.join("tokenizer-compat/tokenizer.json")),
            "the conventional fallback wins over other subdirectories"
        );

        std::fs::write(dir.join("tokenizer.json"), "{}").expect("write");
        let paths = tokenizer_paths_from_dir(&dir);
        assert_eq!(paths.tokenizer_json, Some(dir.join("tokenizer.json")));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn glob_match_handles_wildcards() {
        assert!(glob_match("a.weight", "a.weight"));
        assert!(!glob_match("a.weight", "b.weight"));
        assert!(glob_match("model.layers.*", "model.layers.0.weight"));
        assert!(glob_match(
            "*ngram_embedding.shard_*",
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_12.weight"
        ));
        assert!(!glob_match(
            "*ngram_embedding.shard_*",
            "model.language_model.layers.1.self_attn.q_proj.weight"
        ));
        assert!(glob_match("a*b*c", "axxxbyyyc"));
        assert!(!glob_match("a*b*c", "axxxbyyy"));
    }

    #[test]
    fn only_flag_quantizes_targeted_tensors_incrementally() {
        let dir = std::env::temp_dir().join(format!("mantle-q-only-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let src = dir.join("src.mcf");

        let shape = [4u64, 64u64];
        let a_bytes: Vec<u8> = (0..4 * 64)
            .flat_map(|i| mcf::bf16_from_f32(((i * 13) % 41) as f32 / 20.0 - 1.0).to_le_bytes())
            .collect();
        let b_bytes: Vec<u8> = (0..4 * 64)
            .flat_map(|i| mcf::bf16_from_f32(((i * 19) % 53) as f32 / 25.0 - 1.0).to_le_bytes())
            .collect();

        let mut writer =
            mcf::Writer::new(std::fs::File::create(&src).expect("create src")).expect("writer");
        let mut data = writer
            .begin_section(mcf::SectionType::TENSOR_DATA, 1)
            .expect("begin");
        let a_off = data.current_abs_offset().expect("off");
        data.write_all(&a_bytes).expect("write a");
        let b_off = data.current_abs_offset().expect("off");
        data.write_all(&b_bytes).expect("write b");
        data.end().expect("end data");
        let records = vec![
            mcf::TensorIndexRecord {
                name: "model.layers.0.mlp.up_proj.weight".to_string(),
                dtype: DType::BF16,
                shape: shape.to_vec(),
                shard_index: 0,
                data_off: a_off,
                data_size: a_bytes.len() as u64,
            },
            mcf::TensorIndexRecord {
                name: "model.layers.0.ple.ngram_embedding.shard_0.weight".to_string(),
                dtype: DType::BF16,
                shape: shape.to_vec(),
                shard_index: 0,
                data_off: b_off,
                data_size: b_bytes.len() as u64,
            },
        ];
        let idx_bytes = encode_tensor_index_section(&records).expect("encode idx");
        writer
            .write_section(
                mcf::SectionType::TENSOR_INDEX,
                mcf::TENSOR_INDEX_VERSION,
                &idx_bytes,
            )
            .expect("write idx");
        writer.finalise().expect("finish src");

        let pass1 = dir.join("pass1.mcf");
        run(QuantizeArgs {
            input_pos: None,
            input: Some(src),
            output_pos: None,
            output: Some(pass1.clone()),
            method: "k4".to_string(),
            recipe: "uniform".to_string(),
            min_clip: None,
            max_clip: None,
            assignments: None,
            importance: None,
            calibration: None,
            damp: mcf::DEFAULT_DAMP,
            act_order: false,
            budget_bytes: None,
            no_integrity: true,
            tokenizer_dir: None,
            only: vec!["*.mlp.*".to_string()],
            split_size: None,
            budget: None,
            methods: None,
            calibrate: false,
            corpus: None,
            calib_text: None,
            calib_tokens: 1024,
            calib_chunk: 256,
            calib_rows: 64,
            backend: "cpu".to_string(),
            capture_precision: "source".to_string(),
            save_calibration: None,
            keep: Vec::new(),
            pin: Vec::new(),
            floor: Vec::new(),
            no_arch_defaults: false,
            compare: false,
            no_verify: false,
        })
        .expect("pass 1");

        // An unsorted source is legal. QuantInfo points to the coded tensor's
        // original position (1), not its alphabetical output position (0).
        let unsorted = dir.join("unsorted.mcf");
        {
            let file = File::open(&pass1).unwrap();
            let mut bytes = std::fs::read(&pass1).unwrap();
            let index = file.section(SectionType::TENSOR_INDEX).unwrap().offset as usize;
            bytes[index + 4..index + 8]
                .copy_from_slice(&mcf::TENSOR_INDEX_FLAG_NAMES_UTF8.to_le_bytes());
            let first = index + mcf::TENSOR_INDEX_HEADER_SIZE;
            bytes[first..first + 2 * mcf::TENSOR_INDEX_ENTRY_SIZE]
                .rotate_left(mcf::TENSOR_INDEX_ENTRY_SIZE);
            let section = file.section(SectionType::QUANT_INFO).unwrap();
            let start = section.offset as usize;
            let quant = &mut bytes[start..start + section.size as usize];
            let mut record = mcf::QuantInfo::parse(quant).unwrap().record(0).unwrap();
            record.tensor_index = 1;
            quant.copy_from_slice(&encode_quant_info_section(&[record]).unwrap());
            std::fs::write(&unsorted, bytes).unwrap();
        }

        let pass2 = dir.join("pass2.mcf");
        run(QuantizeArgs {
            input_pos: None,
            input: Some(unsorted),
            output_pos: None,
            output: Some(pass2.clone()),
            method: "q8".to_string(),
            recipe: "uniform".to_string(),
            min_clip: None,
            max_clip: None,
            assignments: None,
            importance: None,
            calibration: None,
            damp: mcf::DEFAULT_DAMP,
            act_order: false,
            budget_bytes: None,
            no_integrity: false,
            tokenizer_dir: None,
            only: vec!["*ngram_embedding.shard_*".to_string()],
            split_size: None,
            budget: None,
            methods: None,
            calibrate: false,
            corpus: None,
            calib_text: None,
            calib_tokens: 1024,
            calib_chunk: 256,
            calib_rows: 64,
            backend: "cpu".to_string(),
            capture_precision: "source".to_string(),
            save_calibration: None,
            keep: Vec::new(),
            pin: Vec::new(),
            floor: Vec::new(),
            no_arch_defaults: false,
            compare: false,
            no_verify: false,
        })
        .expect("pass 2");

        let map1 = mcf::File::map(&pass1).expect("map1");
        let idx1_bytes = map1
            .read_section(map1.section(SectionType::TENSOR_INDEX).expect("idx"))
            .expect("bytes");
        let idx1 = TensorIndex::parse(&idx1_bytes).expect("parse");
        let e1_mlp = idx1.entry(0).expect("e0");
        assert_eq!(e1_mlp.dtype, DType::K4);
        assert_eq!(idx1.entry(1).expect("e1").dtype, DType::BF16);
        let p1_data = map1.data().expect("d1");
        let a_payload_pass1 = p1_data
            [e1_mlp.data_off as usize..(e1_mlp.data_off + e1_mlp.data_size) as usize]
            .to_vec();

        let map2 = mcf::File::map(&pass2).expect("map2");
        let idx2_bytes = map2
            .read_section(map2.section(SectionType::TENSOR_INDEX).expect("idx"))
            .expect("bytes");
        let idx2 = TensorIndex::parse(&idx2_bytes).expect("parse");
        validate_tensor_store(&map2, &idx2).expect("quant records follow output order");
        let e2_mlp = idx2.entry(0).expect("e0");
        let e2_ple = idx2.entry(1).expect("e1");
        assert_eq!(e2_mlp.dtype, DType::K4);
        assert_eq!(e2_ple.dtype, DType::Q8);
        let p2_data = map2.data().expect("d2");
        let a_payload_pass2 = p2_data
            [e2_mlp.data_off as usize..(e2_mlp.data_off + e2_mlp.data_size) as usize]
            .to_vec();
        assert_eq!(
            a_payload_pass1, a_payload_pass2,
            "k4 payload carried verbatim"
        );
        let (_, prov) = read_integrity_metadata(&map2).expect("integrity metadata");
        assert_eq!(
            prov.and_then(|p| p.quant_method).as_deref(),
            Some("q8"),
            "--only provenance records the requested method, not keep"
        );

        // Unmatched --only rejects cleanly before creating output.
        let unmatched = dir.join("unmatched.mcf");
        let err = run(QuantizeArgs {
            input_pos: None,
            input: Some(pass2.clone()),
            output_pos: None,
            output: Some(unmatched.clone()),
            method: "q8".to_string(),
            recipe: "uniform".to_string(),
            min_clip: None,
            max_clip: None,
            assignments: None,
            importance: None,
            calibration: None,
            damp: mcf::DEFAULT_DAMP,
            act_order: false,
            budget_bytes: None,
            no_integrity: false,
            tokenizer_dir: None,
            only: vec!["*nonexistent*".to_string()],
            split_size: None,
            budget: None,
            methods: None,
            calibrate: false,
            corpus: None,
            calib_text: None,
            calib_tokens: 1024,
            calib_chunk: 256,
            calib_rows: 64,
            backend: "cpu".to_string(),
            capture_precision: "source".to_string(),
            save_calibration: None,
            keep: Vec::new(),
            pin: Vec::new(),
            floor: Vec::new(),
            no_arch_defaults: false,
            compare: false,
            no_verify: false,
        })
        .expect_err("unmatched pattern must fail");
        assert!(err.to_string().contains("matched no tensors"), "{err}");
        assert!(!unmatched.exists());

        // Incompatible flags reject cleanly.
        let bad_recipe = run(QuantizeArgs {
            input_pos: None,
            input: Some(pass2),
            output_pos: None,
            output: Some(dir.join("bad.mcf")),
            method: "q8".to_string(),
            recipe: "mixed".to_string(),
            min_clip: None,
            max_clip: None,
            assignments: None,
            importance: None,
            calibration: None,
            damp: mcf::DEFAULT_DAMP,
            act_order: false,
            budget_bytes: None,
            no_integrity: false,
            tokenizer_dir: None,
            only: vec!["*".to_string()],
            split_size: None,
            budget: None,
            methods: None,
            calibrate: false,
            corpus: None,
            calib_text: None,
            calib_tokens: 1024,
            calib_chunk: 256,
            calib_rows: 64,
            backend: "cpu".to_string(),
            capture_precision: "source".to_string(),
            save_calibration: None,
            keep: Vec::new(),
            pin: Vec::new(),
            floor: Vec::new(),
            no_arch_defaults: false,
            compare: false,
            no_verify: false,
        })
        .expect_err("--only with --recipe mixed must fail");
        assert!(
            bad_recipe.to_string().contains("mutually exclusive"),
            "{bad_recipe}"
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn keep_preserves_existing_quant_records_on_native_experts() {
        let dir = std::env::temp_dir().join(format!("mantle-q-native-qrec-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let src = dir.join("src.mcf");
        let dst = dir.join("dst.mcf");

        let shape = [1u64, 2, 32];
        let nv_payload = mcf::encode_native_experts(
            mcf::ExpertFormat::NvFp4,
            &shape,
            &[0x31u8; 32],
            &[0x38u8; 4],
            Some(&[1.0f32]),
        )
        .expect("encode nvfp4");
        let mx_payload = mcf::encode_native_experts(
            mcf::ExpertFormat::MxFp8,
            &shape,
            &[0x40u8; 64],
            &[127u8; 2],
            None,
        )
        .expect("encode mxfp8");

        let mut writer =
            mcf::Writer::new(std::fs::File::create(&src).expect("create src")).expect("writer");
        writer.add_flags(FLAG_TENSOR_DATA_ALIGNED64).expect("flags");
        writer.require_minor(3).expect("minor");
        let mut data = writer
            .begin_section(SectionType::TENSOR_DATA, 1)
            .expect("begin");
        data.align(64).expect("align");
        let nv_off = data.current_abs_offset().expect("off");
        data.write_all(&nv_payload).expect("write nv");
        data.align(64).expect("align");
        let mx_off = data.current_abs_offset().expect("off");
        data.write_all(&mx_payload).expect("write mx");
        data.end().expect("end");

        let records = vec![
            TensorIndexRecord {
                name: "layers.0.mlp.experts.gate_up_proj".to_string(),
                dtype: DType::NVFP4,
                shape: shape.to_vec(),
                shard_index: 0,
                data_off: nv_off,
                data_size: nv_payload.len() as u64,
            },
            TensorIndexRecord {
                name: "layers.1.mlp.experts.down_proj".to_string(),
                dtype: DType::MXFP8,
                shape: shape.to_vec(),
                shard_index: 0,
                data_off: mx_off,
                data_size: mx_payload.len() as u64,
            },
        ];
        writer
            .write_section(
                SectionType::TENSOR_INDEX,
                TENSOR_INDEX_VERSION,
                &encode_tensor_index_section(&records).expect("encode idx"),
            )
            .expect("write idx");
        let want_qrecs = vec![
            QuantRecord {
                tensor_index: 0,
                method: DType::NVFP4.0 as u8,
                domain: QuantDomain::Weights as u8,
                block_size: 16,
                super_size: 0,
                min_clip: -6.0,
                max_clip: 6.0,
            },
            QuantRecord {
                tensor_index: 1,
                method: DType::MXFP8.0 as u8,
                domain: QuantDomain::Weights as u8,
                block_size: 32,
                super_size: 0,
                min_clip: -4.0,
                max_clip: 4.0,
            },
        ];
        writer
            .write_section(
                SectionType::QUANT_INFO,
                QUANT_INFO_VERSION,
                &encode_quant_info_section(&want_qrecs).expect("encode quant"),
            )
            .expect("write quant");
        writer.finalise().expect("finalise");

        quantize_with(&src, &dst, "keep", None).expect("keep pass");
        let out = File::map(&dst).expect("map dst");
        let idx = TensorIndex::parse(
            out.section_data(out.section(SectionType::TENSOR_INDEX).unwrap())
                .unwrap(),
        )
        .unwrap();
        validate_tensor_store(&out, &idx).expect("validate_tensor_store");
        let qi = mcf::QuantInfo::parse(
            out.section_data(out.section(SectionType::QUANT_INFO).unwrap())
                .unwrap(),
        )
        .unwrap();
        assert_eq!(qi.count(), 2);
        assert_eq!(qi.record(0).unwrap(), want_qrecs[0]);
        assert_eq!(qi.record(1).unwrap(), want_qrecs[1]);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn stacked_mxfp4_quantizes_streaming_to_tc2_and_tc3_and_keeps() {
        let dir = std::env::temp_dir().join(format!("mantle-q-mxfp4-tc-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let src = dir.join("src.mcf");

        let experts = 3usize;
        let rows = 32usize;
        let cols = 128usize;
        let shape = [experts as u64, rows as u64, cols as u64];
        let codes: Vec<u8> = (0..experts * rows * cols / 2)
            .map(|i| (((i * 7 + 3) & 0x0F) << 4) as u8 | ((i * 5 + 1) & 0x0F) as u8)
            .collect();
        let scales: Vec<u8> = (0..experts * rows * cols / 32)
            .map(|i| if i % 9 == 0 { 0 } else { 125 + (i % 5) as u8 })
            .collect();
        let mx_payload =
            mcf::encode_native_experts(mcf::ExpertFormat::MxFp4, &shape, &codes, &scales, None)
                .expect("encode mxfp4");
        let name = "layers.0.experts.w1.weight";

        let mut writer =
            mcf::Writer::new(std::fs::File::create(&src).expect("create src")).expect("writer");
        writer.add_flags(FLAG_TENSOR_DATA_ALIGNED64).expect("flags");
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
                TENSOR_INDEX_VERSION,
                &encode_tensor_index_section(&[TensorIndexRecord {
                    name: name.to_string(),
                    dtype: DType::MXFP4,
                    shape: shape.to_vec(),
                    shard_index: 0,
                    data_off: off,
                    data_size: mx_payload.len() as u64,
                }])
                .expect("idx"),
            )
            .expect("write idx");
        writer.finalise().expect("finalise");

        // Keep preserves DType::MXFP4 untouched.
        let dst_keep = dir.join("keep.mcf");
        quantize_with(&src, &dst_keep, "keep", None).expect("keep pass");
        let keep_file = File::map(&dst_keep).expect("map keep");
        let keep_idx = TensorIndex::parse(
            keep_file
                .section_data(keep_file.section(SectionType::TENSOR_INDEX).unwrap())
                .unwrap(),
        )
        .unwrap();
        assert_eq!(keep_idx.entry(0).unwrap().dtype, DType::MXFP4);
        assert_eq!(
            keep_idx.entry(0).unwrap().data_size,
            mx_payload.len() as u64
        );

        // Full f32 dequant baseline for byte-identical verification.
        let layout = mcf::native_experts_layout(mcf::ExpertFormat::MxFp4, &shape, mx_payload.len())
            .expect("layout");
        let mut full_f32 = vec![0.0f32; experts * rows * cols];
        mcf::decode_native_experts_to_f32(&mx_payload, &layout, &mut full_f32).expect("dequant");

        // Synthetic calibration Hessian (dense H = diag(1 + 0.002 * r)).
        let mut h = vec![0.0f32; cols * cols];
        for r in 0..cols {
            h[r * cols + r] = 1.0 + 0.002 * r as f32;
        }
        let cal_path = dir.join("cal.safetensors");
        let mut cal_set = std::collections::BTreeMap::new();
        cal_set.insert(
            name.to_string(),
            std::sync::Arc::new(mantle_engine::taps::CapturedMoments {
                cols,
                rows: cols as u64,
                h,
            }),
        );
        crate::importance::write_calibration(&cal_path, &cal_set).expect("write cal");

        for method_name in ["tc2-64", "tc3-128"] {
            let method = parse_quant_method(method_name).unwrap();
            // Uncalibrated streaming vs full f32 baseline
            let dst = dir.join(format!("{method_name}.mcf"));
            quantize_with(&src, &dst, method_name, None).expect("quantize mxfp4 -> tc");
            let out_file = File::map(&dst).expect("map dst");
            let out_idx = TensorIndex::parse(
                out_file
                    .section_data(out_file.section(SectionType::TENSOR_INDEX).unwrap())
                    .unwrap(),
            )
            .unwrap();
            let entry = out_idx.entry(0).unwrap();
            assert_eq!(entry.dtype, method.dtype);
            let got_payload = out_file
                .read_range(entry.data_off, entry.data_size)
                .unwrap();
            let (want_payload, _, _) = quantize_stacked_tensor(
                name, &full_f32, experts, rows, cols, &method, None, None, None, None,
            )
            .unwrap();
            assert_eq!(
                got_payload, want_payload,
                "{method_name} streaming payload must match full f32 decode"
            );

            // Calibrated streaming vs full f32 baseline
            let cal = crate::importance::Calibration::open(&cal_path, mcf::DEFAULT_DAMP, false)
                .expect("open cal");
            let (stream_cal, smin, smax) = quantize_stacked_native_tensor(
                name,
                &mx_payload,
                mcf::ExpertFormat::MxFp4,
                &shape,
                &method,
                None,
                None,
                None,
                Some(&cal),
                None,
            )
            .expect("calibrated streaming");
            let (want_cal, wmin, wmax) = quantize_stacked_tensor(
                name,
                &full_f32,
                experts,
                rows,
                cols,
                &method,
                None,
                None,
                None,
                Some(&cal),
            )
            .unwrap();
            assert_eq!((smin, smax), (wmin, wmax));
            assert_eq!(
                stream_cal, want_cal,
                "{method_name} calibrated streaming mismatch"
            );
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn sigma_protected_tensors_are_excluded_by_name() {
        for name in [
            "replaid_embedding_matrix.matrix",
            "replaid_input_linear.weight",
            "replaid_selfcond_linear.weight",
            "replaid_gamma_linear.weight",
            "gamma_bounds.endpoint_values",
            "noise_schedule.increment_values",
            "model.replaid_embedding_matrix.matrix",
            "model.gamma_bounds.endpoint_values",
            "model.noise_schedule.increment_values",
        ] {
            assert_eq!(
                mantle_engine::classify_tensor_role_shape(None, None, name, &[64, 64])
                    .default_action,
                mantle_engine::RoleAction::MandatoryKeep,
                "{name} should be protected"
            );
        }

        for name in [
            "diffusion_head.weight",
            "ar_head.weight",
            "encoder.embed_tokens.weight",
            "encoder.layers.0.self_attn.q_proj.weight",
            "encoder.layers.0.mlp.down_proj.weight",
            "model.layers.0.mlp.up_proj.weight",
            "lm_head.weight",
        ] {
            assert_ne!(
                mantle_engine::classify_tensor_role_shape(None, None, name, &[64, 64])
                    .default_action,
                mantle_engine::RoleAction::MandatoryKeep,
                "{name} should be quantizable"
            );
        }
    }

    #[test]
    fn mixed_recipe_upgrades_sigma_heads_like_lm_head() {
        let mut instruct_names = vec![
            "diffusion_head.weight".to_string(),
            "encoder.embed_tokens.weight".to_string(),
            "encoder.norm.weight".to_string(),
            "replaid_embedding_matrix.matrix".to_string(),
            "replaid_input_linear.weight".to_string(),
            "replaid_selfcond_linear.weight".to_string(),
            "replaid_gamma_linear.weight".to_string(),
            "gamma_bounds.endpoint_values".to_string(),
            "noise_schedule.increment_values".to_string(),
        ];
        for layer in 0..8 {
            for suffix in [
                "self_attn.q_proj.weight",
                "self_attn.v_proj.weight",
                "mlp.down_proj.weight",
                "mlp.up_proj.weight",
            ] {
                instruct_names.push(format!("encoder.layers.{layer}.{suffix}"));
            }
        }

        for (base_name, want_upgrade) in [("k4", "k6"), ("nq4-32", "k6")] {
            let base = parse_quant_method(base_name).expect("base");
            let plan = plan_mixed_recipe(instruct_names.iter().map(String::as_str), &base);
            assert_eq!(
                plan.get("diffusion_head.weight").map(|m| m.name.as_str()),
                Some(want_upgrade),
                "{base_name}: diffusion_head.weight"
            );
            assert!(
                !plan.contains_key("encoder.embed_tokens.weight"),
                "{base_name}: explicit diffusion_head.weight must not trigger tied-head upgrade"
            );
            assert!(!plan.contains_key("replaid_gamma_linear.weight"));
            assert_eq!(
                plan.get("encoder.layers.0.self_attn.v_proj.weight")
                    .map(|m| m.name.as_str()),
                Some(want_upgrade)
            );
            assert_eq!(
                plan.get("encoder.layers.7.mlp.down_proj.weight")
                    .map(|m| m.name.as_str()),
                Some(want_upgrade)
            );
            assert!(!plan.contains_key("encoder.layers.0.self_attn.q_proj.weight"));
        }

        let distill_names = [
            "ar_head.weight",
            "diffusion_head.weight",
            "model.ar_head.weight",
            "model.diffusion_head.weight",
            "encoder.embed_tokens.weight",
        ];
        let base = parse_quant_method("k4").expect("k4");
        let plan = plan_mixed_recipe(distill_names.into_iter(), &base);
        for head in [
            "ar_head.weight",
            "diffusion_head.weight",
            "model.ar_head.weight",
            "model.diffusion_head.weight",
        ] {
            assert_eq!(
                plan.get(head).map(|m| m.name.as_str()),
                Some("k6"),
                "{head} should upgrade identically to lm_head.weight"
            );
        }
        assert!(!plan.contains_key("encoder.embed_tokens.weight"));
    }

    #[test]
    fn quantize_preserves_sigma_control_and_conditioning_tensors() {
        let dir = std::env::temp_dir().join(format!("mantle-q-sigma-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let src = dir.join("sigma.mcf");

        let f32_bytes = |count: usize, seed: usize| -> Vec<u8> {
            (0..count)
                .flat_map(|i| (((i + seed) % 37) as f32 / 19.0 - 1.0).to_le_bytes())
                .collect()
        };
        let bf16_bytes = |count: usize, seed: usize| -> Vec<u8> {
            (0..count)
                .flat_map(|i| {
                    mcf::bf16_from_f32((((i * 11 + seed) % 53) as f32) / 26.0 - 1.0).to_le_bytes()
                })
                .collect()
        };

        let tensors: Vec<(&str, DType, Vec<u64>, Vec<u8>)> = vec![
            (
                "replaid_embedding_matrix.matrix",
                DType::F32,
                vec![64, 16],
                f32_bytes(64 * 16, 1),
            ),
            (
                "gamma_bounds.endpoint_values",
                DType::F32,
                vec![2],
                [-5.415039f32, 4.8548903f32]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect(),
            ),
            (
                "noise_schedule.increment_values",
                DType::F32,
                vec![32],
                f32_bytes(32, 3),
            ),
            (
                "replaid_input_linear.weight",
                DType::BF16,
                vec![64, 16],
                bf16_bytes(64 * 16, 5),
            ),
            (
                "replaid_selfcond_linear.weight",
                DType::BF16,
                vec![64, 16],
                bf16_bytes(64 * 16, 7),
            ),
            (
                "replaid_gamma_linear.weight",
                DType::BF16,
                vec![64, 64],
                bf16_bytes(64 * 64, 11),
            ),
            (
                "diffusion_head.weight",
                DType::BF16,
                vec![64, 64],
                bf16_bytes(64 * 64, 13),
            ),
            (
                "ar_head.weight",
                DType::BF16,
                vec![64, 64],
                bf16_bytes(64 * 64, 17),
            ),
            (
                "encoder.embed_tokens.weight",
                DType::BF16,
                vec![64, 64],
                bf16_bytes(64 * 64, 19),
            ),
            (
                "encoder.layers.0.self_attn.q_proj.weight",
                DType::BF16,
                vec![64, 64],
                bf16_bytes(64 * 64, 23),
            ),
            (
                "model.layers.0.mlp.up_proj.weight",
                DType::BF16,
                vec![64, 64],
                bf16_bytes(64 * 64, 29),
            ),
        ];

        let mut writer =
            mcf::Writer::new(std::fs::File::create(&src).expect("create src")).expect("writer");
        let mut data = writer
            .begin_section(SectionType::TENSOR_DATA, 1)
            .expect("begin");
        let mut records = Vec::with_capacity(tensors.len());
        for (name, dtype, shape, bytes) in &tensors {
            data.align(64).expect("align");
            let off = data.current_abs_offset().expect("off");
            data.write_all(bytes).expect("write");
            records.push(TensorIndexRecord {
                name: (*name).to_string(),
                dtype: *dtype,
                shape: shape.clone(),
                shard_index: 0,
                data_off: off,
                data_size: bytes.len() as u64,
            });
        }
        data.end().expect("end");
        writer
            .write_section(
                SectionType::TENSOR_INDEX,
                TENSOR_INDEX_VERSION,
                &encode_tensor_index_section(&records).expect("encode idx"),
            )
            .expect("write idx");
        writer.finalise().expect("finalise");

        let cases = [
            ("k4", "mixed", DType::K4, DType::K6),
            ("nq4-32", "mixed", mcf::nq_dtype(32).unwrap(), DType::K6),
            ("q8", "uniform", DType::Q8, DType::Q8),
        ];
        for (method, recipe, want_weight_dtype, want_head_dtype) in cases {
            let dst = dir.join(format!("{method}-{recipe}.mcf"));
            run(QuantizeArgs {
                input_pos: None,
                input: Some(src.clone()),
                output_pos: None,
                output: Some(dst.clone()),
                method: method.to_string(),
                recipe: recipe.to_string(),
                min_clip: None,
                max_clip: None,
                assignments: None,
                importance: None,
                calibration: None,
                damp: mcf::DEFAULT_DAMP,
                act_order: false,
                budget_bytes: None,
                no_integrity: false,
                tokenizer_dir: None,
                only: Vec::new(),
                split_size: None,
                budget: None,
                methods: None,
                calibrate: false,
                corpus: None,
                calib_text: None,
                calib_tokens: 1024,
                calib_chunk: 256,
                calib_rows: 64,
                backend: "cpu".to_string(),
                capture_precision: "source".to_string(),
                save_calibration: None,
                keep: Vec::new(),
                pin: Vec::new(),
                floor: Vec::new(),
                no_arch_defaults: false,
                compare: false,
                no_verify: false,
            })
            .unwrap_or_else(|err| panic!("quantize {method}/{recipe}: {err}"));

            let out = File::map(&dst).expect("map dst");
            let idx = TensorIndex::parse(
                out.section_data(out.section(SectionType::TENSOR_INDEX).unwrap())
                    .unwrap(),
            )
            .unwrap();
            validate_tensor_store(&out, &idx).expect("validate_tensor_store");
            let verify = mcf::verify_container(&out, mcf::VerifyMode::Full).expect("verify");
            assert_eq!(verify.status, mcf::IntegrityStatus::VerifiedFull);

            let qi = mcf::QuantInfo::parse(
                out.section_data(out.section(SectionType::QUANT_INFO).unwrap())
                    .unwrap(),
            )
            .unwrap();
            let quantized_indices: std::collections::HashSet<usize> = qi
                .records()
                .map(|r| r.expect("record").tensor_index as usize)
                .collect();

            for (name, orig_dtype, shape, orig_bytes) in &tensors {
                let pos = idx.find(name).expect("tensor present");
                let entry = idx.entry(pos).expect("entry");
                let shape_usize: Vec<usize> = shape.iter().map(|&dim| dim as usize).collect();
                let protected =
                    mantle_engine::classify_tensor_role_shape(None, None, name, &shape_usize)
                        .default_action
                        == mantle_engine::RoleAction::MandatoryKeep;
                if protected {
                    assert_eq!(entry.dtype, *orig_dtype, "{method}/{recipe}: {name} dtype");
                    assert!(
                        !quantized_indices.contains(&pos),
                        "{method}/{recipe}: {name} must not have a QuantRecord"
                    );
                    assert_eq!(
                        idx.tensor_data(&out, pos).expect("data"),
                        orig_bytes.as_slice(),
                        "{method}/{recipe}: {name} bytes preserved verbatim"
                    );
                } else if matches!(*name, "diffusion_head.weight" | "ar_head.weight") {
                    assert_eq!(
                        entry.dtype, want_head_dtype,
                        "{method}/{recipe}: {name} dtype"
                    );
                    assert!(quantized_indices.contains(&pos));
                } else {
                    assert_eq!(
                        entry.dtype, want_weight_dtype,
                        "{method}/{recipe}: {name} dtype"
                    );
                    assert!(quantized_indices.contains(&pos));
                }
            }
        }

        // End-to-end check on the committed tiny Sigma oracle fixture: quantize
        // with mixed k4 and confirm Sigma::load reads the quantized container.
        let tiny =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../oracle/sigma/tiny-model/tiny.mcf");
        assert!(tiny.exists(), "missing fixture {}", tiny.display());
        let tiny_dst = dir.join("tiny-k4-mixed.mcf");
        run(QuantizeArgs {
            input_pos: None,
            input: Some(tiny),
            output_pos: None,
            output: Some(tiny_dst.clone()),
            method: "k4".to_string(),
            recipe: "mixed".to_string(),
            min_clip: None,
            max_clip: None,
            assignments: None,
            importance: None,
            calibration: None,
            damp: mcf::DEFAULT_DAMP,
            act_order: false,
            budget_bytes: None,
            no_integrity: false,
            tokenizer_dir: None,
            only: Vec::new(),
            split_size: None,
            budget: None,
            methods: None,
            calibrate: false,
            corpus: None,
            calib_text: None,
            calib_tokens: 1024,
            calib_chunk: 256,
            calib_rows: 64,
            backend: "cpu".to_string(),
            capture_precision: "source".to_string(),
            save_calibration: None,
            keep: Vec::new(),
            pin: Vec::new(),
            floor: Vec::new(),
            no_arch_defaults: false,
            compare: false,
            no_verify: false,
        })
        .expect("quantize tiny sigma");
        let out = File::map(&tiny_dst).expect("map tiny dst");
        let idx = TensorIndex::parse(
            out.section_data(out.section(SectionType::TENSOR_INDEX).unwrap())
                .unwrap(),
        )
        .unwrap();
        for protected in [
            "replaid_embedding_matrix.matrix",
            "replaid_input_linear.weight",
            "replaid_selfcond_linear.weight",
            "replaid_gamma_linear.weight",
            "gamma_bounds.endpoint_values",
            "noise_schedule.increment_values",
        ] {
            let pos = idx.find(protected).expect("protected tensor present");
            assert_eq!(idx.entry(pos).unwrap().dtype, DType::F32, "{protected}");
        }
        for head in ["ar_head.weight", "diffusion_head.weight"] {
            let pos = idx.find(head).expect("head present");
            assert_eq!(idx.entry(pos).unwrap().dtype, DType::K6, "{head}");
        }
        let q_pos = idx
            .find("encoder.layers.0.self_attn.q_proj.weight")
            .expect("q_proj present");
        assert_eq!(idx.entry(q_pos).unwrap().dtype, DType::K4);
        mantle_engine::diffusion::Sigma::load(&tiny_dst, 64)
            .expect("Sigma::load must load quantized tiny container");

        std::fs::remove_dir_all(&dir).ok();
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn stacked_mxfp4_cuda_quantizes_to_tc2_and_verifies() {
        let _gpu = mantle_testkit::gpu_lock();
        let dir = std::env::temp_dir().join(format!("mantle-q-mxfp4-cuda-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let src = dir.join("src.mcf");
        let dst = dir.join("dst.mcf");

        let experts = 3usize;
        let rows = 32usize;
        let cols = 128usize;
        let shape = [experts as u64, rows as u64, cols as u64];
        let codes: Vec<u8> = (0..experts * rows * cols / 2)
            .map(|i| (((i * 11 + 5) & 0x0F) << 4) as u8 | ((i * 7 + 3) & 0x0F) as u8)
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
        writer.add_flags(FLAG_TENSOR_DATA_ALIGNED64).expect("flags");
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
                TENSOR_INDEX_VERSION,
                &encode_tensor_index_section(&[TensorIndexRecord {
                    name: name.to_string(),
                    dtype: DType::MXFP4,
                    shape: shape.to_vec(),
                    shard_index: 0,
                    data_off: off,
                    data_size: mx_payload.len() as u64,
                }])
                .expect("idx"),
            )
            .expect("write idx");
        writer.finalise().expect("finalise");

        run(QuantizeArgs {
            input_pos: None,
            input: Some(src),
            output_pos: None,
            output: Some(dst.clone()),
            method: "tc2-64".to_string(),
            recipe: "uniform".to_string(),
            min_clip: None,
            max_clip: None,
            assignments: None,
            importance: None,
            calibration: None,
            damp: mcf::DEFAULT_DAMP,
            act_order: false,
            budget_bytes: None,
            no_integrity: false,
            tokenizer_dir: None,
            only: Vec::new(),
            split_size: None,
            budget: None,
            methods: None,
            calibrate: false,
            corpus: None,
            calib_text: None,
            calib_tokens: 1024,
            calib_chunk: 256,
            calib_rows: 64,
            backend: "cuda".to_string(),
            capture_precision: "source".to_string(),
            save_calibration: None,
            keep: Vec::new(),
            pin: Vec::new(),
            floor: Vec::new(),
            no_arch_defaults: false,
            compare: false,
            no_verify: false,
        })
        .expect("cuda quantize mxfp4 -> tc2-64");

        let out_set = mcf::ContainerSet::open(&dst).expect("open dst");
        mcf::verify_container_set(&out_set, mcf::VerifyMode::Full).expect("verify container set");
        let idx_bytes = out_set
            .primary()
            .read_metadata_section(SectionType::TENSOR_INDEX)
            .expect("read idx")
            .expect("missing idx");
        let idx = TensorIndex::parse(&idx_bytes).unwrap();
        assert_eq!(
            idx.entry(0).unwrap().dtype,
            mcf::tc_dtype(2, 64).expect("tc2-64 dtype")
        );

        std::fs::remove_dir_all(&dir).ok();
    }
}
