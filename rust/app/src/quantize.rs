//! `mantle quantize`: re-encode an existing MCF container with quantized
//! tensor payloads.
//!
//! This is a port of `cmd/mantle/quantize.go` and `quantize_recipe.go` from the
//! Go reference. Section copying, tensor selection, the mixed recipe, the
//! per-tensor scaling rules and the QuantInfo records follow the Go command
//! exactly, so a run over the same input with the same flags produces a
//! byte-identical container.
//!
//! The `--codebooks` path is supported: it feeds `uq*` super-block codebooks
//! into the uq encoder. Tensors without an entry fall back to the encoder's
//! deterministic k-means.

use std::collections::HashMap;
use std::ffi::{OsStr, OsString};
use std::fmt;
use std::path::{Path, PathBuf};

use clap::Args;
use mcf::{
    DType, FLAG_TENSOR_DATA_ALIGNED64, File, QUANT_BLOCK_SIZE, QUANT_INFO_VERSION,
    QUANT_SUPER_SIZE, QuantDomain, QuantInfo, QuantRecord, Section, SectionType,
    TENSOR_INDEX_VERSION, TensorIndex, TensorIndexRecord, Writer, encode_gq_tensor,
    encode_k_tensor, encode_q_tensor, encode_quant_info_section, encode_tensor_index_section,
    encode_uq_tensor, gq_dtype, gq_name, quant_payload_size, uq_dtype_for_bits,
};

/// On-disk version of the rebuilt TensorData section, matching Go's
/// `quantTensorDataVersion`.
const QUANT_TENSOR_DATA_VERSION: u32 = 1;

/// One extra debug line every this many tensors, matching Go's `Progress`.
const PROGRESS: usize = 50;

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Errors produced by `mantle quantize`.
///
/// Variants mirror the Go command's error wrapping: [`Self::Tensor`] adds the
/// `quantize: tensor <name>:` context, [`Self::Invalid`] carries a complete
/// message, and the MCF/IO/JSON variants keep their source error intact.
#[derive(Debug)]
pub enum QuantizeError {
    /// A complete, already-formatted message.
    Invalid(String),
    /// A tensor-scoped failure; `message` is the inner Go error text.
    Tensor { name: String, message: String },
    /// An MCF reader or writer failure.
    Mcf(mcf::McfError),
    /// A tensor-scoped MCF encoder failure.
    TensorMcf { name: String, source: mcf::McfError },
    /// An I/O failure.
    Io(std::io::Error),
    /// A JSON parse failure, with the Go-style context prefix.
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

    /// Prefixes the human-readable message, mirroring Go's `fmt.Errorf("%s: %w")`.
    /// Tensor-scoped errors already carry their context and are left alone.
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

/// Arguments for `mantle quantize`, mirroring the Go flag set.
#[derive(Args, Debug)]
pub struct QuantizeArgs {
    /// Input .mcf path
    #[arg(index = 1, value_name = "INPUT")]
    pub input_pos: Option<PathBuf>,

    /// Input .mcf path (same argument as the positional)
    #[arg(long = "input", alias = "in")]
    pub input: Option<PathBuf>,

    /// Output .mcf path (default: <input-base>.quant.mcf)
    #[arg(index = 2, value_name = "OUTPUT")]
    pub output_pos: Option<PathBuf>,

    /// Output .mcf path (same argument as the positional)
    #[arg(long = "output", alias = "out")]
    pub output: Option<PathBuf>,

    /// Quantization method: keep|k6|k4|k3|k2|q8|uqN|gqN (gqN-32|gqN-64|gqN-128;
    /// gqN means gqN-128). `keep` copies a tensor through in its source dtype
    #[arg(long, default_value = "k4")]
    pub method: String,

    /// Optional override for MinClip (applies to all tensors)
    #[arg(long = "min-clip", allow_hyphen_values = true)]
    pub min_clip: Option<f64>,

    /// Optional override for MaxClip (applies to all tensors)
    #[arg(long = "max-clip", allow_hyphen_values = true)]
    pub max_clip: Option<f64>,

    /// Per-tensor method choice: uniform or mixed
    #[arg(long, default_value = "uniform")]
    pub recipe: String,

    /// Path to a per-tensor quantization assignment JSON (RCO/SLQ search output)
    #[arg(long)]
    pub assignments: Option<PathBuf>,

    /// Exact total budget in bytes for quantized tensor payloads
    #[arg(long = "budget-bytes")]
    pub budget_bytes: Option<u64>,

    /// Path to a JSON file with per-tensor uq* codebooks (SLQ search output)
    #[arg(long)]
    pub codebooks: Option<PathBuf>,
}

/// Entry point used by the binary.
pub fn run(mut args: QuantizeArgs) -> Result<(), QuantizeError> {
    let input = crate::either(
        "quantize",
        args.input_pos.take(),
        args.input.take(),
        "input",
    )
    .map_err(QuantizeError::invalid)?
    .ok_or_else(|| {
        QuantizeError::invalid("quantize: missing the input path (positionally, or with --input)")
    })?;
    let output = crate::either(
        "quantize",
        args.output_pos.take(),
        args.output.take(),
        "output",
    )
    .map_err(QuantizeError::invalid)?;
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

    let recipe = parse_recipe(&args.recipe).map_err(|err| err.prefixed("quantize: "))?;
    if recipe != Recipe::Uniform && args.assignments.is_some() {
        return Err(QuantizeError::invalid(
            "quantize: --recipe and --assignments are mutually exclusive",
        ));
    }

    let assignments = match args.assignments.as_deref() {
        Some(path) => Some(load_quant_assignments(path).map_err(|err| err.prefixed("quantize: "))?),
        None => None,
    };
    let codebooks = match args.codebooks.as_deref() {
        Some(path) => Some(load_uq_codebooks(path).map_err(|err| err.prefixed("quantize: "))?),
        None => None,
    };

    let opts = QuantizeOptions {
        input,
        output: out_path,
        method,
        recipe,
        assignments,
        budget_bytes: args.budget_bytes,
        min_clip,
        max_clip,
        codebooks,
        progress: PROGRESS,
    };
    run_quantize(&opts)
}

// ---------------------------------------------------------------------------
// Methods
// ---------------------------------------------------------------------------

/// A parsed quantization method.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct QuantMethod {
    pub(crate) name: String,
    /// Keep the tensor in its source dtype and copy its payload unchanged.
    /// `dtype` is meaningless for a keep method.
    pub(crate) keep: bool,
    pub(crate) dtype: DType,
    pub(crate) bits: u32,
    pub(crate) block_size: u32,
    pub(crate) super_size: u32,
    pub(crate) family: char,
}

/// Parses a `--method` value. Error text is the inner Go message, without the
/// `quantize:` prefix the caller adds.
pub(crate) fn parse_quant_method(value: &str) -> Result<QuantMethod, QuantizeError> {
    let block_size = QUANT_BLOCK_SIZE as u32;
    let super_size = QUANT_SUPER_SIZE as u32;
    let lower_trimmed = value.to_lowercase();
    let trimmed = lower_trimmed.trim();
    if trimmed == "keep" {
        // No dtype of its own: a kept tensor keeps whatever the source stored,
        // so this placeholder must never reach an encoder.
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
        "k3" => Some(("k3", DType::K3, 3, 'k')),
        "k2" => Some(("k2", DType::K2, 2, 'k')),
        "q8" => Some(("q8", DType::Q8, 8, 'q')),
        _ => None,
    };
    if trimmed == "q4" {
        // The reader still loads q4 containers; only producing them stopped.
        return Err(QuantizeError::invalid(
            "method \"q4\" is retired: k4 runs on the same 4-bit kernels at 4.31 bits per \
             weight instead of 4.50; use k4",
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
        return Err(QuantizeError::invalid(
            "int* quantization is reserved for activations and is not implemented",
        ));
    }

    if trimmed.starts_with("gq") {
        return parse_gq_method(trimmed);
    }

    let lower = value.to_lowercase();
    if lower.starts_with("uq") {
        // Go slices the original string here, not the trimmed or lowercased one.
        let bits: i32 = value
            .get(2..)
            .and_then(|rest| rest.parse::<i32>().ok())
            .ok_or_else(|| QuantizeError::invalid(format!("unsupported method {value:?}")))?;
        if bits > 4 {
            return Err(QuantizeError::invalid(format!(
                "method {value:?} is deprecated: a uq{bits} codebook costs more than it saves; use k6, q8 or gq{bits}"
            )));
        }
        if !(2..=8).contains(&bits) {
            return Err(QuantizeError::invalid(format!(
                "mcf: uq bits {bits} out of range [2,8]"
            )));
        }
        let dtype = uq_dtype_for_bits(bits as u32)?;
        return Ok(QuantMethod {
            keep: false,
            name: lower,
            dtype,
            bits: bits as u32,
            block_size,
            super_size,
            family: 'u',
        });
    }

    Err(QuantizeError::invalid(format!(
        "unsupported method {value:?}"
    )))
}

/// Parses `gqN` (group 128) or `gqN-G`. `name` is already lowercased and trimmed.
fn parse_gq_method(name: &str) -> Result<QuantMethod, QuantizeError> {
    let mut spec = name.strip_prefix("gq").unwrap_or(name);
    let mut group: i32 = 128;
    if let Some((bits_part, group_part)) = spec.split_once('-') {
        let parsed: i32 = group_part
            .parse()
            .map_err(|_| QuantizeError::invalid(format!("unsupported method {name:?}")))?;
        spec = bits_part;
        group = parsed;
    }
    let bits: i32 = spec
        .parse()
        .map_err(|_| QuantizeError::invalid(format!("unsupported method {name:?}")))?;
    if !(2..=8).contains(&bits) {
        return Err(QuantizeError::invalid(format!(
            "mcf: gq* bit width {bits} outside [2, 8]"
        )));
    }
    if !matches!(group, 32 | 64 | 128) {
        return Err(QuantizeError::invalid(format!(
            "mcf: gq* group size {group} unsupported (use 32, 64 or 128)"
        )));
    }
    let dtype = gq_dtype(bits as u32, group as u32)?;
    let name = gq_name(dtype)
        .ok_or_else(|| QuantizeError::invalid(format!("unsupported method {name:?}")))?;
    Ok(QuantMethod {
        keep: false,
        name,
        dtype,
        bits: bits as u32,
        block_size: group as u32,
        super_size: 0,
        family: 'g',
    })
}

pub(crate) fn is_quantizable_dtype(dtype: DType) -> bool {
    matches!(
        dtype,
        DType::F32 | DType::F16 | DType::BF16 | DType::NVFP4 | DType::MXFP8
    )
}

/// Whether a tensor's shape is a quantisable weight matrix:
/// - rank 2: `[rows, cols]` projections and embeddings
/// - rank 3: `[experts, rows, cols]` stacked MoE expert weights (`rows > 1`, `cols >= 32`),
///   excluding `[channels, 1, kernel_len]` depthwise 1-D conv kernels loaded via `read_f32`.
pub(crate) fn is_quantizable_shape(shape: &[usize]) -> bool {
    match shape {
        [_, _] => true,
        [_, rows, cols] => *rows > 1 && *cols >= 32,
        _ => false,
    }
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
        'k' if base.bits < 6 => "k6".to_string(),
        'g' if base.bits < 6 => format!("gq6-{}", base.block_size),
        _ => return None,
    };
    parse_quant_method(&name).ok()
}

/// Returns the tensors the mixed recipe upgrades, mapped to the upgraded method.
fn plan_mixed_recipe(names: &[String], base: &QuantMethod) -> HashMap<String, QuantMethod> {
    let Some(upgraded) = upgraded_method(base) else {
        return HashMap::new();
    };
    let mut plan: HashMap<String, QuantMethod> = HashMap::new();

    let mut layer_count: HashMap<&str, usize> = HashMap::new();
    for name in names {
        if let Some((prefix, index)) = layer_of(name) {
            let count = layer_count.entry(prefix).or_insert(0);
            *count = (*count).max(index + 1);
        }
    }

    let mut has_head = false;
    for name in names {
        if name == "lm_head.weight" || name.ends_with(".lm_head.weight") {
            plan.insert(name.clone(), upgraded.clone());
            has_head = true;
        }
    }

    for name in names {
        if !has_head && name.ends_with(".embed_tokens.weight") {
            plan.insert(name.clone(), upgraded.clone());
            continue;
        }
        if !is_value_or_down_projection(name) {
            continue;
        }
        if let Some((prefix, index)) = layer_of(name)
            && use_more_bits(index, *layer_count.get(prefix).unwrap_or(&0))
        {
            plan.insert(name.clone(), upgraded.clone());
        }
    }
    plan
}

fn is_value_or_down_projection(name: &str) -> bool {
    name.ends_with(".self_attn.v_proj.weight")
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
    prefix: String,
    pattern: String,
    is_glob: bool,
    method: QuantMethod,
}

impl QuantAssignments {
    fn method_for(&self, name: &str) -> QuantMethod {
        for glob in &self.globs {
            if glob.is_glob {
                if name.starts_with(&glob.prefix) {
                    return glob.method.clone();
                }
            } else if name == glob.pattern {
                return glob.method.clone();
            }
        }
        self.default_method.clone()
    }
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
        .unwrap_or_else(|| "k4".to_string());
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
            let is_glob = pattern.contains('*');
            let prefix = if is_glob {
                pattern.strip_suffix('*').unwrap_or(pattern).to_string()
            } else {
                pattern.clone()
            };
            globs.push(QuantGlob {
                prefix,
                pattern: pattern.clone(),
                is_glob,
                method,
            });
        }
    }
    globs.sort_by(|a, b| {
        b.prefix
            .len()
            .cmp(&a.prefix.len())
            .then_with(|| a.pattern.cmp(&b.pattern))
    });

    Ok(QuantAssignments {
        default_method,
        globs,
        budget,
    })
}

/// Reads the `--codebooks` JSON file:
/// `{"tensors": {"<name>": [[levels...] per super-block]}}`.
fn load_uq_codebooks(path: &Path) -> Result<HashMap<String, Vec<Vec<f32>>>, QuantizeError> {
    let raw = std::fs::read(path)?;
    let value: serde_json::Value =
        serde_json::from_slice(&raw).map_err(|source| QuantizeError::Json {
            what: "parse codebooks".to_string(),
            source,
        })?;
    let object = value
        .as_object()
        .ok_or_else(|| QuantizeError::invalid("parse codebooks: not a JSON object"))?;
    let tensors = object
        .get("tensors")
        .and_then(serde_json::Value::as_object)
        .ok_or_else(|| QuantizeError::invalid("codebooks file has no \"tensors\" object"))?;

    let mut out = HashMap::with_capacity(tensors.len());
    for (name, blocks) in tensors {
        if blocks.is_null() {
            out.insert(name.clone(), Vec::new());
            continue;
        }
        let blocks = blocks.as_array().ok_or_else(|| {
            QuantizeError::invalid(format!("codebooks {name:?}: expected an array of blocks"))
        })?;
        let mut converted = Vec::with_capacity(blocks.len());
        for block in blocks {
            if block.is_null() {
                converted.push(Vec::new());
                continue;
            }
            let levels = block.as_array().ok_or_else(|| {
                QuantizeError::invalid(format!(
                    "codebooks {name:?}: a block is not an array of levels"
                ))
            })?;
            let mut values = Vec::with_capacity(levels.len());
            for level in levels {
                let number = level.as_f64().ok_or_else(|| {
                    QuantizeError::invalid(format!("codebooks {name:?}: a level is not a number"))
                })?;
                values.push(number as f32);
            }
            converted.push(values);
        }
        out.insert(name.clone(), converted);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Paths
// ---------------------------------------------------------------------------

#[cfg(unix)]
fn os_bytes(value: &OsStr) -> Vec<u8> {
    use std::os::unix::ffi::OsStrExt;
    value.as_bytes().to_vec()
}

#[cfg(not(unix))]
fn os_bytes(value: &OsStr) -> Vec<u8> {
    value.to_string_lossy().into_owned().into_bytes()
}

#[cfg(unix)]
fn os_from_bytes(bytes: Vec<u8>) -> OsString {
    use std::os::unix::ffi::OsStringExt;
    OsString::from_vec(bytes)
}

#[cfg(not(unix))]
fn os_from_bytes(bytes: Vec<u8>) -> OsString {
    OsString::from(String::from_utf8_lossy(&bytes).into_owned())
}

/// `filepath.Base`.
fn go_base(path: &[u8]) -> Vec<u8> {
    if path.is_empty() {
        return b".".to_vec();
    }
    let mut end = path.len();
    while end > 0 && path[end - 1] == b'/' {
        end -= 1;
    }
    if end == 0 {
        return b"/".to_vec();
    }
    let mut start = end;
    while start > 0 && path[start - 1] != b'/' {
        start -= 1;
    }
    path[start..end].to_vec()
}

/// `filepath.Ext` over an already-extracted base name.
fn go_ext(base: &[u8]) -> Vec<u8> {
    match base.iter().rposition(|byte| *byte == b'.') {
        Some(index) => base[index..].to_vec(),
        None => Vec::new(),
    }
}

/// `filepath.Dir`.
fn go_dir(path: &[u8]) -> Vec<u8> {
    if path.is_empty() {
        return b".".to_vec();
    }
    let mut index = path.len();
    while index > 0 && path[index - 1] != b'/' {
        index -= 1;
    }
    go_clean(&path[..index])
}

/// `filepath.Join` for the two-element use the command needs.
fn go_join(elements: &[&[u8]]) -> Vec<u8> {
    let Some(start) = elements.iter().position(|element| !element.is_empty()) else {
        return Vec::new();
    };
    let mut joined = Vec::new();
    for (offset, element) in elements[start..].iter().enumerate() {
        if offset > 0 {
            joined.push(b'/');
        }
        joined.extend_from_slice(element);
    }
    go_clean(&joined)
}

/// `filepath.Clean` for slash-separated paths, translated from Go's lazybuf
/// implementation.
fn go_clean(path: &[u8]) -> Vec<u8> {
    if path.is_empty() {
        return b".".to_vec();
    }
    let rooted = path[0] == b'/';
    let mut buffer: Vec<u8> = Vec::with_capacity(path.len());
    let mut write = 0usize;
    let mut read = 0usize;
    let mut dotdot = 0usize;
    if rooted {
        buffer.push(b'/');
        write = 1;
        read = 1;
        dotdot = 1;
    }
    let length = path.len();
    while read < length {
        let byte = path[read];
        if byte == b'/' || (byte == b'.' && (read + 1 == length || path[read + 1] == b'/')) {
            read += 1;
        } else if byte == b'.'
            && read + 1 < length
            && path[read + 1] == b'.'
            && (read + 2 == length || path[read + 2] == b'/')
        {
            read += 2;
            if write > dotdot {
                write -= 1;
                while write > dotdot && buffer[write] != b'/' {
                    write -= 1;
                }
                buffer.truncate(write);
            } else if !rooted {
                if write > 0 {
                    buffer.push(b'/');
                    write += 1;
                }
                buffer.push(b'.');
                buffer.push(b'.');
                write += 2;
                dotdot = write;
            }
        } else {
            if write > 0 && buffer[write - 1] != b'/' {
                buffer.push(b'/');
                write += 1;
            }
            while read < length && path[read] != b'/' {
                buffer.push(path[read]);
                write += 1;
                read += 1;
            }
        }
    }
    if write == 0 {
        b".".to_vec()
    } else {
        buffer.truncate(write);
        buffer
    }
}

/// Resolves the output path exactly as Go's `resolveQuantOut`.
fn resolve_quant_out(
    input: &Path,
    output: Option<&Path>,
) -> Result<(PathBuf, bool), QuantizeError> {
    let input_bytes = os_bytes(input.as_os_str());
    if input_bytes.is_empty() {
        return Err(QuantizeError::invalid("input path required"));
    }
    if let Some(output) = output {
        let output_bytes = os_bytes(output.as_os_str());
        if !output_bytes.is_empty() {
            return Ok((output.to_path_buf(), false));
        }
    }

    let mut base = go_base(&input_bytes);
    if base.to_ascii_lowercase().ends_with(b".mcf") {
        let extension = go_ext(&base);
        base.truncate(base.len() - extension.len());
    }
    let mut name = base;
    name.extend_from_slice(b".quant.mcf");
    let directory = go_dir(&input_bytes);
    let joined = go_join(&[&directory, &name]);
    Ok((PathBuf::from(os_from_bytes(joined)), true))
}

/// `filepath.Abs` followed by string comparison, with the Go fallback.
fn absolute_bytes(path: &Path) -> Option<Vec<u8>> {
    let bytes = os_bytes(path.as_os_str());
    if bytes.first() == Some(&b'/') {
        return Some(go_clean(&bytes));
    }
    let current = std::env::current_dir().ok()?;
    let current = os_bytes(current.as_os_str());
    Some(go_join(&[&current, &bytes]))
}

fn same_path(a: &Path, b: &Path) -> bool {
    match (absolute_bytes(a), absolute_bytes(b)) {
        (Some(left), Some(right)) => left == right,
        _ => a.as_os_str() == b.as_os_str(),
    }
}

// ---------------------------------------------------------------------------
// Tensor reading
// ---------------------------------------------------------------------------

pub(crate) struct TensorInfo {
    pub(crate) dtype: DType,
    pub(crate) shape: Vec<usize>,
    pub(crate) data_off: u64,
    pub(crate) data_size: u64,
}

fn tensor_info_at(index: &TensorIndex<'_>, position: usize) -> Result<TensorInfo, QuantizeError> {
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

fn shape_as_u64(shape: &[usize]) -> Vec<u64> {
    shape.iter().map(|dimension| *dimension as u64).collect()
}

fn num_elements_u64(shape: &[usize]) -> Result<u64, QuantizeError> {
    if shape.is_empty() {
        return Ok(1);
    }
    let mut count: u64 = 1;
    for dimension in shape {
        if *dimension == 0 {
            return Err(QuantizeError::invalid("invalid dim 0"));
        }
        count = count
            .checked_mul(*dimension as u64)
            .ok_or_else(|| QuantizeError::invalid("tensor too large"))?;
    }
    Ok(count)
}

fn num_elements_usize(shape: &[usize]) -> Result<usize, QuantizeError> {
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

fn dtype_elem_size(dtype: DType) -> Result<u64, QuantizeError> {
    match dtype {
        DType::F32 | DType::I32 | DType::U32 => Ok(4),
        DType::F16 | DType::BF16 | DType::I16 | DType::U16 => Ok(2),
        DType::F64 | DType::I64 | DType::U64 => Ok(8),
        DType::I8 | DType::U8 => Ok(1),
        other => Err(QuantizeError::invalid(format!(
            "unsupported dtype {}",
            other.0
        ))),
    }
}

fn validate_tensor_range(info: &TensorInfo, data: &Section) -> Result<(), QuantizeError> {
    let end = info
        .data_off
        .checked_add(info.data_size)
        .ok_or_else(|| QuantizeError::invalid("mcf: tensor data offset overflow"))?;
    let section_end = data
        .offset
        .checked_add(data.size)
        .ok_or_else(|| QuantizeError::invalid("mcf: tensor data offset overflow"))?;
    if info.data_off < data.offset || end > section_end {
        return Err(QuantizeError::invalid("mcf: tensor data out of bounds"));
    }
    Ok(())
}

fn read_tensor_raw(
    file: &File,
    index: &TensorIndex<'_>,
    info: &TensorInfo,
    name: &str,
    data: &Section,
) -> Result<Vec<u8>, QuantizeError> {
    let position = index
        .find(name)
        .ok_or_else(|| QuantizeError::invalid("mcfstore: tensor not found"))?;
    let raw = index
        .read_tensor_data(file, position)
        .map_err(|source| QuantizeError::tensor_mcf(name, source))?;
    validate_tensor_range(info, data).map_err(|err| match err {
        QuantizeError::Invalid(message) => QuantizeError::tensor(name, message),
        other => other,
    })?;

    let elements = num_elements_u64(&info.shape)
        .map_err(|err| QuantizeError::tensor(name, format!("tensor {name}: {err}")))?;
    let wanted = if matches!(info.dtype, DType::NVFP4 | DType::MXFP8) {
        let format = match info.dtype {
            DType::MXFP8 => mcf::ExpertFormat::MxFp8,
            _ => mcf::ExpertFormat::NvFp4,
        };
        let len = usize::try_from(info.data_size)
            .map_err(|_| QuantizeError::tensor(name, format!("tensor {name}: tensor too large")))?;
        mcf::native_experts_layout(format, &shape_as_u64(&info.shape), len)
            .map_err(|source| QuantizeError::tensor_mcf(name, source))?
            .total_bytes
    } else if info.dtype.requires_aligned64() {
        quant_payload_size(&shape_as_u64(&info.shape), info.dtype)
            .map_err(|source| QuantizeError::tensor_mcf(name, source))?
    } else {
        let element_size = dtype_elem_size(info.dtype)
            .map_err(|err| QuantizeError::tensor(name, format!("tensor {name}: {err}")))?;
        elements.checked_mul(element_size).ok_or_else(|| {
            QuantizeError::tensor(name, format!("tensor {name}: tensor too large"))
        })?
    };
    if wanted != info.data_size {
        return Err(QuantizeError::tensor(
            name,
            format!(
                "tensor {name}: data size mismatch (want {wanted}, have {})",
                info.data_size
            ),
        ));
    }
    if raw.len() as u64 != info.data_size {
        return Err(QuantizeError::tensor(
            name,
            format!(
                "tensor {name}: raw length mismatch (want {}, have {})",
                info.data_size,
                raw.len()
            ),
        ));
    }
    Ok(raw)
}

pub(crate) fn read_tensor_f32(
    file: &File,
    index: &TensorIndex<'_>,
    info: &TensorInfo,
    name: &str,
    data: &Section,
) -> Result<Vec<f32>, QuantizeError> {
    let raw = read_tensor_raw(file, index, info, name, data)?;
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
        DType::NVFP4 | DType::MXFP8 => {
            let format = match info.dtype {
                DType::MXFP8 => mcf::ExpertFormat::MxFp8,
                _ => mcf::ExpertFormat::NvFp4,
            };
            let layout = mcf::native_experts_layout(format, &shape_as_u64(&info.shape), raw.len())
                .map_err(|source| QuantizeError::tensor_mcf(name, source))?;
            let mut out = vec![0.0f32; elements];
            mcf::decode_native_experts_to_f32(&raw, &layout, &mut out)
                .map_err(|source| QuantizeError::tensor_mcf(name, source))?;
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

#[allow(clippy::too_many_arguments)]
pub(crate) fn quantize_tensor(
    name: &str,
    source: &mut [f32],
    rows: usize,
    cols: usize,
    method: &QuantMethod,
    min_override: Option<f32>,
    max_override: Option<f32>,
    codebooks: Option<&[Vec<f32>]>,
) -> Result<(Vec<u8>, f32, f32), QuantizeError> {
    if rows == 0 || cols == 0 {
        return Err(QuantizeError::invalid("invalid tensor shape"));
    }
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| QuantizeError::invalid("tensor too large"))?;
    if source.len() != expected {
        return Err(QuantizeError::invalid("tensor size mismatch"));
    }

    let (minimum, maximum) = min_max_finite(source)?;
    let mut min_clip = minimum;
    let mut max_clip = maximum;
    if let (Some(minimum), Some(maximum)) = (min_override, max_override) {
        min_clip = minimum;
        max_clip = maximum;
    }
    if min_clip > max_clip {
        return Err(QuantizeError::invalid("min-clip greater than max-clip"));
    }

    if !matches!(method.family, 'q' | 'k' | 'u' | 'g') {
        return Err(QuantizeError::invalid("unsupported quantization family"));
    }

    if min_override.is_none() || max_override.is_none() {
        let largest = minimum.abs().max(maximum.abs());
        min_clip = -largest;
        max_clip = largest;
    } else {
        for value in source.iter_mut() {
            *value = clamp_value(*value, min_clip, max_clip);
        }
    }

    match method.family {
        'q' => {
            let payload = encode_q_tensor(source, rows, cols, method.bits)
                .map_err(|source| QuantizeError::tensor_mcf(name, source))?;
            Ok((payload, min_clip, max_clip))
        }
        'k' => {
            let payload = encode_k_tensor(source, rows, cols, method.bits)
                .map_err(|source| QuantizeError::tensor_mcf(name, source))?;
            Ok((payload, min_clip, max_clip))
        }
        'g' => {
            let (dtype, payload) =
                encode_gq_tensor(source, rows, cols, method.bits, method.block_size)
                    .map_err(|source| QuantizeError::tensor_mcf(name, source))?;
            if dtype != method.dtype {
                return Err(QuantizeError::invalid(format!(
                    "gq dtype mismatch: method {}, encoded {}",
                    method.name, dtype.0
                )));
            }
            Ok((payload, min_clip, max_clip))
        }
        'u' => {
            let (dtype, payload) = encode_uq_tensor(source, rows, cols, method.bits, codebooks)
                .map_err(|source| QuantizeError::tensor_mcf(name, source))?;
            if dtype != method.dtype {
                return Err(QuantizeError::invalid(format!(
                    "uq dtype mismatch: method {}, encoded {}",
                    method.name, dtype.0
                )));
            }
            Ok((payload, min_clip, max_clip))
        }
        _ => Err(QuantizeError::invalid("unsupported quantization family")),
    }
}

// ---------------------------------------------------------------------------
// Store validation (the `mcfstore.Open` subset the command relies on)
// ---------------------------------------------------------------------------

fn validate_quant_index(
    header_flags: u64,
    index: &TensorIndex<'_>,
    quant: Option<&QuantInfo<'_>>,
) -> Result<(), QuantizeError> {
    let mut needs_aligned = false;
    for position in 0..index.count() {
        let entry = index.entry(position)?;
        if entry.dtype.requires_aligned64() {
            let shape = index.shape(position)?;
            let wanted = quant_payload_size(&shape, entry.dtype)?;
            if entry.data_off % 64 != 0 {
                return Err(QuantizeError::invalid(
                    "mcf: quant tensor payload is not 64-byte aligned",
                ));
            }
            if entry.data_size != wanted {
                return Err(QuantizeError::invalid(
                    "mcf: quant tensor payload size mismatch",
                ));
            }
            needs_aligned = true;
        }
    }
    if needs_aligned && header_flags & FLAG_TENSOR_DATA_ALIGNED64 == 0 {
        return Err(QuantizeError::invalid(
            "mcf: missing FlagTensorDataAligned64 for quantized tensors",
        ));
    }

    if let Some(quant) = quant {
        for record in quant.records() {
            let record = record?;
            let position = record.tensor_index as usize;
            if position >= index.count() {
                return Err(QuantizeError::invalid(
                    "mcf: quant record tensor index out of range",
                ));
            }
            let entry = index.entry(position)?;
            if entry.dtype.0 != u16::from(record.method) {
                return Err(QuantizeError::invalid(
                    "mcf: quant record method does not match tensor dtype",
                ));
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------

struct QuantizeOptions {
    input: PathBuf,
    output: PathBuf,
    method: QuantMethod,
    recipe: Recipe,
    assignments: Option<QuantAssignments>,
    budget_bytes: Option<u64>,
    min_clip: Option<f32>,
    max_clip: Option<f32>,
    codebooks: Option<HashMap<String, Vec<Vec<f32>>>>,
    progress: usize,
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

fn run_quantize(opts: &QuantizeOptions) -> Result<(), QuantizeError> {
    let file = File::open(&opts.input)?;

    // mcfstore.Open: index, tensor data and optional quant info, then the
    // cross-section validation the command inherits from it.
    let index_section = file
        .section(SectionType::TENSOR_INDEX)
        .ok_or_else(|| QuantizeError::invalid("mcf: missing tensor index section"))?;
    let index_bytes = file.read_section(index_section)?;
    if index_bytes.is_empty() {
        return Err(QuantizeError::invalid("mcf: empty tensor index section"));
    }
    let index = TensorIndex::parse(&index_bytes)?;

    let data_section = *file
        .section(SectionType::TENSOR_DATA)
        .ok_or_else(|| QuantizeError::invalid("mcf: missing tensor data section"))?;

    let quant_bytes = match file.section(SectionType::QUANT_INFO) {
        Some(section) => {
            let bytes = file.read_section(section)?;
            if bytes.is_empty() {
                return Err(QuantizeError::invalid("mcf: empty quantinfo section"));
            }
            Some(bytes)
        }
        None => None,
    };
    {
        let quant = match quant_bytes.as_deref() {
            Some(bytes) => Some(QuantInfo::parse(bytes)?),
            None => None,
        };
        validate_quant_index(file.header().flags, &index, quant.as_ref())?;
    }

    let mut names = Vec::with_capacity(index.count());
    for position in 0..index.count() {
        names.push(index.name(position)?.to_string());
    }
    names.sort();

    let recipe_plan = if opts.recipe == Recipe::Mixed {
        let plan = plan_mixed_recipe(&names, &opts.method);
        eprintln!("mixed recipe upgraded_tensors={}", plan.len());
        plan
    } else {
        HashMap::new()
    };

    let output = std::fs::File::create(&opts.output)?;
    let mut writer = Writer::new(output)?;
    // A per-tensor plan can pick a 64-byte-aligned dtype while the global method
    // does not, so the flag follows everything the plan can apply.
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

    for section in file.sections() {
        match section.ty {
            SectionType::TENSOR_INDEX | SectionType::TENSOR_DATA | SectionType::QUANT_INFO => {
                continue;
            }
            _ => {
                let data = file.read_section(section).map_err(|_| {
                    QuantizeError::invalid("quantize: failed to read section payload")
                })?;
                writer.write_section(section.ty, section.version, &data)?;
            }
        }
    }

    let mut records: Vec<TensorIndexRecord> = Vec::with_capacity(names.len());
    let mut quant_records: Vec<QuantRecord> = Vec::with_capacity(names.len());
    let mut quantized_bytes: u64 = 0;

    {
        let mut tensor_data =
            writer.begin_section(SectionType::TENSOR_DATA, QUANT_TENSOR_DATA_VERSION)?;

        for (position, name) in names.iter().enumerate() {
            if opts.progress > 0 && position % opts.progress == 0 {
                eprintln!(
                    "quantizing tensor progress={}/{} name={name}",
                    position,
                    names.len()
                );
            }

            let info = tensor_info(&index, name)?;
            if info.dtype.requires_aligned64() && !matches!(info.dtype, DType::NVFP4 | DType::MXFP8)
            {
                return Err(QuantizeError::tensor(name, "already quantized"));
            }
            let shape = shape_as_u64(&info.shape);

            let mut method = opts.method.clone();
            if let Some(assignments) = &opts.assignments {
                method = assignments.method_for(name);
            }
            if let Some(upgraded) = recipe_plan.get(name) {
                method = upgraded.clone();
            }
            // `keep` copies the payload through untouched, which is what a
            // leave-one-out experiment needs: quantise one tensor, keep the rest.
            let should_quantize = is_quantizable_shape(&info.shape)
                && is_quantizable_dtype(info.dtype)
                && !method.keep;

            let (payload, out_dtype, min_clip, max_clip) = if should_quantize {
                let mut values = read_tensor_f32(&file, &index, &info, name, &data_section)?;
                let (rows, cols) = if info.shape.len() == 3 {
                    let rows = info.shape[0]
                        .checked_mul(info.shape[1])
                        .ok_or_else(|| QuantizeError::tensor(name, "tensor row count overflow"))?;
                    (rows, info.shape[2])
                } else {
                    (info.shape[0], info.shape[1])
                };
                let codebooks = opts
                    .codebooks
                    .as_ref()
                    .and_then(|books| books.get(name))
                    .map(Vec::as_slice);
                let (payload, min_clip, max_clip) = quantize_tensor(
                    name,
                    &mut values,
                    rows,
                    cols,
                    &method,
                    opts.min_clip,
                    opts.max_clip,
                    codebooks,
                )
                .map_err(|err| match err {
                    QuantizeError::Invalid(message) => QuantizeError::tensor(name, message),
                    other => other,
                })?;
                quantized_bytes += payload.len() as u64;
                if let Some(budget) = opts.effective_budget()
                    && quantized_bytes > budget
                {
                    return Err(QuantizeError::invalid(format!(
                        "quantize: quantized payloads total {quantized_bytes} bytes after {name}, exceeding budget {budget} bytes"
                    )));
                }
                (payload, method.dtype, min_clip, max_clip)
            } else {
                let payload = read_tensor_raw(&file, &index, &info, name, &data_section)?;
                (payload, info.dtype, 0.0, 0.0)
            };

            tensor_data.align(64)?;
            let offset = tensor_data.current_abs_offset()?;
            tensor_data.write_all(&payload)?;

            let tensor_index = records.len() as u32;
            records.push(TensorIndexRecord {
                name: name.clone(),
                dtype: out_dtype,
                shape: shape.clone(),
                data_off: offset,
                data_size: payload.len() as u64,
            });

            if should_quantize {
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
    }

    if let Some(budget) = opts.effective_budget() {
        if quantized_bytes > budget {
            return Err(QuantizeError::invalid(format!(
                "quantize: quantized payloads total {quantized_bytes} bytes, exceeding budget {budget} bytes"
            )));
        }
        eprintln!("quantized payload budget used={quantized_bytes} budget={budget}");
    }

    let index_payload = encode_tensor_index_section(&records)?;
    writer.write_section(
        SectionType::TENSOR_INDEX,
        TENSOR_INDEX_VERSION,
        &index_payload,
    )?;

    let quant_payload = encode_quant_info_section(&quant_records)?;
    writer.write_section(SectionType::QUANT_INFO, QUANT_INFO_VERSION, &quant_payload)?;

    writer.finalise()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_methods() {
        let method = parse_quant_method("K4").expect("k4");
        assert_eq!(method.name, "k4");
        assert_eq!(method.family, 'k');

        let method = parse_quant_method("gq4").expect("gq4");
        assert_eq!(method.name, "gq4-128");
        assert_eq!(method.block_size, 128);

        let method = parse_quant_method("GQ2-32").expect("gq2-32");
        assert_eq!(method.name, "gq2-32");

        let method = parse_quant_method("UQ3").expect("uq3");
        assert_eq!(method.name, "uq3");
        assert_eq!(method.family, 'u');
    }

    /// `keep` copies a tensor through untouched, which is what a leave-one-out
    /// experiment needs: one tensor quantised, every other tensor identical to
    /// the source.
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

    /// An assignment file that names `keep` for a tensor must leave it alone
    /// while still quantising the tensors that name a real method.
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
        let plan = plan_mixed_recipe(&names, &base);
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
        let plan = plan_mixed_recipe(&names, &base);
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
    fn q4_is_not_produced() {
        let err = parse_quant_method("q4").expect_err("q4 is retired");
        assert!(err.to_string().contains("use k4"), "{err}");
        assert!(parse_quant_method("k4").is_ok());
    }

    #[test]
    fn upgraded_method_keeps_group() {
        let base = parse_quant_method("gq3-64").expect("gq3-64");
        let upgraded = upgraded_method(&base).expect("upgrade");
        assert_eq!(upgraded.name, "gq6-64");
        assert!(upgraded_method(&parse_quant_method("gq6-128").expect("gq6")).is_none());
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
    fn clean_matches_go_cases() {
        assert_eq!(go_clean(b""), b".");
        assert_eq!(go_clean(b"a/b/../c"), b"a/c");
        assert_eq!(go_clean(b"a/../../b"), b"../b");
        assert_eq!(go_clean(b"/../a"), b"/a");
        assert_eq!(go_clean(b"//a///b/"), b"/a/b");
        assert_eq!(go_clean(b"./a"), b"a");
        assert_eq!(go_clean(b"a/.."), b".");
    }

    #[test]
    fn base_dir_and_join() {
        assert_eq!(go_base(b"a/b/c.mcf"), b"c.mcf");
        assert_eq!(go_base(b"a/b/"), b"b");
        assert_eq!(go_base(b"/"), b"/");
        assert_eq!(go_base(b""), b".");
        assert_eq!(go_dir(b"a/b.mcf"), b"a");
        assert_eq!(go_dir(b"a"), b".");
        assert_eq!(go_dir(b"a/b/"), b"a/b");
        assert_eq!(go_join(&[b".", b"x.quant.mcf"]), b"x.quant.mcf");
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
        let (payload, min_clip, max_clip) =
            quantize_tensor("t", &mut values, 2, 70, &method, None, None, None).expect("quantize");
        assert_eq!(min_clip, -3.5);
        assert_eq!(max_clip, 3.5);
        let expected = quant_payload_size(&[2, 70], method.dtype).expect("size");
        assert_eq!(payload.len() as u64, expected);
    }

    #[test]
    fn quantize_tensor_clamps_with_overrides() {
        let method = parse_quant_method("q8").expect("q8");
        let mut values = sample_values(1, 70);
        values[0] = 9.0;
        values[1] = -9.0;
        let (_, min_clip, max_clip) = quantize_tensor(
            "t",
            &mut values,
            1,
            70,
            &method,
            Some(-2.0),
            Some(2.0),
            None,
        )
        .expect("quantize");
        assert_eq!(min_clip, -2.0);
        assert_eq!(max_clip, 2.0);
        assert_eq!(values[0], 2.0);
        assert_eq!(values[1], -2.0);
    }

    #[test]
    fn quantize_tensor_rejects_bad_input() {
        let method = parse_quant_method("k4").expect("k4");
        let mut nan = vec![0.0f32; 4];
        nan[2] = f32::NAN;
        assert!(quantize_tensor("t", &mut nan, 2, 2, &method, None, None, None).is_err());

        let mut short = vec![0.0f32; 3];
        assert!(quantize_tensor("t", &mut short, 2, 2, &method, None, None, None).is_err());

        let mut values = sample_values(1, 70);
        let error = quantize_tensor(
            "t",
            &mut values,
            1,
            70,
            &method,
            Some(2.0),
            Some(-2.0),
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
                data_off: nv_off,
                data_size: nv_payload.len() as u64,
            },
            mcf::TensorIndexRecord {
                name: "layers.20.mlp.experts.down_proj".to_string(),
                dtype: DType::MXFP8,
                shape: shape.to_vec(),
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

        run(QuantizeArgs {
            input_pos: None,
            input: Some(src.clone()),
            output_pos: None,
            output: Some(dst.clone()),
            method: "gq3-32".to_string(),
            recipe: "uniform".to_string(),
            min_clip: None,
            max_clip: None,
            assignments: None,
            codebooks: None,
            budget_bytes: None,
        })
        .expect("quantize rank3 native experts");

        let out_file = mcf::File::map(&dst).expect("open dst");
        let idx_sec = out_file
            .section(mcf::SectionType::TENSOR_INDEX)
            .expect("idx sec");
        let out_idx = mcf::TensorIndex::parse(out_file.section_data(idx_sec).expect("idx data"))
            .expect("parse idx");
        assert_eq!(out_idx.count(), 2);
        let want_dtype = mcf::gq_dtype(3, 32).expect("gq3-32 dtype");
        for i in 0..2 {
            let entry = out_idx.entry(i).expect("entry");
            assert_eq!(entry.dtype, want_dtype);
            assert_eq!(out_idx.shape(i).expect("shape"), shape);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn is_quantizable_shape_excludes_depthwise_convs() {
        assert!(!is_quantizable_shape(&[2048]));
        assert!(is_quantizable_shape(&[2048, 2048]));
        assert!(!is_quantizable_shape(&[2048, 1, 7]));
        assert!(!is_quantizable_shape(&[6144, 1, 4]));
        assert!(is_quantizable_shape(&[128, 2304, 1152]));
        assert!(is_quantizable_shape(&[2, 2, 32]));
        assert!(!is_quantizable_shape(&[32, 3, 7, 7]));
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
        let conv_shape = [8u64, 1u64, 7u64];
        let conv_bytes: Vec<u8> = (0..(8 * 7))
            .flat_map(|i| (0x3f80u16.wrapping_add(i as u16)).to_le_bytes())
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
                data_off: conv_off,
                data_size: conv_bytes.len() as u64,
            },
            mcf::TensorIndexRecord {
                name: "model.layers.0.self_attn.q_proj.weight".to_string(),
                dtype: DType::BF16,
                shape: proj_shape.to_vec(),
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
            codebooks: None,
            budget_bytes: None,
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
}
