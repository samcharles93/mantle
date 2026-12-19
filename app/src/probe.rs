//! `mantle probe`: measure each tensor's error under each quantisation method.
//!
//! Quantises each 2-D tensor with each method, decodes it, and measures the
//! error in the tensor's output over activations captured from sample text.
//! Also records the exact quantised size.
//!
//! Relative error is `sum_r ||Wq x_r - W x_r||^2 / sum_r ||W x_r||^2` over the
//! captured rows `x_r`, so tensors of different widths compare. It ranks
//! tensors; it does not predict end-task loss. The rows are a seeded uniform
//! sample over all `--tokens`, so the whole text counts, not its opening.
//!
//! The model runs one token at a time on the CPU, because the capture hooks
//! the scalar matvec path.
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

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::Arc;

use clap::Args;
use mantle_engine::kv::KvDtype;
use mantle_engine::loader::LoadOptions;
use mantle_engine::runner::Runner;
use mantle_engine::taps;
use mantle_kernels::gemm::quant::{QuantMat, dequantize_row};
use mantle_tokenizer::from_mcf::TokenizerPaths;
use mcf::{ContainerSet, SectionType, TensorIndex};
use rayon::prelude::*;

use crate::importance::{column_mean_squares, normalised};
use crate::quantize::{
    QuantMethod, TensorInfo, is_quantizable_dtype, parse_quant_method, quantize_tensor,
    read_tensor_f32, sorted_tensors, tensor_info_at,
};
use crate::text::encode;
use crate::{BackendRequest, Engine, prepare_model};

/// Arguments for `mantle probe`.
#[derive(Args, Debug)]
pub struct ProbeArgs {
    /// Unquantised .mcf model
    #[arg(index = 1, value_name = "MODEL")]
    pub model_pos: Option<PathBuf>,

    /// Sample text file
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

    /// Candidate methods, comma-separated (`k4,gq4-128,q8`)
    #[arg(
        long = "methods",
        value_name = "LIST",
        default_value = "k2,k3,k4,k6,q8",
        help_heading = "Scoring"
    )]
    pub methods: String,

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

    /// Backend for `--score kl`
    #[arg(long = "backend", default_value = "cpu", value_parser = ["cpu", "cuda"], help_heading = "Scoring")]
    pub backend: String,

    /// Write per-input-column importance for `quantize --importance`
    #[arg(
        long = "importance-out",
        value_name = "PATH",
        help_heading = "Calibration"
    )]
    pub importance_out: Option<PathBuf>,

    /// Write input Hessian statistics for `quantize --calibration` (GPTQ)
    ///
    /// Estimates a matrix as wide as each tensor's input; pass several times that many `--tokens`.
    #[arg(
        long = "calibration-out",
        value_name = "PATH",
        help_heading = "Calibration"
    )]
    pub calibration_out: Option<PathBuf>,

    /// Score nq4/tq candidates using an existing importance file
    #[arg(long, value_name = "PATH", help_heading = "Calibration")]
    pub importance: Option<PathBuf>,

    /// Score nq4/tq candidates using an existing GPTQ calibration file
    ///
    /// Pair with held-out text to measure out-of-domain error-feedback carryover.
    #[arg(long, value_name = "PATH", help_heading = "Calibration")]
    pub calibration: Option<PathBuf>,

    /// GPTQ damping factor (with `--calibration`)
    #[arg(long, value_name = "VAL", default_value_t = mcf::DEFAULT_DAMP, help_heading = "Calibration")]
    pub damp: f64,

    /// Code highest-energy columns first (with `--calibration`)
    #[arg(long = "act-order", help_heading = "Calibration")]
    pub act_order: bool,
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
    rows: usize,
    cols: usize,
    candidates: Vec<(String, Candidate)>,
}

pub fn run(mut args: ProbeArgs) -> Result<(), Box<dyn std::error::Error>> {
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
    let text_files = if args.text_file.is_empty() {
        vec![free.require(None, "TEXT_FILE", "--text-file")?]
    } else {
        std::mem::take(&mut args.text_file)
    };
    let out = free.require(args.out.take(), "OUT", "--out")?;
    free.finish()?;
    if args.rows == 0 || args.tokens == 0 {
        return Err("probe: --rows and --tokens must be greater than zero".into());
    }
    let mut methods: Vec<QuantMethod> = Vec::new();
    for raw in args.methods.split(',') {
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
        return crate::probe_kl::run(&model_path, &text_files, &methods, &args, &out);
    }
    if args.backend != "cpu" {
        return Err(
            "probe: --score output requires --backend cpu; use --score kl --backend cuda".into(),
        );
    }

    // Use the normal loader, so the captured activations match a real run.
    let load_opts = LoadOptions {
        build_quant_cache: true,
        cache_q8: false,
        cache_type: KvDtype::F32,
        ..LoadOptions::default()
    };
    let paths = TokenizerPaths::default();
    let prepared = prepare_model(
        BackendRequest {
            model: &model_path,
            tokenizer_paths: &paths,
            backend: "cpu",
            max_context: Some(args.tokens + 8),
            loops: None,
            loop_exit: None,
            cpu_only: None,
            profile: false,
            mtp: false,
            mtp_steps: None,
            specache: None,
        },
        &load_opts,
    )?;
    let windows = load_token_windows(&text_files, &prepared.tokenizer, args.tokens)
        .map_err(|err| -> Box<dyn std::error::Error> { err })?;

    // Shape and dtype come from the tensor index, so the model is not loaded
    // twice.
    let set = ContainerSet::open(&model_path)?;
    let file = set.primary();
    let index_section = file
        .section(SectionType::TENSOR_INDEX)
        .ok_or("probe: missing tensor index section")?;
    let index_bytes = file.read_section(index_section)?;
    if index_bytes.is_empty() {
        return Err("probe: empty tensor index section".into());
    }
    let index = TensorIndex::parse(&index_bytes)?;
    let data_sections = mcf::validate_split_tensor_store(&set, &index)?;

    let targets = quantizable_targets(&index, args.tensors.as_deref())?;
    let wanted: Vec<String> = targets.iter().map(|(name, _)| name.clone()).collect();

    // One forward, with the matvec activations captured.
    let mut model: Box<dyn mantle_engine::generate::Model> = match prepared.engine {
        Engine::Cpu(instance) => Box::new(Runner::load(*instance)?),
        #[cfg(feature = "cuda")]
        Engine::Cuda(_) => return Err("probe: requires the CPU backend".into()),
    };
    let session = if args.calibration_out.is_some() {
        taps::begin_with_moments(&wanted, args.rows)
    } else {
        taps::begin(&wanted, args.rows)
    };
    let mut ran = 0usize;
    for window in &windows {
        let prompt = &window[..window.len() - 1];
        ran += prompt.len();
        if args.chunk > 0 {
            for chunk in prompt.chunks(args.chunk) {
                model.reset();
                model.prefill(chunk)?;
            }
        } else {
            model.reset();
            model.prefill(prompt)?;
        }
    }
    let captured = session.finish();
    drop(model);
    if captured.is_empty() {
        return Err(
            "probe: no activations were captured; the model path is not instrumented".into(),
        );
    }

    let statistics = Statistics {
        importance: match args.importance.as_deref() {
            Some(path) => Some(
                crate::importance::read(path)
                    .map_err(|err| -> Box<dyn std::error::Error> { err })?,
            ),
            None => None,
        },
        calibration: match args.calibration.as_deref() {
            // Factors are built as each scored tensor asks, so a probe of a
            // few tensors does not pay for the whole file.
            Some(path) => Some(
                crate::importance::Calibration::open(path, args.damp, args.act_order)
                    .map_err(|err| -> Box<dyn std::error::Error> { err })?,
            ),
            None => None,
        },
    };

    // Keep target order through the parallel pass so the table and first
    // error reported are the same as a serial run's.
    let calibration = statistics
        .calibration
        .as_ref()
        .filter(|_| methods.iter().any(|m| matches!(m.family, 'n' | 't' | 'c')));
    let scored = crate::importance::map_by_source(&targets, calibration, |_, name, info| {
        score(
            name,
            info,
            &captured,
            &methods,
            &statistics,
            &Store {
                set: &set,
                data_sections: &data_sections,
            },
        )
    });
    drop(statistics);

    let mut rows_out: Vec<Row> = Vec::new();
    let mut importance_out: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    let mut probed = 0usize;
    let mut skipped: Vec<String> = Vec::new();
    let mut off_route: Vec<String> = Vec::new();
    let mut unseen = 0usize;
    for result in scored {
        // Widened here because `run` returns the non-`Send` error type.
        let scored = result.map_err(|err| -> Box<dyn std::error::Error> { err })?;
        match scored {
            Scored::Unseen => unseen += 1,
            Scored::Skipped(note) => skipped.push(note),
            Scored::Probed {
                row,
                off_route: tier,
                importance,
            } => {
                importance_out.insert(row.name.clone(), importance);
                if tier {
                    off_route.push(row.name.clone());
                }
                rows_out.push(row);
                probed += 1;
            }
        }
    }

    if rows_out.is_empty() {
        return Err("probe: no captured activations match a 2-D float tensor".into());
    }
    if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(
        &out,
        table_json(
            &model_path,
            &args,
            &method_names,
            &rows_out,
            &skipped,
            &off_route,
            ran,
        ),
    )?;

    if let Some(path) = &args.importance_out {
        crate::importance::write(path, &importance_out)
            .map_err(|err| -> Box<dyn std::error::Error> { err })?;
        println!("{}", path.display());
    }
    if let Some(path) = &args.calibration_out {
        let moments: BTreeMap<String, _> = importance_out
            .keys()
            .filter_map(|name| Some((name.clone(), Arc::clone(captured.moments(name)?))))
            .collect();
        let missing = importance_out.len() - moments.len();
        if missing > 0 {
            eprintln!(
                "probe: {missing} tensors have no calibration statistics (their input did not match the tensor they were fused with)"
            );
        }
        crate::importance::write_calibration(path, &moments)
            .map_err(|err| -> Box<dyn std::error::Error> { err })?;
        println!("{}", path.display());
    }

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

type ProbeError = Box<dyn std::error::Error + Send + Sync>;

/// Activation statistics from other runs that the candidates are coded with,
/// as `quantize` would use them.
struct Statistics {
    importance: Option<HashMap<String, Vec<f32>>>,
    calibration: Option<crate::importance::Calibration>,
}

/// Where the source tensors are read from.
#[derive(Clone, Copy)]
struct Store<'a> {
    set: &'a ContainerSet,
    data_sections: &'a [Option<mcf::Section>],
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
        importance: Vec<f32>,
    },
}

/// Quantises one tensor with each method and measures the output error over
/// its captured rows.
fn score(
    name: &str,
    info: &TensorInfo,
    captured: &taps::Captured,
    methods: &[QuantMethod],
    statistics: &Statistics,
    store: &Store<'_>,
) -> Result<Scored, ProbeError> {
    let Store { set, data_sections } = *store;
    let Some(tensor) = captured.get(name) else {
        return Ok(Scored::Unseen);
    };
    let tensor_rows = info.shape[0];
    let cols = info.shape[1];
    if tensor.cols != cols {
        return Ok(Scored::Skipped(format!(
            "{name}: captured width {} does not match {cols} columns",
            tensor.cols
        )));
    }
    let shard = set.shard(info.shard_index)?;
    let data_section = data_sections
        .get(info.shard_index as usize)
        .and_then(|s| s.as_ref())
        .ok_or_else(|| ProbeError::from("probe: missing tensor data section"))?;
    let source = read_tensor_f32(shard, info, name, data_section)?;
    if source.len() != tensor_rows * cols {
        return Ok(Scored::Skipped(format!(
            "{name}: source has the wrong element count"
        )));
    }
    let supplied = statistics
        .importance
        .as_ref()
        .and_then(|vectors| vectors.get(name));
    if let Some(vector) = supplied
        && vector.len() != cols
    {
        return Err(format!(
            "{name}: importance has {} columns, the tensor {cols}",
            vector.len()
        )
        .into());
    }
    // The full-precision output of this tensor over the captured rows.
    let reference = matvec_rows(&source, tensor_rows, cols, &tensor.values, tensor.rows);
    let denominator: f64 = reference
        .iter()
        .map(|v| f64::from(*v) * f64::from(*v))
        .sum();
    if denominator == 0.0 {
        return Ok(Scored::Skipped(format!(
            "{name}: the reference output is all zeros"
        )));
    }

    // Build only the bases the encoders will use, after ruling out skipped rows.
    let importance = column_mean_squares(&tensor.values, tensor.rows, cols);
    let factor = match &statistics.calibration {
        Some(calibration) if methods.iter().any(|m| matches!(m.family, 'n' | 't')) => {
            calibration.factor(name, cols)?
        }
        _ => None,
    };
    let factor_tc = match &statistics.calibration {
        Some(calibration) if methods.iter().any(|m| m.family == 'c') => {
            calibration.factor_fwht64(name, cols)?
        }
        _ => None,
    };
    let derived = match (&statistics.importance, &factor) {
        (Some(_), _) => None,
        (None, Some(factor)) => normalised(factor.diag()),
        (None, None) => normalised(&importance),
    };
    let weighting = supplied.map(Vec::as_slice).or(derived.as_deref());
    let mut candidates = Vec::with_capacity(methods.len());
    for method in methods {
        let method_factor = if method.family == 'c' {
            factor_tc.as_deref()
        } else {
            factor.as_deref()
        };
        let (payload, _min_clip, _max_clip) = quantize_tensor(
            name,
            source.as_slice(),
            tensor_rows,
            cols,
            method,
            None,
            None,
            None,
            weighting,
            method_factor,
        )?;
        let bytes = payload.len() as u64;
        let decoded = decode_payload(&payload, method, tensor_rows, cols)?;
        drop(payload);
        let output = matvec_rows(&decoded, tensor_rows, cols, &tensor.values, tensor.rows);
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
            rows: tensor_rows,
            cols,
            candidates,
        },
        off_route: tensor.off_route,
        importance,
    })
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

/// The 2-D float tensors `quantize` can act on, sorted by name, narrowed to
/// `filter` (comma-separated names, or prefixes ending in `*`) when given.
pub(crate) fn quantizable_targets(
    index: &TensorIndex<'_>,
    filter: Option<&str>,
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
        if info.shape.len() == 2 && is_quantizable_dtype(info.dtype) && keep(name) {
            targets.push((name.to_owned(), info));
        }
    }
    if targets.is_empty() {
        return Err("probe: no 2-D float tensors to probe".into());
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
