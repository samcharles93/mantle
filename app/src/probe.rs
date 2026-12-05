//! `mantle probe`: measure what a candidate quantisation costs each tensor.
//!
//! The pipeline needs a scored cost table before it can allocate bits. This
//! command produces one: for every 2-D tensor it quantises the weights with
//! each candidate method, decodes them back, and reports the error that method
//! injects into the tensor's *output* over activations captured from a real
//! forward pass, together with the exact payload size.
//!
//! That is GSQ's criterion (`models/base.py: calculate_mse` compares the
//! quantised layer output against the full-precision one), measured without any
//! gradient search: capture the input rows once, then score every candidate
//! analytically. The reference pipeline in [QUANT-PLAN.md](../../QUANT-PLAN.md)
//! section 3b uses the same layer-wise output error as its candidate score.
//!
//! Relative error is `sum_r ||Wq x_r - W x_r||^2 / sum_r ||W x_r||^2` over the
//! captured rows `x_r`, so it is scale-free and comparable across tensors of
//! different widths. It is not additive across layers, so it ranks tensors
//! rather than predicting end-task loss; `mantle compare` is the acceptance
//! gate for a finished container.
//!
//! The forward runs one token at a time on the CPU backend, because the capture
//! hooks the scalar matvec path. A capture keeps at most `--rows` activations
//! per tensor.

use std::collections::HashMap;
use std::path::PathBuf;

use clap::Args;
use mantle_engine::kv::KvDtype;
use mantle_engine::loader::LoadOptions;
use mantle_engine::runner::Runner;
use mantle_engine::taps;
use mantle_kernels::gemm::quant::{QuantMat, dequantize_row};
use mantle_tokenizer::from_mcf::TokenizerPaths;
use mcf::{File, SectionType, TensorIndex};

use crate::quantize::{
    QuantMethod, TensorInfo, is_quantizable_dtype, parse_quant_method, quantize_tensor,
    read_tensor_f32, tensor_info,
};
use crate::text::encode;
use crate::{BackendRequest, Engine, prepare_model};

/// Arguments for `mantle probe`.
#[derive(Args, Debug)]
pub struct ProbeArgs {
    /// .mcf to probe (the full-precision or bf16 reference container)
    #[arg(index = 1, value_name = "MODEL")]
    pub model_pos: Option<PathBuf>,

    /// .mcf to probe (same argument as the positional)
    #[arg(short = 'm', long = "model")]
    pub model: Option<PathBuf>,

    /// Plain text whose tokens drive the captured activations
    #[arg(index = 2, value_name = "TEXT_FILE")]
    pub text_file_pos: Option<PathBuf>,

    /// Plain text whose tokens drive the captured activations (same argument as
    /// the positional)
    #[arg(long = "text-file")]
    pub text_file: Option<PathBuf>,

    /// Candidate methods, comma separated (`k4,gq4-128,q8`)
    #[arg(long = "methods", default_value = "k2,k3,k4,k6,q8")]
    pub methods: String,

    /// Tokens to run through the forward
    #[arg(long = "tokens", default_value_t = 128)]
    pub tokens: usize,

    /// Activation rows to keep per tensor
    #[arg(long = "rows", default_value_t = 64)]
    pub rows: usize,

    /// Write the cost table here
    #[arg(index = 3, value_name = "OUT")]
    pub out_pos: Option<PathBuf>,

    /// Write the cost table here (same argument as the positional)
    #[arg(long = "out")]
    pub out: Option<PathBuf>,
}

/// One candidate's measurement for one tensor.
struct Candidate {
    bytes: u64,
    /// `sum ||Wq x - W x||^2 / n`, the per-output-element error in the model's
    /// own units. This is the additive quantity an allocation minimises.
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
    let model_path = crate::either("probe", args.model_pos.take(), args.model.take(), "model")?
        .ok_or("probe: missing the model path (positionally, or with --model)")?;
    let text_file = crate::either(
        "probe",
        args.text_file_pos.take(),
        args.text_file.take(),
        "text-file",
    )?
    .ok_or("probe: missing the text file (positionally, or with --text-file)")?;
    let out = crate::either("probe", args.out_pos.take(), args.out.take(), "out")?
        .ok_or("probe: missing the output path (positionally, or with --out)")?;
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

    // The tokenizer and the forward come from the normal loader path, so the
    // captured activations are the ones a run would see.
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
            max_context: args.tokens + 8,
            cpu_only: None,
        },
        &load_opts,
    )?;
    let text = std::fs::read_to_string(&text_file)?;
    let tokens = encode(&prepared.tokenizer, &text)?;
    if tokens.len() < 2 {
        return Err("probe: the text file has fewer than two tokens".into());
    }
    let window = &tokens[..tokens.len().min(args.tokens + 1)];

    // Candidate methods apply to the file's 2-D quantizable tensors. Shape and
    // dtype come from the index, so no second model load is needed.
    let file = File::open(&model_path)?;
    let index_section = file
        .section(SectionType::TENSOR_INDEX)
        .ok_or("probe: missing tensor index section")?;
    let index_bytes = file.read_section(index_section)?;
    if index_bytes.is_empty() {
        return Err("probe: empty tensor index section".into());
    }
    let index = TensorIndex::parse(&index_bytes)?;
    let data_section = mcf::validate_tensor_store(&file, &index)?;

    let mut names: Vec<String> = Vec::with_capacity(index.count());
    for position in 0..index.count() {
        names.push(index.name(position)?.to_string());
    }
    names.sort();

    let mut targets: Vec<(String, TensorInfo)> = Vec::new();
    for name in &names {
        let info = tensor_info(&index, name)?;
        if info.shape.len() == 2 && is_quantizable_dtype(info.dtype) {
            targets.push((name.clone(), info));
        }
    }
    if targets.is_empty() {
        return Err("probe: no 2-D float tensors to probe".into());
    }
    let wanted: Vec<String> = targets.iter().map(|(name, _)| name.clone()).collect();

    // One forward, with the matvec activations captured.
    let mut model: Box<dyn mantle_engine::generate::Model> = match prepared.engine {
        Engine::Cpu(instance) => Box::new(Runner::load(*instance)?),
        #[cfg(feature = "cuda")]
        Engine::Cuda(_) => return Err("probe: the CPU backend is required".into()),
    };
    model.reset();
    let session = taps::begin(&wanted, args.rows);
    let mut ran = 0usize;
    for &token in &window[..window.len() - 1] {
        model.forward_token(token)?;
        ran += 1;
    }
    let captured = session.finish();
    if captured.is_empty() {
        return Err(
            "probe: no activations were captured; the model path is not instrumented".into(),
        );
    }

    let mut rows_out: Vec<Row> = Vec::new();
    let mut probed = 0usize;
    let mut skipped: Vec<String> = Vec::new();
    for (name, info) in &targets {
        let Some(tensor) = captured.get(name) else {
            continue;
        };
        let tensor_rows = info.shape[0];
        let cols = info.shape[1];
        if tensor.cols != cols {
            skipped.push(format!(
                "{name}: captured width {} does not match {cols} columns",
                tensor.cols
            ));
            continue;
        }
        let source = read_tensor_f32(&file, &index, info, name, &data_section)?;
        if source.len() != tensor_rows * cols {
            skipped.push(format!("{name}: source has the wrong element count"));
            continue;
        }
        // The full-precision output of this tensor over the captured rows.
        let reference = matvec_rows(&source, tensor_rows, cols, &tensor.values, tensor.rows);
        let denominator: f64 = reference
            .iter()
            .map(|v| f64::from(*v) * f64::from(*v))
            .sum();
        if denominator == 0.0 {
            skipped.push(format!("{name}: the reference output is all zeros"));
            continue;
        }

        let mut candidates = Vec::with_capacity(methods.len());
        for method in &methods {
            let mut candidate_source = source.clone();
            let (payload, _min_clip, _max_clip) = quantize_tensor(
                name,
                &mut candidate_source,
                tensor_rows,
                cols,
                method,
                None,
                None,
                None,
            )?;
            let decoded = decode_payload(&payload, method, tensor_rows, cols)?;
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
                    bytes: payload.len() as u64,
                    abs_mse: error / elements,
                    rel_mse: error / denominator,
                },
            ));
        }
        rows_out.push(Row {
            name: name.clone(),
            rows: tensor_rows,
            cols,
            candidates,
        });
        probed += 1;
    }

    if rows_out.is_empty() {
        return Err("probe: nothing captured matches a probeable tensor".into());
    }
    if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(
        &out,
        table_json(&model_path, &args, &method_names, &rows_out, &skipped, ran),
    )?;

    eprintln!(
        "probe: {probed}/{} tensors, at most {} rows each, {ran} tokens, {} skipped",
        targets.len(),
        args.rows,
        skipped.len()
    );
    for note in &skipped {
        eprintln!("probe: skipped {note}");
    }
    println!("{}", out.display());
    Ok(())
}

/// `W * X` for the captured rows, row-major `[rows, cols]` activations.
fn matvec_rows(w: &[f32], rows: usize, cols: usize, x: &[f32], n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n * rows];
    for r in 0..n {
        let row = &x[r * cols..(r + 1) * cols];
        for (i, slot) in out[r * rows..(r + 1) * rows].iter_mut().enumerate() {
            let weights = &w[i * cols..(i + 1) * cols];
            let mut acc = 0.0f32;
            for (a, b) in weights.iter().zip(row.iter()) {
                acc += a * b;
            }
            *slot = acc;
        }
    }
    out
}

/// Decodes a payload back to f32 with the same decoder the runtime uses.
fn decode_payload(
    payload: &[u8],
    method: &QuantMethod,
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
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
    let notes: Vec<String> = skipped
        .iter()
        .map(|note| format!("\"{}\"", json_escape(note)))
        .collect();
    out.push_str(&format!("  \"skipped\": [{}]\n", notes.join(", ")));
    out.push_str("}\n");
    out
}
