//! `mantle trace`, ported from Go's `cmd/mantle/trace.go`: one traced prompt
//! prefill written as Go's trace JSON, plus a per-tensor summary beside it.
//!
//! The JSON is written by hand rather than derived from `serde`, because the
//! gate is byte equality with Go's `encoding/json` and three of Go's choices
//! differ from serde's: field order is the Go struct's, `<`, `>` and `&` are
//! escaped as `\u003c`, `\u003e` and `\u0026`, and a float keeps Go's
//! shortest-round-trip spelling (`strconv.AppendFloat` with `-1` precision,
//! `f` unless the magnitude is below 1e-6 or at least 1e21).
//!
//! The per-layer input vectors of a Gemma 4 trace are the one part of Go's
//! output this port cannot produce: the forward pass does not capture them, so
//! they are omitted and the reason is printed instead of an empty array.

use std::fmt::{Display, LowerExp};
use std::path::{Path, PathBuf};

use clap::{ArgMatches, Args};
use mantle_engine::forward::Model as DenseModel;
use mantle_engine::loader::LoadOptions;
use mantle_engine::runner::Runner;
use mantle_engine::runtime::TraceSink;
use mantle_tokenizer::from_mcf::TokenizerPaths;

use crate::config;
use crate::inspect::{Exit, go_io_message, go_quote};
use crate::{BackendRequest, Engine, paths, prepare_model, render_prompt};

/// Arguments for `mantle trace`, mirroring the Go flag set.
#[derive(Args, Debug)]
pub struct TraceArgs {
    /// Path to the .mcf model
    #[arg(index = 1, value_name = "MODEL")]
    model_pos: Option<PathBuf>,

    /// Path to the .mcf model (same argument as the positional)
    #[arg(short = 'm', long = "model")]
    model: Option<PathBuf>,

    /// Path to directory containing .mcf models
    #[arg(long = "models-path", alias = "path", env = "MANTLE_MODELS_DIR")]
    models_path: Option<String>,

    /// Maximum context; 0 uses the model maximum
    #[arg(
        short = 'c',
        long = "max-context",
        visible_aliases = ["max-ctx", "ctx"],
        env = "MANTLE_MAX_CONTEXT",
        default_value_t = 4096
    )]
    max_context: usize,

    /// Execution backend; a trace runs on the CPU SIMD runtime
    #[arg(long = "backend", env = "MANTLE_BACKEND", default_value = "auto", value_parser = ["auto", "cpu", "cuda"])]
    backend: String,

    /// KV cache element type; f32 keeps the trace byte-identical to Go's
    #[arg(long = "cache-type", default_value = "f32", value_parser = ["f32", "f16", "q8"])]
    cache_type: String,

    /// Override the tokenizer.json path
    #[arg(long = "tokenizer-json")]
    tokenizer_json: Option<PathBuf>,

    /// Override the tokenizer_config.json path
    #[arg(long = "tokenizer-config")]
    tokenizer_config: Option<PathBuf>,

    /// Chat template override: template text or a path to a .jinja file
    #[arg(long = "chat-template")]
    chat_template: Option<String>,

    /// Prompt text to trace
    #[arg(index = 2, value_name = "PROMPT")]
    prompt_pos: Option<String>,

    /// Prompt text to trace (same argument as the positional)
    #[arg(long = "prompt")]
    prompt: Option<String>,

    /// Optional system prompt
    #[arg(long = "system")]
    system: Option<String>,

    /// Disable chat template rendering
    #[arg(long = "no-template")]
    no_template: bool,

    /// Output trace JSON path
    #[arg(long = "out", default_value = "traces/mantle-trace.json")]
    out: PathBuf,

    /// Optional summary JSON path; default is the trace path with
    /// `.summary.json` for its extension
    #[arg(long = "summary-out")]
    summary_out: Option<PathBuf>,
}

/// Entry point used by the binary.
pub fn run(mut args: TraceArgs, matches: &ArgMatches) -> Result<(), Box<dyn std::error::Error>> {
    let prompt = crate::either(
        "trace",
        args.prompt_pos.take(),
        args.prompt.take(),
        "prompt",
    )?
    .ok_or("trace: missing the prompt (positionally, or with --prompt)")?;
    let model = crate::either("trace", args.model_pos.take(), args.model.take(), "model")?
        .ok_or("trace: missing the model path (positionally, or with --model)")?;
    if prompt.trim().is_empty() {
        return Err(Exit("error: --prompt is required".into()).into());
    }
    // Go forces the CPU whenever `--backend` was not set on the command line or
    // in the environment: the trace reads a SIMD runtime's activations.
    let backend = if config::was_set(matches, "backend") {
        args.backend.clone()
    } else {
        "cpu".to_string()
    };

    let model_flag = model.to_string_lossy();
    let model = paths::resolve_model_path(Some(&model_flag), args.models_path.as_deref())
        .map_err(|err| Exit(format!("error: resolve model: {err}")))?;
    let shown = model.to_string_lossy().into_owned();
    let meta = std::fs::metadata(&model).map_err(|err| {
        Exit(format!(
            "error: stat model path {}: stat {shown}: {}",
            go_quote(&shown),
            go_io_message(&err)
        ))
    })?;
    if meta.is_dir() || !shown.to_lowercase().ends_with(".mcf") {
        return Err(Exit("error: mantle trace only supports .mcf files".into()).into());
    }

    eprintln!("loading MCF model path={shown}");
    let load_opts = LoadOptions {
        build_quant_cache: true,
        cache_q8: false,
        cache_type: crate::kv_dtype(&args.cache_type),
        ..LoadOptions::default()
    };
    let tokenizer_paths = TokenizerPaths {
        tokenizer_json: args.tokenizer_json.clone(),
        tokenizer_config: args.tokenizer_config.clone(),
    };
    let crate::Prepared {
        engine,
        tokenizer,
        tok_cfg,
        hf_cfg,
        arch,
        ..
    } = prepare_model(
        BackendRequest {
            model: &model,
            tokenizer_paths: &tokenizer_paths,
            backend: &backend,
            max_context: args.max_context,
            cpu_only: None,
        },
        &load_opts,
    )
    .map_err(|err| Exit(format!("error: load mcf model: {err}")))?;

    #[allow(clippy::infallible_destructuring_match)]
    let instance = match engine {
        Engine::Cpu(instance) => instance,
        #[cfg(feature = "cuda")]
        Engine::Cuda(_) => {
            return Err(Exit(format!(
                "error: trace requires CPU SIMD runtime, got {}",
                std::any::type_name::<mantle_cuda::DeviceModel>()
            ))
            .into());
        }
    };
    let mut runner = Runner::load(*instance)?;
    if runner.instance().gemma4_per_layer.is_some() {
        eprintln!(
            "trace: this model has per-layer inputs; per_layer_residual_outputs, \
             per_layer_inputs_raw and per_layer_inputs_projected are not captured, \
             so they are omitted"
        );
    }

    let Some(model) = runner.dense_mut() else {
        return Err(Exit(format!("error: trace does not support {arch}")).into());
    };
    let prompt_text = if args.no_template {
        prompt.clone()
    } else {
        render_prompt(
            args.system.as_deref(),
            &prompt,
            &tokenizer,
            &tok_cfg,
            &hf_cfg,
            &arch,
            args.chat_template.as_deref(),
            &mantle_engine::multimodal::MediaInput::default(),
            None,
            false,
        )?
        .text
    };
    let token_ids: Vec<u32> = tokenizer
        .encode(&prompt_text)
        .map_err(|err| Exit(format!("error: encode prompt: {err}")))?;
    let tokens: Vec<i32> = token_ids.iter().map(|&id| id as i32).collect();

    let mut trace =
        collect(model, &tokens).map_err(|err| Exit(format!("error: trace prompt: {err}")))?;
    trace.prompt = prompt.clone();
    trace.rendered_prompt = prompt_text;
    trace.tokens = token_ids
        .iter()
        .map(|&id| tokenizer.token_string(id).to_string())
        .collect();
    if let Ok(next) = tokenizer.decode(&[trace.next_token_id as u32]) {
        trace.next_token = next;
    }

    write_json(&args.out, |out| write_trace(out, &trace))
        .map_err(|err| Exit(format!("error: write trace: {err}")))?;
    let summary_path = args
        .summary_out
        .clone()
        .unwrap_or_else(|| derive_summary_path(&args.out));
    write_json(&summary_path, |out| write_summary(out, &shown, &trace))
        .map_err(|err| Exit(format!("error: write summary: {err}")))?;

    eprintln!(
        "trace saved trace_path={} summary_path={} prompt_tokens={} next_token_id={} next_token={}",
        args.out.display(),
        summary_path.display(),
        token_ids.len(),
        trace.next_token_id,
        trace.next_token
    );
    Ok(())
}

/// Go's `simd.PromptTrace`: the fields a trace JSON holds, in Go's order.
///
/// `inputs_embeds` is not stored: it is the embedding capture, which the sink
/// hands over as `hidden_states[0]`, so both come from the one vector.
#[derive(Default)]
struct PromptTrace {
    prompt: String,
    rendered_prompt: String,
    token_ids: Vec<i32>,
    tokens: Vec<String>,
    /// Index `state`, then token, then lane; `state` 0 is the embedding.
    hidden_states: Vec<Vec<Vec<f32>>>,
    attention_outputs: Vec<Vec<Vec<f32>>>,
    ffn_outputs: Vec<Vec<Vec<f32>>>,
    post_ffn_hidden_states: Vec<Vec<Vec<f32>>>,
    last_token_logits: Vec<f32>,
    next_token_id: i32,
    next_token: String,
}

/// One token's captures, laid out as Go's `tokenTrace`.
struct TokenCapture {
    /// Index `layer + 1`: `0` is the embedding output.
    hidden: Vec<Vec<f32>>,
    attention: Vec<Vec<f32>>,
    ffn: Vec<Vec<f32>>,
    post_ffn: Vec<Vec<f32>>,
}

impl TokenCapture {
    fn new(layers: usize) -> Self {
        Self {
            hidden: vec![Vec::new(); layers + 1],
            attention: vec![Vec::new(); layers],
            ffn: vec![Vec::new(); layers],
            post_ffn: vec![Vec::new(); layers],
        }
    }
}

impl TraceSink for TokenCapture {
    fn hidden_state(&mut self, layer: i32, values: &[f32]) {
        self.hidden[(layer + 1) as usize] = values.to_vec();
    }

    fn attention_output(&mut self, layer: usize, values: &[f32]) {
        self.attention[layer] = values.to_vec();
    }

    fn ffn_output(&mut self, layer: usize, values: &[f32]) {
        self.ffn[layer] = values.to_vec();
    }

    fn post_ffn_hidden(&mut self, layer: usize, values: &[f32]) {
        self.post_ffn[layer] = values.to_vec();
    }
}

/// Go's `Instance.TraceTokens`: reset, then one token at a time with the trace
/// sink attached, so every capture is of the per-token path.
fn collect(model: &mut DenseModel, tokens: &[i32]) -> Result<PromptTrace, String> {
    if tokens.is_empty() {
        return Err("no tokens to trace".into());
    }
    let layers = model.instance().layers.len();
    let mut hidden_states = vec![Vec::new(); layers + 1];
    let mut attention_outputs = vec![Vec::new(); layers];
    let mut ffn_outputs = vec![Vec::new(); layers];
    let mut post_ffn_hidden_states = vec![Vec::new(); layers];
    let mut trace = PromptTrace::default();

    model.reset();
    for (index, &token) in tokens.iter().enumerate() {
        let mut capture = TokenCapture::new(layers);
        let logits = model
            .forward_token_with_trace(token, &mut capture)
            .map_err(|err| format!("trace token {index}: {err}"))?;
        for (state, row) in capture.hidden.into_iter().enumerate() {
            hidden_states[state].push(row);
        }
        for (layer, row) in capture.attention.into_iter().enumerate() {
            attention_outputs[layer].push(row);
        }
        for (layer, row) in capture.ffn.into_iter().enumerate() {
            ffn_outputs[layer].push(row);
        }
        for (layer, row) in capture.post_ffn.into_iter().enumerate() {
            post_ffn_hidden_states[layer].push(row);
        }
        if index + 1 == tokens.len() {
            trace.next_token_id = argmax(&logits) as i32;
            trace.last_token_logits = logits;
        }
    }
    trace.token_ids = tokens.to_vec();
    trace.hidden_states = hidden_states;
    trace.attention_outputs = attention_outputs;
    trace.ffn_outputs = ffn_outputs;
    trace.post_ffn_hidden_states = post_ffn_hidden_states;
    Ok(trace)
}

/// Go's `argmaxHost`: the first index holding the largest value.
fn argmax(values: &[f32]) -> usize {
    let mut best = 0;
    for index in 1..values.len() {
        if values[index] > values[best] {
            best = index;
        }
    }
    best
}

/// One tensor's summary statistics, as Go's `tensorStats`.
struct TensorStats {
    shape: Vec<i64>,
    mean: f64,
    std: f64,
    min: f64,
    max: f64,
    l2: f64,
}

/// Go's `stats2D`: the rows flattened in order, summarised with a `[rows,
/// columns]` shape.
fn matrix_stats(rows: &[Vec<f32>]) -> TensorStats {
    let columns = rows.first().map_or(0, Vec::len);
    let values: Vec<f32> = rows.iter().flatten().copied().collect();
    flat_stats(&values, vec![rows.len() as i64, columns as i64])
}

/// Go's `stats1D`.
fn vector_stats(values: &[f32]) -> TensorStats {
    flat_stats(values, vec![values.len() as i64])
}

/// Go's `statsFlat`: three `float64` passes in Go's order, so the sums round
/// the same way.
fn flat_stats(values: &[f32], shape: Vec<i64>) -> TensorStats {
    let mut stats = TensorStats {
        shape,
        mean: 0.0,
        std: 0.0,
        min: 0.0,
        max: 0.0,
        l2: 0.0,
    };
    let Some((&first, _)) = values.split_first() else {
        return stats;
    };
    let count = values.len() as f64;
    let mut sum = 0.0f64;
    let mut min_v = f64::from(first);
    let mut max_v = min_v;
    for &value in values {
        let value = f64::from(value);
        sum += value;
        min_v = min_v.min(value);
        max_v = max_v.max(value);
    }
    let mean = sum / count;
    let mut sum_sq = 0.0f64;
    for &value in values {
        let delta = f64::from(value) - mean;
        sum_sq += delta * delta;
    }
    let mut l2 = 0.0f64;
    for &value in values {
        let value = f64::from(value);
        l2 += value * value;
    }
    stats.mean = mean;
    stats.std = (sum_sq / count).sqrt();
    stats.min = min_v;
    stats.max = max_v;
    stats.l2 = l2.sqrt();
    stats
}

/// Go's `writeJSON`: a two-space indented document and one trailing newline.
fn write_json(path: &Path, write: impl FnOnce(&mut Vec<u8>)) -> Result<(), String> {
    if path.as_os_str().is_empty() {
        return Err("empty output path".into());
    }
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|err| err.to_string())?;
    }
    let mut out = Vec::new();
    write(&mut out);
    out.push(b'\n');
    std::fs::write(path, out).map_err(|err| err.to_string())
}

/// Go's `deriveSummaryPath`: the trace's extension replaced by
/// `.summary.json`, or appended when the name has none.
fn derive_summary_path(trace_path: &Path) -> PathBuf {
    let text = trace_path.to_string_lossy();
    // Go's `filepath.Ext` stops at the last separator, so a dot in a directory
    // name is not an extension.
    let ext = text
        .char_indices()
        .rev()
        .take_while(|(_, c)| *c != std::path::MAIN_SEPARATOR)
        .find(|(_, c)| *c == '.')
        .map(|(index, _)| index);
    match ext {
        Some(index) => PathBuf::from(format!("{}.summary.json", &text[..index])),
        None => PathBuf::from(format!("{text}.summary.json")),
    }
}

/// The trace document, field for field Go's `json.MarshalIndent` output.
fn write_trace(out: &mut Vec<u8>, trace: &PromptTrace) {
    let mut object = Object::new(out, 0);
    if !trace.prompt.is_empty() {
        write_string(object.field("prompt"), &trace.prompt);
    }
    if !trace.rendered_prompt.is_empty() {
        write_string(object.field("rendered_prompt"), &trace.rendered_prompt);
    }
    write_int_array(object.field("token_ids"), &trace.token_ids, 1);
    if !trace.tokens.is_empty() {
        write_strings(object.field("tokens"), &trace.tokens, 1);
    }
    write_f32_matrix(object.field("inputs_embeds"), hidden_row(trace, 0), 1);
    write_array(
        object.field("hidden_states"),
        &trace.hidden_states,
        1,
        |o, rows, d| write_f32_matrix(o, rows, d),
    );
    if !trace.attention_outputs.is_empty() {
        write_array(
            object.field("attention_outputs"),
            &trace.attention_outputs,
            1,
            |o, rows, d| write_f32_matrix(o, rows, d),
        );
    }
    if !trace.ffn_outputs.is_empty() {
        write_array(
            object.field("ffn_outputs"),
            &trace.ffn_outputs,
            1,
            |o, rows, d| write_f32_matrix(o, rows, d),
        );
    }
    if !trace.post_ffn_hidden_states.is_empty() {
        write_array(
            object.field("post_ffn_hidden_states"),
            &trace.post_ffn_hidden_states,
            1,
            |o, rows, d| write_f32_matrix(o, rows, d),
        );
    }
    write_f32_vector(
        object.field("last_token_logits"),
        &trace.last_token_logits,
        1,
    );
    write_int(
        object.field("next_token_id"),
        i64::from(trace.next_token_id),
    );
    if !trace.next_token.is_empty() {
        write_string(object.field("next_token"), &trace.next_token);
    }
    object.finish();
}

/// A trace's `inputs_embeds`: the first hidden state, which is the embedding.
fn hidden_row(trace: &PromptTrace, state: usize) -> &[Vec<f32>] {
    trace.hidden_states.get(state).map_or(&[], Vec::as_slice)
}

/// The summary document, field for field Go's `json.MarshalIndent` output.
fn write_summary(out: &mut Vec<u8>, model_path: &str, trace: &PromptTrace) {
    let mut object = Object::new(out, 0);
    write_string(object.field("model_path"), model_path);
    write_string(object.field("prompt"), &trace.prompt);
    write_string(object.field("rendered_prompt"), &trace.rendered_prompt);
    write_int_array(object.field("token_ids"), &trace.token_ids, 1);
    write_strings(object.field("tokens"), &trace.tokens, 1);
    write_int(
        object.field("next_token_id"),
        i64::from(trace.next_token_id),
    );
    write_string(object.field("next_token"), &trace.next_token);
    write_stats(
        object.field("inputs_embeds"),
        &matrix_stats(hidden_row(trace, 0)),
        1,
    );
    write_stats_of(object.field("hidden_states"), &trace.hidden_states, 1);
    if !trace.attention_outputs.is_empty() {
        write_stats_of(
            object.field("attention_outputs"),
            &trace.attention_outputs,
            1,
        );
    }
    if !trace.ffn_outputs.is_empty() {
        write_stats_of(object.field("ffn_outputs"), &trace.ffn_outputs, 1);
    }
    if !trace.post_ffn_hidden_states.is_empty() {
        write_stats_of(
            object.field("post_ffn_hidden_states"),
            &trace.post_ffn_hidden_states,
            1,
        );
    }
    write_stats(
        object.field("last_token_logits"),
        &vector_stats(&trace.last_token_logits),
        1,
    );
    object.finish();
}

/// A list of per-layer statistics, Go's `[]tensorStats`.
fn write_stats_of(out: &mut Vec<u8>, layers: &[Vec<Vec<f32>>], depth: usize) {
    write_array(out, layers, depth, |o, rows, d| {
        write_stats(o, &matrix_stats(rows), d)
    });
}

/// One `tensorStats` object.
fn write_stats(out: &mut Vec<u8>, stats: &TensorStats, depth: usize) {
    let mut object = Object::new(out, depth);
    write_int_array(object.field("shape"), &stats.shape, depth + 1);
    write_f64(object.field("mean"), stats.mean);
    write_f64(object.field("std"), stats.std);
    write_f64(object.field("min"), stats.min);
    write_f64(object.field("max"), stats.max);
    write_f64(object.field("l2"), stats.l2);
    object.finish();
}

/// A JSON object as Go's `MarshalIndent` lays it out: one field per line, two
/// spaces per level, `{}` when it has no fields.
struct Object<'a> {
    out: &'a mut Vec<u8>,
    depth: usize,
    fields: usize,
}

impl<'a> Object<'a> {
    fn new(out: &'a mut Vec<u8>, depth: usize) -> Self {
        out.push(b'{');
        Self {
            out,
            depth,
            fields: 0,
        }
    }

    /// Start a field and hand back the buffer for its value.
    fn field(&mut self, name: &str) -> &mut Vec<u8> {
        if self.fields > 0 {
            self.out.push(b',');
        }
        self.out.push(b'\n');
        indent(self.out, self.depth + 1);
        write_string(self.out, name);
        self.out.extend_from_slice(b": ");
        self.fields += 1;
        self.out
    }

    fn finish(self) {
        if self.fields > 0 {
            self.out.push(b'\n');
            indent(self.out, self.depth);
        }
        self.out.push(b'}');
    }
}

fn indent(out: &mut Vec<u8>, depth: usize) {
    for _ in 0..depth {
        out.extend_from_slice(b"  ");
    }
}

/// A JSON array with one element per line: `[]` when empty, otherwise
/// `[\n  element,\n  element\n]` with the closing bracket at `depth`.
fn write_array<T>(
    out: &mut Vec<u8>,
    values: &[T],
    depth: usize,
    mut element: impl FnMut(&mut Vec<u8>, &T, usize),
) {
    if values.is_empty() {
        out.extend_from_slice(b"[]");
        return;
    }
    out.extend_from_slice(b"[\n");
    for (index, value) in values.iter().enumerate() {
        if index > 0 {
            out.extend_from_slice(b",\n");
        }
        indent(out, depth + 1);
        element(out, value, depth + 1);
    }
    out.push(b'\n');
    indent(out, depth);
    out.push(b']');
}

fn write_f32_vector(out: &mut Vec<u8>, values: &[f32], depth: usize) {
    write_array(out, values, depth, |o, value, _| write_f32(o, *value));
}

fn write_f32_matrix(out: &mut Vec<u8>, rows: &[Vec<f32>], depth: usize) {
    write_array(out, rows, depth, |o, row, d| write_f32_vector(o, row, d));
}

fn write_strings(out: &mut Vec<u8>, values: &[String], depth: usize) {
    write_array(out, values, depth, |o, value, _| write_string(o, value));
}

fn write_int_array<T: Copy + Into<i64>>(out: &mut Vec<u8>, values: &[T], depth: usize) {
    write_array(out, values, depth, |o, value, _| {
        write_int(o, (*value).into())
    });
}

fn write_int(out: &mut Vec<u8>, value: i64) {
    out.extend_from_slice(value.to_string().as_bytes());
}

fn write_f32(out: &mut Vec<u8>, value: f32) {
    out.extend_from_slice(go_float32(value).as_bytes());
}

fn write_f64(out: &mut Vec<u8>, value: f64) {
    out.extend_from_slice(go_float64(value).as_bytes());
}

/// Go's `encoding/json` spelling of a `float32` field.
fn go_float32(value: f32) -> String {
    let abs = value.abs();
    // Go compares the cutoffs as `float32`, so the nearest `float32` to 1e-6
    // and 1e21 is where the spelling changes.
    go_float(value, abs != 0.0 && (abs < 1e-6 || abs >= 1e21))
}

/// Go's `encoding/json` spelling of a `float64` field.
fn go_float64(value: f64) -> String {
    let abs = value.abs();
    go_float(value, abs != 0.0 && (abs < 1e-6 || abs >= 1e21))
}

/// Go's `strconv.AppendFloat` spelling: shortest round-trip digits, then `f`
/// or `e` form; `e` carries two exponent digits unless the exponent is
/// negative, where Go drops the leading zero (`1e-07` prints as `1e-7`).
///
/// Rust's own shortest spelling rounds an exact decimal tie upwards and Go's
/// Ryu rounds it to even, so the digit count comes from Rust's shortest form
/// and the digits from one correctly-rounded format at that length: an `f32`
/// of 1.39453125 is `1.3945312` here and `1.3945313` from `Display`.
fn go_float<T: Display + LowerExp>(value: T, exponent_form: bool) -> String {
    let shortest = format!("{value:e}");
    let places = shortest
        .split_once('e')
        .expect("LowerExp writes an exponent")
        .0
        .chars()
        .filter(char::is_ascii_digit)
        .count()
        - 1;
    let rounded = format!("{:.*e}", places, value);
    let (mantissa, exponent) = rounded
        .split_once('e')
        .expect("LowerExp writes an exponent");
    let exponent: i32 = exponent
        .parse()
        .expect("LowerExp writes an integer exponent");
    let (negative, mantissa) = match mantissa.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, mantissa),
    };
    let digits: Vec<char> = mantissa.chars().filter(char::is_ascii_digit).collect();

    let mut out = String::new();
    if negative {
        out.push('-');
    }
    if exponent_form {
        out.push(digits[0]);
        if digits.len() > 1 {
            out.push('.');
            out.extend(&digits[1..]);
        }
        if exponent < 0 {
            out.push_str(&format!("e{exponent}"));
        } else {
            out.push_str(&format!("e+{exponent:02}"));
        }
        return out;
    }
    // `f` form: `exponent + 1` digits sit before the decimal point.
    let point = exponent + 1;
    if point <= 0 {
        out.push_str("0.");
        for _ in 0..-point {
            out.push('0');
        }
        out.extend(&digits);
    } else if point as usize >= digits.len() {
        out.extend(&digits);
        for _ in 0..point as usize - digits.len() {
            out.push('0');
        }
    } else {
        out.extend(&digits[..point as usize]);
        out.push('.');
        out.extend(&digits[point as usize..]);
    }
    out
}

/// A JSON string as Go's encoder writes it, HTML escaping included.
fn write_string(out: &mut Vec<u8>, text: &str) {
    out.push(b'"');
    for c in text.chars() {
        match c {
            '"' => out.extend_from_slice(b"\\\""),
            '\\' => out.extend_from_slice(b"\\\\"),
            '\n' => out.extend_from_slice(b"\\n"),
            '\r' => out.extend_from_slice(b"\\r"),
            '\t' => out.extend_from_slice(b"\\t"),
            '<' => out.extend_from_slice(b"\\u003c"),
            '>' => out.extend_from_slice(b"\\u003e"),
            '&' => out.extend_from_slice(b"\\u0026"),
            '\u{2028}' => out.extend_from_slice(b"\\u2028"),
            '\u{2029}' => out.extend_from_slice(b"\\u2029"),
            c if (c as u32) < 0x20 => {
                out.extend_from_slice(format!("\\u{:04x}", c as u32).as_bytes());
            }
            c => {
                let mut buf = [0u8; 4];
                out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
            }
        }
    }
    out.push(b'"');
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One layer, two tokens, two lanes, with a value in each of the three
    /// float spellings the writer has to get right.
    fn small_trace() -> PromptTrace {
        PromptTrace {
            prompt: "<hi & bye>".to_string(),
            rendered_prompt: "a\u{2028}b\tc".to_string(),
            token_ids: vec![1, 2],
            tokens: vec!["<t>".to_string(), "Ċ".to_string()],
            hidden_states: vec![
                vec![vec![0.5, 1e-7], vec![0.0, 2.0]],
                vec![vec![3.5, -0.25], vec![4.0, 5.0]],
            ],
            attention_outputs: vec![vec![vec![1.5, 2.5], vec![3.5, 4.5]]],
            ffn_outputs: vec![vec![vec![5.5, 6.5], vec![7.5, 8.5]]],
            post_ffn_hidden_states: vec![vec![vec![9.5, 10.5], vec![11.5, 12.5]]],
            last_token_logits: vec![0.25, -1e21],
            next_token_id: 2,
            next_token: "<|end|>".to_string(),
        }
    }

    /// The byte contract with Go: struct order, two-space indent, HTML
    /// escaping and Go's float spelling, so the gate survives the Go binary.
    #[test]
    fn trace_json_matches_go_field_order_and_escaping() {
        let mut out = Vec::new();
        write_trace(&mut out, &small_trace());
        let want = r#"{
  "prompt": "\u003chi \u0026 bye\u003e",
  "rendered_prompt": "a\u2028b\tc",
  "token_ids": [
    1,
    2
  ],
  "tokens": [
    "\u003ct\u003e",
    "Ċ"
  ],
  "inputs_embeds": [
    [
      0.5,
      1e-7
    ],
    [
      0,
      2
    ]
  ],
  "hidden_states": [
    [
      [
        0.5,
        1e-7
      ],
      [
        0,
        2
      ]
    ],
    [
      [
        3.5,
        -0.25
      ],
      [
        4,
        5
      ]
    ]
  ],
  "attention_outputs": [
    [
      [
        1.5,
        2.5
      ],
      [
        3.5,
        4.5
      ]
    ]
  ],
  "ffn_outputs": [
    [
      [
        5.5,
        6.5
      ],
      [
        7.5,
        8.5
      ]
    ]
  ],
  "post_ffn_hidden_states": [
    [
      [
        9.5,
        10.5
      ],
      [
        11.5,
        12.5
      ]
    ]
  ],
  "last_token_logits": [
    0.25,
    -1e+21
  ],
  "next_token_id": 2,
  "next_token": "\u003c|end|\u003e"
}"#;
        assert_eq!(String::from_utf8(out).expect("utf-8"), want);
    }

    /// The summary keeps Go's order, its `omitempty` set, and the statistics
    /// of the same tensor repeated.
    #[test]
    fn summary_json_matches_go_shape_order_and_omitempty() {
        let mut trace = small_trace();
        trace.attention_outputs.clear();
        trace.ffn_outputs.clear();
        trace.post_ffn_hidden_states.clear();
        let mut out = Vec::new();
        write_summary(&mut out, "m.mcf", &trace);
        let want = r#"{
  "model_path": "m.mcf",
  "prompt": "\u003chi \u0026 bye\u003e",
  "rendered_prompt": "a\u2028b\tc",
  "token_ids": [
    1,
    2
  ],
  "tokens": [
    "\u003ct\u003e",
    "Ċ"
  ],
  "next_token_id": 2,
  "next_token": "\u003c|end|\u003e",
  "inputs_embeds": {
    "shape": [
      2,
      2
    ],
    "mean": 0.6250000250000003,
    "std": 0.8196797964754295,
    "min": 0,
    "max": 2,
    "l2": 2.0615528128088325
  },
  "hidden_states": [
    {
      "shape": [
        2,
        2
      ],
      "mean": 0.6250000250000003,
      "std": 0.8196797964754295,
      "min": 0,
      "max": 2,
      "l2": 2.0615528128088325
    },
    {
      "shape": [
        2,
        2
      ],
      "mean": 3.0625,
      "std": 1.9872641369480808,
      "min": -0.25,
      "max": 5,
      "l2": 7.301540933255117
    }
  ],
  "last_token_logits": {
    "shape": [
      2
    ],
    "mean": -500000010020438700000,
    "std": 500000010020438700000,
    "min": -1.0000000200408773e+21,
    "max": 0.25,
    "l2": 1.0000000200408773e+21
  }
}"#;
        assert_eq!(String::from_utf8(out).expect("utf-8"), want);
    }

    /// Go's cutoffs are compared as `float32` for an `f32` field, so the
    /// nearest `f32` to 1e-6 stays positional while anything smaller does not.
    /// The tie cases are only ties when the literal is the exact binary value,
    /// which is why the lint that would shorten them is off here.
    #[test]
    #[allow(clippy::excessive_precision)]
    fn floats_spell_the_way_go_spells_them() {
        assert_eq!(go_float32(0.0), "0");
        assert_eq!(go_float32(-0.0), "-0");
        assert_eq!(go_float32(0.1), "0.1");
        assert_eq!(go_float32(-0.11172485), "-0.11172485");
        assert_eq!(go_float32(1.5e20), "150000000000000000000");
        assert_eq!(go_float32(3.3155084e-7), "3.3155084e-7");
        assert_eq!(go_float32(1e21), "1e+21");
        assert_eq!(
            go_float64(0.000021245537532700433),
            "0.000021245537532700433"
        );
        assert_eq!(go_float64(-212.56137084960938), "-212.56137084960938");
        // An exact decimal tie: Rust's `Display` says 1.3945313 and
        // 202.97402954101563, Go says the even neighbour, which is where the
        // bytes have to agree.
        assert_eq!(go_float32(1.39453125), "1.3945312");
        assert_eq!(go_float64(202.974029541015625), "202.97402954101562");
        assert_eq!(go_float64(1e-7), "1e-7");
        assert_eq!(go_float64(2.5e-10), "2.5e-10");
        assert_eq!(go_float64(1e22), "1e+22");
    }

    /// Go's `filepath.Ext` stops at the last separator, so only a dot in the
    /// file name is an extension.
    #[test]
    fn the_summary_path_is_the_trace_path_with_its_extension_replaced() {
        assert_eq!(
            derive_summary_path(Path::new("traces/mantle-trace.json")),
            PathBuf::from("traces/mantle-trace.summary.json")
        );
        assert_eq!(
            derive_summary_path(Path::new("trace")),
            PathBuf::from("trace.summary.json")
        );
        assert_eq!(
            derive_summary_path(Path::new("/a.d/trace")),
            PathBuf::from("/a.d/trace.summary.json")
        );
        assert_eq!(
            derive_summary_path(Path::new("/a/.json")),
            PathBuf::from("/a/.summary.json")
        );
    }
}
