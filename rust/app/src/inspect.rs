//! `mantle inspect`: read-only view of an MCF container.
//!
//! Port of `cmd/mantle/inspect.go`. Output is byte-identical to the Go binary,
//! including its quirks: the strict `tokenizer.json` summary parse that drops
//! every field on a single type mismatch, the section-relative tensor dump
//! offset, and the `%g`/`%q` formatting rules. Everything goes to stdout in one
//! write; diagnostics use Go's `error: ...` text on stderr with exit status 1.

use std::collections::BTreeMap;
use std::fmt;
use std::io::Write;
use std::path::PathBuf;

use clap::Args;
use mantle_tokenizer::TokenizerConfig;
use mcf::{DType, File, QuantInfo, QuantRecord, SectionType, TensorIndex, gq_name};
use serde_json::{Map, Value};

#[derive(Args, Debug)]
pub struct InspectArgs {
    /// Path to the .mcf model
    #[arg(index = 1, value_name = "MODEL")]
    pub model_pos: Option<PathBuf>,

    /// Path to the .mcf model (same argument as the positional)
    #[arg(short = 'm', long = "model")]
    pub model: Option<PathBuf>,

    /// Show all sections and raw resources
    #[arg(long)]
    pub all: bool,

    /// Show the section directory
    #[arg(long)]
    pub sections: bool,

    /// List the tensor index
    #[arg(long)]
    pub tensors: bool,

    /// Show quantization info in the tensor listing
    #[arg(long)]
    pub quant: bool,

    /// Show the tokenizer summary
    #[arg(long)]
    pub tokenizer: bool,

    /// Print the embedded chat template
    #[arg(long = "chat-template")]
    pub chat_template: bool,

    /// List vocab entries
    #[arg(long)]
    pub vocab: bool,

    /// Limit the tensor listing; 0 means no limit
    #[arg(
        long = "tensors-limit",
        default_value_t = 50,
        allow_negative_numbers = true
    )]
    pub tensors_limit: i64,

    /// Limit the vocab listing; 0 means no limit
    #[arg(
        long = "vocab-limit",
        default_value_t = 50,
        allow_negative_numbers = true
    )]
    pub vocab_limit: i64,

    /// Only list tensors whose name contains this substring
    #[arg(long = "tensor-filter", default_value = "")]
    pub tensor_filter: String,

    /// Print raw tokenizer.json
    #[arg(long = "tokenizer-json")]
    pub show_tokenizer_json: bool,

    /// Print raw tokenizer_config.json
    #[arg(long = "tokenizer-config")]
    pub show_tokenizer_config: bool,

    /// Print raw config.json
    #[arg(long = "hf-config")]
    pub show_hf_config: bool,

    /// Print raw generation_config.json
    #[arg(long = "generation-config")]
    pub show_generation_config: bool,

    /// Print raw vocab.json
    #[arg(long = "vocab-json")]
    pub show_vocab_json: bool,

    /// Print raw merges.txt
    #[arg(long = "merges")]
    pub show_merges: bool,

    /// Print raw modelinfo
    #[arg(long = "modelinfo")]
    pub show_modelinfo: bool,

    /// Print tensor data section bounds
    #[arg(long = "tensor-data")]
    pub show_tensor_data: bool,

    /// Dump raw tensor data (hex/u16)
    #[arg(long = "dump-tensor")]
    pub dump_tensor: Option<String>,
}

/// A diagnostic that is already in its final stderr form (`error: ...`).
#[derive(Debug)]
pub struct Exit(pub(crate) String);

impl fmt::Display for Exit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Exit {}

/// Output buffer; the whole report is written to stdout once at the end.
#[derive(Default)]
struct Out(Vec<u8>);

impl Out {
    fn text(&mut self, s: &str) {
        self.0.extend_from_slice(s.as_bytes());
    }

    fn line(&mut self, s: &str) {
        self.text(s);
        self.0.push(b'\n');
    }

    fn raw_line(&mut self, bytes: &[u8]) {
        self.0.extend_from_slice(bytes);
        self.0.push(b'\n');
    }

    fn section(&mut self, title: &str) {
        let rule = "-".repeat(title.len() + 8);
        self.text(&format!("\n{rule}\n--- {title} ---\n{rule}\n"));
    }

    fn row(&mut self, label: &str, value: &str) {
        if value.is_empty() {
            return;
        }
        self.line(&format!("{:<24} {value}", format!("{label}:")));
    }

    fn row_int(&mut self, label: &str, v: i64) {
        if v != 0 {
            self.row(label, &v.to_string());
        }
    }

    fn row_float(&mut self, label: &str, v: f64) {
        if v != 0.0 {
            self.row(label, &fmt_g64(v));
        }
    }
}

pub fn run(mut args: InspectArgs) -> Result<(), Box<dyn std::error::Error>> {
    let mut opts = Opts::from(&args);
    if args.all {
        opts.sections = true;
        opts.tensors = true;
        opts.quant = true;
        opts.tokenizer = true;
        opts.chat = true;
        opts.vocab = true;
        opts.tokenizer_json = true;
        opts.tokenizer_config = true;
        opts.hf_config = true;
        opts.generation_config = true;
        opts.vocab_json = true;
        opts.merges = true;
        opts.modelinfo = true;
        opts.tensor_data = true;
        if opts.tensor_limit == 50 {
            opts.tensor_limit = 0;
        }
        if opts.vocab_limit == 50 {
            opts.vocab_limit = 0;
        }
    }

    let model = crate::either("inspect", args.model_pos.take(), args.model.take(), "model")
        .map_err(Exit)?
        .ok_or_else(|| {
            Exit("error: inspect: missing the model path (positionally, or with --model)".into())
        })?;
    let model = model.as_path();
    let shown = model.to_string_lossy();
    let meta = std::fs::metadata(model).map_err(|err| {
        Exit(format!(
            "error: stat model path {}: stat {shown}: {}",
            go_quote(&shown),
            go_io_message(&err)
        ))
    })?;
    if meta.is_dir() || !shown.to_lowercase().ends_with(".mcf") {
        return Err(Exit("error: mantle inspect only supports .mcf files".into()).into());
    }
    let file = File::map(model)
        .map_err(|err| Exit(format!("error: open mcf: {}", go_mcf_message(&err))))?;

    let mut out = Out::default();
    out.line(&format!("MCF Inspect: {shown}"));
    let base = model
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| shown.to_string());
    out.line(&format!("File: {base} ({})", format_bytes(meta.len())));
    print_header(&mut out, &file);

    // A missing or unreadable section reads as empty, like Go's nil slice.
    let data = |ty: SectionType| -> &[u8] {
        file.section(ty)
            .and_then(|s| file.section_data(s).ok())
            .unwrap_or(&[])
    };
    let cfg_bytes = data(SectionType::HF_CONFIG_JSON);
    let gen_bytes = data(SectionType::HF_GENERATION_CONFIG_JSON);
    let tok_json = data(SectionType::TOKENIZER_JSON);
    let tok_cfg = data(SectionType::TOKENIZER_CONFIG_JSON);
    let vocab_json = data(SectionType::VOCAB_JSON);
    let merges_txt = data(SectionType::MERGES_TXT);
    let model_info = data(SectionType::MODEL_INFO);
    let index_bytes = data(SectionType::TENSOR_INDEX);
    let quant_bytes = data(SectionType::QUANT_INFO);

    print_parameters(&mut out, &parse_hf_config(cfg_bytes));
    let tok = parse_tokenizer_summary(tok_json, tok_cfg);
    print_tokenizer_block(&mut out, "Tokenizer Summary", &tok, true);
    print_tensor_summary(&mut out, index_bytes, quant_bytes);

    if opts.sections {
        out.section("Sections");
        for s in file.sections() {
            out.line(&format!(
                "{:<28} v{:<2} off={:<10} size={}",
                section_type_name(s.ty),
                s.version,
                s.offset,
                format_bytes(s.size)
            ));
        }
    }
    if opts.tensors {
        print_tensor_index(
            &mut out,
            index_bytes,
            quant_bytes,
            &args.tensor_filter,
            opts.tensor_limit,
            opts.quant,
        );
    }
    if opts.tokenizer {
        print_tokenizer_block(&mut out, "Tokenizer Details", &tok, false);
    }
    if opts.chat {
        out.section("Chat Template");
        if tok.chat_template.trim().is_empty() {
            out.line("(none)");
        } else {
            out.line(&tok.chat_template);
        }
    }
    if opts.vocab {
        print_vocab(&mut out, tok_json, vocab_json, opts.vocab_limit);
    }

    let raws: [(bool, &str, &[u8]); 7] = [
        (opts.hf_config, "HF Config (config.json)", cfg_bytes),
        (
            opts.generation_config,
            "Generation Config (generation_config.json)",
            gen_bytes,
        ),
        (
            opts.tokenizer_json,
            "Tokenizer JSON (tokenizer.json)",
            tok_json,
        ),
        (
            opts.tokenizer_config,
            "Tokenizer Config (tokenizer_config.json)",
            tok_cfg,
        ),
        (opts.vocab_json, "Vocab JSON (vocab.json)", vocab_json),
        (opts.merges, "Merges (merges.txt)", merges_txt),
        (opts.modelinfo, "Model Info", model_info),
    ];
    for (wanted, title, bytes) in raws {
        if wanted {
            out.section(title);
            if bytes.is_empty() {
                out.line("(missing)");
            } else {
                out.raw_line(bytes);
            }
        }
    }
    if opts.tensor_data
        && let Some(s) = file.section(SectionType::TENSOR_DATA)
    {
        out.section("Tensor Data");
        out.line(&format!("off={} size={}", s.offset, format_bytes(s.size)));
    }
    if let Some(name) = &args.dump_tensor {
        print_tensor_dump(&mut out, name, index_bytes, data(SectionType::TENSOR_DATA));
    }

    let mut stdout = std::io::stdout().lock();
    stdout.write_all(&out.0)?;
    stdout.flush()?;
    Ok(())
}

/// Flag state after `--all` expansion.
struct Opts {
    sections: bool,
    tensors: bool,
    quant: bool,
    tokenizer: bool,
    chat: bool,
    vocab: bool,
    tokenizer_json: bool,
    tokenizer_config: bool,
    hf_config: bool,
    generation_config: bool,
    vocab_json: bool,
    merges: bool,
    modelinfo: bool,
    tensor_data: bool,
    tensor_limit: i64,
    vocab_limit: i64,
}

impl From<&InspectArgs> for Opts {
    fn from(a: &InspectArgs) -> Self {
        Self {
            sections: a.sections,
            tensors: a.tensors,
            quant: a.quant,
            tokenizer: a.tokenizer,
            chat: a.chat_template,
            vocab: a.vocab,
            tokenizer_json: a.show_tokenizer_json,
            tokenizer_config: a.show_tokenizer_config,
            hf_config: a.show_hf_config,
            generation_config: a.show_generation_config,
            vocab_json: a.show_vocab_json,
            merges: a.show_merges,
            modelinfo: a.show_modelinfo,
            tensor_data: a.show_tensor_data,
            tensor_limit: a.tensors_limit,
            vocab_limit: a.vocab_limit,
        }
    }
}

// ---------------------------------------------------------------------------
// HF config summary

#[derive(Default)]
pub(crate) struct HfConfigSummary {
    pub(crate) model_type: String,
    pub(crate) text_model_type: String,
    pub(crate) architectures: Vec<String>,
    pub(crate) hidden_size: i64,
    pub(crate) intermediate: i64,
    pub(crate) num_layers: i64,
    pub(crate) head_count: i64,
    pub(crate) head_dim: i64,
    pub(crate) kv_heads: i64,
    pub(crate) max_position: i64,
    pub(crate) vocab_size: i64,
    pub(crate) rms_norm_eps: f64,
    pub(crate) rope_theta: f64,
    pub(crate) rope_type: String,
    pub(crate) rope_factor: f64,
    pub(crate) rope_orig_ctx: i64,
    pub(crate) rope_low: f64,
    pub(crate) rope_high: f64,
    pub(crate) rope_attn: f64,
}

fn any_string(v: Option<&Value>) -> String {
    v.and_then(Value::as_str).unwrap_or_default().to_owned()
}

/// JSON numbers are float64 in Go; `int(float64)` truncates toward zero.
fn any_int(v: Option<&Value>) -> i64 {
    v.and_then(Value::as_f64).map_or(0, |f| f as i64)
}

fn any_float(v: Option<&Value>) -> f64 {
    v.and_then(Value::as_f64).unwrap_or(0.0)
}

pub(crate) fn parse_hf_config(raw: &[u8]) -> HfConfigSummary {
    if raw.is_empty() {
        return HfConfigSummary::default();
    }
    let Ok(Value::Object(root)) = serde_json::from_slice::<Value>(raw) else {
        return HfConfigSummary::default();
    };
    let text_cfg = root.get("text_config").and_then(Value::as_object);
    // A key present in the root wins even when its value is null.
    let get = |key: &str| -> Option<&Value> {
        match root.get(key) {
            Some(v) => Some(v),
            None => text_cfg.and_then(|t| t.get(key)),
        }
    };
    let architectures = root
        .get("architectures")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(|item| item.as_str().map(str::to_owned))
                .collect()
        })
        .unwrap_or_default();

    let mut s = HfConfigSummary {
        model_type: any_string(root.get("model_type")),
        text_model_type: any_string(text_cfg.and_then(|t| t.get("model_type"))),
        architectures,
        hidden_size: any_int(get("hidden_size")),
        intermediate: any_int(get("intermediate_size")),
        num_layers: any_int(get("num_hidden_layers")),
        head_count: any_int(get("num_attention_heads")),
        head_dim: any_int(get("head_dim")),
        kv_heads: any_int(get("num_key_value_heads")),
        max_position: any_int(get("max_position_embeddings")),
        vocab_size: any_int(get("vocab_size")),
        rms_norm_eps: any_float(get("rms_norm_eps")),
        rope_theta: any_float(get("rope_theta")),
        ..HfConfigSummary::default()
    };

    if s.hidden_size == 0 {
        s.hidden_size = any_int(get("n_embd"));
    }
    if s.num_layers == 0 {
        s.num_layers = any_int(get("n_layer"));
    }
    if s.head_count == 0 {
        s.head_count = any_int(get("n_head"));
    }
    if s.max_position == 0 {
        s.max_position = any_int(get("n_ctx"));
        if s.max_position == 0 {
            s.max_position = any_int(get("n_positions"));
        }
    }
    if s.kv_heads == 0 {
        s.kv_heads = s.head_count;
    }

    let rope_params = get("rope_parameters").and_then(Value::as_object);
    if s.rope_theta == 0.0
        && let Some(rp) = rope_params
    {
        s.rope_theta = any_float(rp.get("rope_theta"));
    }
    if let Some(rs) = get("rope_scaling").and_then(Value::as_object) {
        apply_rope_scaling(&mut s, rs);
    }
    if let Some(rp) = rope_params {
        apply_rope_scaling(&mut s, rp);
    }
    s
}

fn apply_rope_scaling(s: &mut HfConfigSummary, m: &Map<String, Value>) {
    if s.rope_type.is_empty() {
        s.rope_type = any_string(m.get("rope_type"));
        if s.rope_type.is_empty() {
            s.rope_type = any_string(m.get("type"));
        }
    }
    if s.rope_factor == 0.0 {
        s.rope_factor = any_float(m.get("factor"));
    }
    if s.rope_orig_ctx == 0 {
        s.rope_orig_ctx = any_int(m.get("original_max_position_embeddings"));
    }
    if s.rope_low == 0.0 {
        s.rope_low = any_float(m.get("low_freq_factor"));
    }
    if s.rope_high == 0.0 {
        s.rope_high = any_float(m.get("high_freq_factor"));
    }
    if s.rope_attn == 0.0 {
        s.rope_attn = any_float(m.get("attention_factor"));
    }
}

fn print_parameters(out: &mut Out, cfg: &HfConfigSummary) {
    out.section("Parameters");
    out.row("model_type", &cfg.model_type);
    if !cfg.text_model_type.is_empty() && cfg.text_model_type != cfg.model_type {
        out.row("text_model_type", &cfg.text_model_type);
    }
    if !cfg.architectures.is_empty() {
        out.row("architectures", &cfg.architectures.join(", "));
    }
    out.row_int("hidden_size", cfg.hidden_size);
    out.row_int("intermediate_size", cfg.intermediate);
    out.row_int("num_layers", cfg.num_layers);
    out.row_int("num_attention_heads", cfg.head_count);
    out.row_int("num_key_value_heads", cfg.kv_heads);
    out.row_int("head_dim", cfg.head_dim);
    out.row_int("vocab_size", cfg.vocab_size);
    out.row_int("max_position_embeddings", cfg.max_position);
    out.row_float("rms_norm_eps", cfg.rms_norm_eps);
    out.row_float("rope_theta", cfg.rope_theta);
    if !cfg.rope_type.is_empty() || cfg.rope_factor != 0.0 || cfg.rope_orig_ctx != 0 {
        let or_one = |v: f64| if v == 0.0 { 1.0 } else { v };
        out.row(
            "rope",
            &format!(
                "type={} factor={} orig_ctx={} low={} high={} attn={}",
                cfg.rope_type,
                fmt_g64(cfg.rope_factor),
                cfg.rope_orig_ctx,
                fmt_g64(or_one(cfg.rope_low)),
                fmt_g64(or_one(cfg.rope_high)),
                fmt_g64(or_one(cfg.rope_attn)),
            ),
        );
    }
}

// ---------------------------------------------------------------------------
// Tokenizer summary

struct TokenizerSummary {
    tokenizer_type: String,
    vocab_size: i64,
    merge_count: i64,
    added_tokens: i64,
    special_tokens: i64,
    add_bos: bool,
    add_eos: bool,
    bos: String,
    eos: String,
    unk: String,
    pad: String,
    bos_id: i64,
    eos_id: i64,
    unk_id: i64,
    pad_id: i64,
    chat_template: String,
}

/// Fields Go reads from `tokenizer.json` into its typed struct.
struct TokJsonCounts {
    tokenizer_type: String,
    vocab: BTreeMap<String, i64>,
    merges: usize,
    added: usize,
    special: usize,
}

/// Go decodes into a typed struct and the caller discards everything on any
/// error, so one type mismatch anywhere yields `None`.
fn parse_tokenizer_json_strict(raw: &[u8]) -> Option<TokJsonCounts> {
    let root = serde_json::from_slice::<Value>(raw).ok()?;
    let mut out = TokJsonCounts {
        tokenizer_type: String::new(),
        vocab: BTreeMap::new(),
        merges: 0,
        added: 0,
        special: 0,
    };
    let root = match root {
        Value::Null => return Some(out),
        Value::Object(map) => map,
        _ => return None,
    };
    match root.get("model") {
        None | Some(Value::Null) => {}
        Some(Value::Object(model)) => {
            match model.get("type") {
                None | Some(Value::Null) => {}
                Some(Value::String(t)) => out.tokenizer_type = t.clone(),
                Some(_) => return None,
            }
            match model.get("vocab") {
                None | Some(Value::Null) => {}
                Some(Value::Object(vocab)) => {
                    for (tok, id) in vocab {
                        out.vocab.insert(tok.clone(), id.as_i64()?);
                    }
                }
                Some(_) => return None,
            }
            match model.get("merges") {
                None | Some(Value::Null) => {}
                Some(Value::Array(merges)) => {
                    if !merges
                        .iter()
                        .all(|m| matches!(m, Value::String(_) | Value::Null))
                    {
                        return None;
                    }
                    out.merges = merges.len();
                }
                Some(_) => return None,
            }
        }
        Some(_) => return None,
    }
    match root.get("added_tokens") {
        None | Some(Value::Null) => {}
        Some(Value::Array(items)) => {
            out.added = items.len();
            for item in items {
                let obj = match item {
                    Value::Null => continue,
                    Value::Object(obj) => obj,
                    _ => return None,
                };
                if !matches!(obj.get("id"), None | Some(Value::Null))
                    && obj["id"].as_i64().is_none()
                {
                    return None;
                }
                if !matches!(
                    obj.get("content"),
                    None | Some(Value::Null) | Some(Value::String(_))
                ) {
                    return None;
                }
                match obj.get("special") {
                    None | Some(Value::Null) | Some(Value::Bool(false)) => {}
                    Some(Value::Bool(true)) => out.special += 1,
                    Some(_) => return None,
                }
            }
        }
        Some(_) => return None,
    }
    Some(out)
}

/// Go's typed decode keeps every field that matches and skips the rest.
fn lenient_string(m: &Map<String, Value>, key: &str) -> String {
    m.get(key)
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned()
}

fn lenient_int(m: &Map<String, Value>, key: &str) -> i64 {
    m.get(key).and_then(Value::as_i64).unwrap_or(-1)
}

fn parse_tokenizer_summary(tok_json: &[u8], tok_cfg: &[u8]) -> TokenizerSummary {
    let mut out = TokenizerSummary {
        tokenizer_type: String::new(),
        vocab_size: 0,
        merge_count: 0,
        added_tokens: 0,
        special_tokens: 0,
        add_bos: false,
        add_eos: false,
        bos: String::new(),
        eos: String::new(),
        unk: String::new(),
        pad: String::new(),
        bos_id: 0,
        eos_id: 0,
        unk_id: 0,
        pad_id: 0,
        chat_template: String::new(),
    };
    if tok_json.is_empty() {
        return out;
    }
    if let Some(tj) = parse_tokenizer_json_strict(tok_json) {
        out.tokenizer_type = tj.tokenizer_type;
        out.vocab_size = tj.vocab.len() as i64;
        out.merge_count = tj.merges as i64;
        out.added_tokens = tj.added as i64;
        out.special_tokens = tj.special as i64;
    }

    if !tok_cfg.is_empty() {
        let cfg = match serde_json::from_slice::<Value>(tok_cfg) {
            Ok(Value::Object(map)) => map,
            _ => Map::new(),
        };
        out.chat_template = lenient_string(&cfg, "chat_template");
        out.add_bos = cfg
            .get("add_bos_token")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        out.add_eos = cfg
            .get("add_eos_token")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        out.bos = lenient_string(&cfg, "bos_token");
        out.eos = lenient_string(&cfg, "eos_token");
        out.unk = lenient_string(&cfg, "unk_token");
        out.pad = lenient_string(&cfg, "pad_token");
        out.bos_id = lenient_int(&cfg, "bos_token_id");
        out.eos_id = lenient_int(&cfg, "eos_token_id");
        out.unk_id = lenient_int(&cfg, "unk_token_id");
        out.pad_id = lenient_int(&cfg, "pad_token_id");
    }

    if let Ok(parsed) = TokenizerConfig::from_slices(tok_json, tok_cfg) {
        let id = |v: Option<u32>| v.map_or(-1, i64::from);
        out.add_bos = parsed.add_bos;
        out.add_eos = parsed.add_eos;
        out.bos_id = id(parsed.bos_token_id);
        out.eos_id = id(parsed.eos_token_id);
        out.pad_id = id(parsed.pad_token_id);
        out.unk_id = id(parsed.unk_token_id);
        if out.chat_template.is_empty() {
            out.chat_template = parsed.chat_template;
        }
    }
    out
}

fn format_token_info(tok: &str, id: i64) -> String {
    match (tok.is_empty(), id < 0) {
        (true, true) => "-".to_owned(),
        (true, false) => format!("id={id}"),
        (false, true) => go_quote(tok),
        (false, false) => format!("{} (id={id})", go_quote(tok)),
    }
}

fn print_tokenizer_block(out: &mut Out, title: &str, s: &TokenizerSummary, with_template: bool) {
    out.section(title);
    out.row("tokenizer_type", &s.tokenizer_type);
    out.row_int("vocab_size", s.vocab_size);
    out.row_int("merges", s.merge_count);
    out.row_int("added_tokens", s.added_tokens);
    out.row_int("special_tokens", s.special_tokens);
    out.row("add_bos", &s.add_bos.to_string());
    out.row("add_eos", &s.add_eos.to_string());
    out.row("bos", &format_token_info(&s.bos, s.bos_id));
    out.row("eos", &format_token_info(&s.eos, s.eos_id));
    out.row("unk", &format_token_info(&s.unk, s.unk_id));
    out.row("pad", &format_token_info(&s.pad, s.pad_id));
    if with_template {
        if s.chat_template.is_empty() {
            out.row("chat_template", "none");
        } else {
            out.row(
                "chat_template",
                &format!("present ({} chars)", s.chat_template.len()),
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Tensors

fn print_tensor_summary(out: &mut Out, index_bytes: &[u8], quant_bytes: &[u8]) {
    out.section("Tensor Summary");
    if index_bytes.is_empty() {
        out.line("(no tensor index section)");
        return;
    }
    let index = match TensorIndex::parse(index_bytes) {
        Ok(index) => index,
        Err(err) => {
            out.line(&format!(
                "(tensor index parse error: {})",
                go_mcf_message(&err)
            ));
            return;
        }
    };
    let count = index.count();
    out.row_int("tensors", count as i64);

    let mut per_dtype: BTreeMap<u16, (usize, u64)> = BTreeMap::new();
    let mut total = 0u64;
    for i in 0..count {
        let Ok(entry) = index.entry(i) else { continue };
        let slot = per_dtype.entry(entry.dtype.0).or_default();
        slot.0 += 1;
        slot.1 = slot.1.wrapping_add(entry.data_size);
        total = total.wrapping_add(entry.data_size);
    }
    out.row("data_size", &format_bytes(total));
    for (dt, (n, bytes)) in &per_dtype {
        out.row(
            &format!("dtype_{}", dtype_name(*dt)),
            &format!("{n} ({})", format_bytes(*bytes)),
        );
    }
    if !quant_bytes.is_empty()
        && let Ok(qi) = QuantInfo::parse(quant_bytes)
    {
        out.row_int("quant_records", qi.count() as i64);
    }
}

fn print_tensor_index(
    out: &mut Out,
    index_bytes: &[u8],
    quant_bytes: &[u8],
    filter: &str,
    limit: i64,
    show_quant: bool,
) {
    out.section("Tensor Index");
    if index_bytes.is_empty() {
        out.line("(no tensor index section)");
        return;
    }
    let index = match TensorIndex::parse(index_bytes) {
        Ok(index) => index,
        Err(err) => {
            out.line(&format!(
                "(tensor index parse error: {})",
                go_mcf_message(&err)
            ));
            return;
        }
    };

    let mut quant_map: BTreeMap<u32, QuantRecord> = BTreeMap::new();
    if !quant_bytes.is_empty()
        && let Ok(qi) = QuantInfo::parse(quant_bytes)
    {
        for i in 0..qi.count() {
            if let Ok(r) = qi.record(i) {
                quant_map.insert(r.tensor_index, r);
            }
        }
    }

    let count = index.count();
    let mut printed = 0i64;
    for i in 0..count {
        let Ok(name) = index.name(i) else { continue };
        if !filter.is_empty() && !name.contains(filter) {
            continue;
        }
        let Ok(entry) = index.entry(i) else { continue };
        let shape = index.shape(i).unwrap_or_default();
        let mut line = format!(
            "{name}  dtype={} shape={} size={}",
            dtype_name(entry.dtype.0),
            format_shape(&shape),
            format_bytes(entry.data_size)
        );
        if show_quant && let Some(r) = quant_map.get(&(i as u32)) {
            line.push_str(&format!(
                " quant={} block={} super={} clip=[{},{}]",
                dtype_name(u16::from(r.method)),
                r.block_size,
                r.super_size,
                fmt_g32(r.min_clip),
                fmt_g32(r.max_clip)
            ));
        }
        out.line(&line);
        printed += 1;
        if limit > 0 && printed >= limit {
            break;
        }
    }
    if limit > 0 && (printed as usize) < count {
        out.line(&format!("... ({printed} shown of {count})"));
    }
}

fn print_tensor_dump(out: &mut Out, name: &str, index_bytes: &[u8], data: &[u8]) {
    out.section(&format!("Tensor Dump: {name}"));
    if index_bytes.is_empty() {
        out.line("(no tensor index section)");
        return;
    }
    let index = match TensorIndex::parse(index_bytes) {
        Ok(index) => index,
        Err(err) => {
            out.line(&format!(
                "(tensor index parse error: {})",
                go_mcf_message(&err)
            ));
            return;
        }
    };
    let found = (0..index.count()).find(|&i| index.name(i).is_ok_and(|n| n == name));
    let Some(found) = found else {
        out.line(&format!("tensor {} not found", go_quote(name)));
        return;
    };
    let entry = match index.entry(found) {
        Ok(entry) => entry,
        Err(err) => {
            out.line(&format!("error reading entry: {}", go_mcf_message(&err)));
            return;
        }
    };
    let shape = index.shape(found).unwrap_or_default();
    out.line(&format!("Tensor: {name}"));
    out.line(&format!("DType: {}", dtype_name(entry.dtype.0)));
    out.line(&format!("Shape: {}", format_shape(&shape)));
    out.line(&format!("Offset: {}", entry.data_off));
    out.line(&format!("Size: {}", entry.data_size));

    // The Go dump indexes the tensor data section with the entry offset as is.
    let wanted_end = entry.data_off.wrapping_add(entry.data_size);
    if (data.len() as u64) < wanted_end {
        out.line(&format!(
            "error: data section too small (len={}) for offset+size={wanted_end}",
            data.len()
        ));
    }
    let avail = entry.data_size.min(64) as usize;
    let Some(start) = usize::try_from(entry.data_off)
        .ok()
        .filter(|&s| s < data.len())
    else {
        out.line("(data offset out of bounds)");
        return;
    };
    let end = start.saturating_add(avail).min(data.len());
    let raw = &data[start..end];

    out.line(&format!("Raw Bytes (first {}):", raw.len()));
    for (i, b) in raw.iter().enumerate() {
        out.text(&format!("{b:02x} "));
        if (i + 1) % 16 == 0 {
            out.line("");
        }
    }
    out.line("");

    if raw.len() >= 2 {
        out.line("As uint16 (le):");
        for (n, pair) in raw.as_chunks::<2>().0.iter().enumerate() {
            let u = u16::from_le_bytes(*pair);
            let note = match u {
                0x3f80 => " (BF16=1.0)",
                0x3c00 => " (FP16=1.0)",
                0 => " (0.0)",
                _ => "",
            };
            out.text(&format!("{u:04x}{note} "));
            if (n + 1) % 8 == 0 {
                out.line("");
            }
        }
        out.line("");
    }
}

// ---------------------------------------------------------------------------
// Vocab

fn print_vocab(out: &mut Out, tok_json: &[u8], vocab_json: &[u8], limit: i64) {
    out.section("Vocab");
    let mut entries: BTreeMap<String, i64> = BTreeMap::new();
    if !vocab_json.is_empty() {
        // Go skips values that are not integers and keeps the rest.
        if let Ok(Value::Object(map)) = serde_json::from_slice::<Value>(vocab_json) {
            for (tok, id) in map {
                if let Some(id) = id.as_i64() {
                    entries.insert(tok, id);
                }
            }
        }
    } else if !tok_json.is_empty()
        && let Some(tj) = parse_tokenizer_json_strict(tok_json)
    {
        entries = tj.vocab;
    }
    if entries.is_empty() {
        out.line("(no vocab section)");
        return;
    }
    let mut by_id: Vec<(i64, &str)> = entries.iter().map(|(t, &id)| (id, t.as_str())).collect();
    by_id.sort_by_key(|&(id, _)| id);
    // Duplicate ids repeat one token: Go's inverse map keeps whichever
    // insertion ran last, which is random there and the last key here.
    let mut inverse: BTreeMap<i64, &str> = BTreeMap::new();
    for &(id, tok) in &by_id {
        inverse.insert(id, tok);
    }
    let count = by_id.len();
    let mut shown = 0i64;
    for &(id, _) in &by_id {
        let tok = inverse.get(&id).copied().unwrap_or_default();
        out.line(&format!("{id:6}  {tok}"));
        shown += 1;
        if limit > 0 && shown >= limit {
            break;
        }
    }
    if limit > 0 && (shown as usize) < count {
        out.line(&format!("... ({shown} shown of {count})"));
    }
}

// ---------------------------------------------------------------------------
// Formatting helpers that mirror Go's fmt verbs

fn print_header(out: &mut Out, file: &File) {
    let h = file.header();
    let flags = if h.flags & mcf::FLAG_TENSOR_DATA_ALIGNED64 != 0 {
        "tensor_data_aligned64"
    } else {
        "none"
    };
    out.line(&format!(
        "MCF Header: v{}.{} sections={} header={}B flags={flags}",
        h.major, h.minor, h.section_count, h.header_size
    ));
}

fn format_shape(shape: &[u64]) -> String {
    let parts: Vec<String> = shape.iter().map(u64::to_string).collect();
    format!("[{}]", parts.join(" "))
}

fn format_bytes(b: u64) -> String {
    const KB: u64 = 1024;
    const MB: u64 = 1024 * KB;
    const GB: u64 = 1024 * MB;
    const TB: u64 = 1024 * GB;
    let (unit, name) = match b {
        _ if b >= TB => (TB, "TiB"),
        _ if b >= GB => (GB, "GiB"),
        _ if b >= MB => (MB, "MiB"),
        _ if b >= KB => (KB, "KiB"),
        _ => return format!("{b} B"),
    };
    format!("{:.2} {name}", b as f64 / unit as f64)
}

fn section_type_name(t: SectionType) -> String {
    let name = match t {
        SectionType::MODEL_INFO => "ModelInfo",
        SectionType::QUANT_INFO => "QuantInfo",
        SectionType::TENSOR_INDEX => "TensorIndex",
        SectionType::TENSOR_DATA => "TensorData",
        SectionType::HF_CONFIG_JSON => "HFConfigJSON",
        SectionType::HF_GENERATION_CONFIG_JSON => "HFGenerationConfigJSON",
        SectionType::TOKENIZER_JSON => "TokenizerJSON",
        SectionType::TOKENIZER_CONFIG_JSON => "TokenizerConfigJSON",
        SectionType::VOCAB_JSON => "VocabJSON",
        SectionType::MERGES_TXT => "MergesTXT",
        // Go's table stops here; later section types print as raw hex.
        _ => return format!("Section0x{:04x}", t.0),
    };
    name.to_owned()
}

pub(crate) fn dtype_name(dt: u16) -> String {
    let name = match DType(dt) {
        DType::NVFP4 => "nvfp4",
        DType::MXFP8 => "mxfp8",
        DType::F32 => "f32",
        DType::F16 => "f16",
        DType::BF16 => "bf16",
        DType::F64 => "f64",
        DType::I8 => "i8",
        DType::U8 => "u8",
        DType::I16 => "i16",
        DType::U16 => "u16",
        DType::I32 => "i32",
        DType::U32 => "u32",
        DType::I64 => "i64",
        DType::U64 => "u64",
        DType::INT8 => "int8",
        DType::INT4 => "int4",
        DType::Q8 => "q8",
        DType::Q4 => "q4",
        DType::K6 => "k6",
        DType::K4 => "k4",
        DType::K3 => "k3",
        DType::K2 => "k2",
        other => {
            return gq_name(other).unwrap_or_else(|| format!("dtype_{dt}"));
        }
    };
    name.to_owned()
}

/// Go's `%g` with shortest precision, from Rust's shortest `{:e}` rendering.
fn go_g(exp_form: &str, nan: bool, inf: bool, neg: bool) -> String {
    if nan {
        return "NaN".to_owned();
    }
    if inf {
        return if neg { "-Inf" } else { "+Inf" }.to_owned();
    }
    let (sign, body) = match exp_form.strip_prefix('-') {
        Some(rest) => ("-", rest),
        None => ("", exp_form),
    };
    let Some((mantissa, exp)) = body.split_once('e') else {
        return exp_form.to_owned();
    };
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    if digits.bytes().all(|b| b == b'0') {
        return format!("{sign}0");
    }
    let exp: i32 = exp.parse().unwrap_or(0);
    if !(-4..6).contains(&exp) {
        let frac = digits.get(1..).unwrap_or_default();
        let point = if frac.is_empty() { "" } else { "." };
        let esign = if exp < 0 { '-' } else { '+' };
        return format!(
            "{sign}{}{point}{frac}e{esign}{:02}",
            &digits[..1],
            exp.unsigned_abs()
        );
    }
    let dp = exp + 1;
    let nd = digits.len() as i32;
    let body = if dp <= 0 {
        format!("0.{}{digits}", "0".repeat((-dp) as usize))
    } else if dp >= nd {
        format!("{digits}{}", "0".repeat((dp - nd) as usize))
    } else {
        format!("{}.{}", &digits[..dp as usize], &digits[dp as usize..])
    };
    format!("{sign}{body}")
}

fn fmt_g64(v: f64) -> String {
    go_g(
        &shortest_even(format!("{v:e}"), v),
        v.is_nan(),
        v.is_infinite(),
        v < 0.0,
    )
}

fn fmt_g32(v: f32) -> String {
    go_g(
        &shortest_even(format!("{v:e}"), f64::from(v)),
        v.is_nan(),
        v.is_infinite(),
        v < 0.0,
    )
}

/// When the exact value sits on the midpoint between the shortest digits and
/// the same digits with the last one lowered, Go keeps the even neighbour and
/// Rust rounds up. `v` is exact in f64 for both float widths.
fn shortest_even(exp_form: String, v: f64) -> String {
    if !v.is_finite() || v == 0.0 {
        return exp_form;
    }
    let (sign, body) = match exp_form.strip_prefix('-') {
        Some(rest) => ("-", rest),
        None => ("", exp_form.as_str()),
    };
    let Some((mantissa, exp)) = body.split_once('e') else {
        return exp_form;
    };
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    let Some(last) = digits.bytes().last().map(|b| b - b'0') else {
        return exp_form;
    };
    if last % 2 == 0 {
        return exp_form;
    }
    let lowered = format!("{}{}", &digits[..digits.len() - 1], last - 1);
    let exact = format!("{:.60e}", v.abs());
    let exact_digits: String = exact
        .split_once('e')
        .map(|(m, _)| m.chars().filter(|c| *c != '.').collect())
        .unwrap_or_default();
    let tie = exact_digits.strip_prefix(&lowered).is_some_and(|rest| {
        rest.strip_prefix('5')
            .is_some_and(|tail| tail.bytes().all(|b| b == b'0'))
    });
    if !tie {
        return exp_form;
    }
    let point = if lowered.len() > 1 { "." } else { "" };
    format!("{sign}{}{point}{}e{exp}", &lowered[..1], &lowered[1..])
}

/// Approximation of Go's `unicode.IsPrint` for non-ASCII runes: letters,
/// marks, numbers, punctuation and symbols print; control, format, separator,
/// private-use and non-character code points do not.
fn go_is_print(c: char) -> bool {
    if c.is_ascii() {
        return (' '..='~').contains(&c);
    }
    let u = c as u32;
    let hidden = c.is_control()
        || c.is_whitespace()
        || matches!(u,
            0x00AD | 0x061C | 0x180E | 0x200B..=0x200F | 0x202A..=0x202E
            | 0x2060..=0x2064 | 0x2066..=0x206F | 0xFEFF | 0xFFF9..=0xFFFB
            | 0xE000..=0xF8FF | 0xFFFE | 0xFFFF | 0xF0000..=0x10FFFF);
    !hidden
}

/// Go's `%q` (`strconv.Quote`).
pub(crate) fn go_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{07}' => out.push_str("\\a"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{0b}' => out.push_str("\\v"),
            c if go_is_print(c) => out.push(c),
            c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                out.push_str(&format!("\\x{:02x}", c as u32));
            }
            c if (c as u32) < 0x10000 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push_str(&format!("\\U{:08x}", c as u32)),
        }
    }
    out.push('"');
    out
}

/// Go's `os.PathError` text for the errors a missing or unreadable path hits.
pub(crate) fn go_io_message(err: &std::io::Error) -> String {
    match err.raw_os_error() {
        Some(2) => "no such file or directory".to_owned(),
        Some(13) => "permission denied".to_owned(),
        Some(20) => "not a directory".to_owned(),
        Some(36) => "file name too long".to_owned(),
        Some(40) => "too many levels of symbolic links".to_owned(),
        _ => err.to_string().to_lowercase(),
    }
}

/// Go's mcf sentinel errors carry no detail; Rust's add a reason.
fn go_mcf_message(err: &mcf::McfError) -> String {
    match err {
        mcf::McfError::Corrupt(_) => "corrupt MCF file".to_owned(),
        mcf::McfError::UnsupportedMajor(_) => "unsupported MCF major version".to_owned(),
        other => other.to_string(),
    }
}
