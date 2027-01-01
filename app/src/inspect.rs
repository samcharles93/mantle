//! `mantle inspect`: read-only view of an MCF container.

use std::collections::BTreeMap;
use std::fmt;
use std::io::Write;
use std::path::PathBuf;

use clap::Args;
use mantle_tokenizer::TokenizerConfig;
use mcf::{ContainerSet, DType, File, QuantInfo, QuantRecord, SectionType, TensorIndex};
use serde_json::{Map, Value};

#[derive(Args, Debug)]
#[command(group(clap::ArgGroup::new("model-arg").args(["model_pos", "model"]).required(true)))]
pub struct InspectArgs {
    /// A model name from `mantle ls`, the start of one, or an .mcf path
    #[arg(index = 1, value_name = "MODEL")]
    pub model_pos: Option<PathBuf>,

    /// A model name from `mantle ls`, the start of one, or an .mcf path
    #[arg(short = 'm', long = "model")]
    pub model: Option<PathBuf>,

    /// Directory of .mcf models
    #[arg(long = "models-path", alias = "path", env = "MANTLE_MODELS_DIR")]
    pub models_path: Option<String>,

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
        let safe = crate::text::sanitize_terminal(value, false);
        self.line(&format!("{:<24} {safe}", format!("{label}:")));
    }

    fn row_int(&mut self, label: &str, v: i64) {
        if v != 0 {
            self.row(label, &v.to_string());
        }
    }

    fn row_float(&mut self, label: &str, v: f64) {
        if v != 0.0 {
            self.row(label, &v.to_string());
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

    let model = crate::required(args.model_pos.take(), args.model.take());
    let model = crate::paths::resolve_model_arg(
        Some(&model.to_string_lossy()),
        args.models_path.as_deref(),
    )?;
    let model = model.as_path();
    let shown = model.to_string_lossy();
    let meta = std::fs::metadata(model).map_err(|err| Exit(format!("error: {shown}: {err}")))?;
    if meta.is_dir() || !shown.to_lowercase().ends_with(".mcf") {
        return Err(Exit("error: mantle inspect only supports .mcf files".into()).into());
    }
    let set = ContainerSet::open(model).map_err(|err| Exit(format!("error: open mcf: {}", err)))?;
    let file = set.primary();

    let mut out = Out::default();
    out.line(&format!(
        "MCF Inspect: {}",
        crate::text::sanitize_terminal(&shown, false)
    ));
    let base = model
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| shown.to_string());
    if set.is_split() {
        out.line(&format!(
            "File: {} ({}, {} shards, total {})",
            crate::text::sanitize_terminal(&base, false),
            format_bytes(meta.len()),
            set.shard_count(),
            format_bytes(set.total_size())
        ));
    } else {
        out.line(&format!(
            "File: {} ({})",
            crate::text::sanitize_terminal(&base, false),
            format_bytes(meta.len())
        ));
    }
    print_header(&mut out, file);

    // A missing, oversized, or unreadable metadata section reads as empty.
    let read_meta = |ty: SectionType| -> Vec<u8> {
        file.read_metadata_section(ty)
            .ok()
            .flatten()
            .unwrap_or_default()
    };
    let cfg_bytes = read_meta(SectionType::HF_CONFIG_JSON);
    let gen_bytes = if opts.generation_config {
        read_meta(SectionType::HF_GENERATION_CONFIG_JSON)
    } else {
        Vec::new()
    };
    let tok_json = read_meta(SectionType::TOKENIZER_JSON);
    let tok_cfg = read_meta(SectionType::TOKENIZER_CONFIG_JSON);
    let vocab_json = if opts.vocab || opts.vocab_json {
        read_meta(SectionType::VOCAB_JSON)
    } else {
        Vec::new()
    };
    let merges_txt = if opts.merges {
        read_meta(SectionType::MERGES_TXT)
    } else {
        Vec::new()
    };
    let model_info = if opts.modelinfo {
        read_meta(SectionType::MODEL_INFO)
    } else {
        Vec::new()
    };
    let index_bytes = read_meta(SectionType::TENSOR_INDEX);
    let quant_bytes = read_meta(SectionType::QUANT_INFO);

    print_parameters(&mut out, &parse_hf_config(&cfg_bytes));
    let tok = parse_tokenizer_summary(&tok_json, &tok_cfg);
    print_tokenizer_block(&mut out, "Tokenizer Summary", &tok, true);
    print_tensor_summary(&mut out, &index_bytes, &quant_bytes);
    if let Some(manifest) = set.manifest() {
        let mut counts = vec![0usize; set.shard_count() as usize];
        if let Ok(index) = TensorIndex::parse(&index_bytes) {
            for i in 0..index.count() {
                if let Ok(entry) = index.entry(i)
                    && let Some(c) = counts.get_mut(entry.shard_index as usize)
                {
                    *c += 1;
                }
            }
        }
        out.section("Split Shards");
        for entry in &manifest.shards {
            let size = if entry.shard_index == 0 {
                file.len()
            } else {
                entry.file_size
            };
            let count = counts.get(entry.shard_index as usize).copied().unwrap_or(0);
            out.line(&format!(
                "shard {:<2} {:<40} size={:<10} tensors={count}",
                entry.shard_index + 1,
                crate::text::sanitize_terminal(&entry.name, false),
                format_bytes(size),
            ));
        }
    }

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
            &index_bytes,
            &quant_bytes,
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
            out.line(&crate::text::sanitize_terminal(&tok.chat_template, true));
        }
    }
    if opts.vocab {
        print_vocab(&mut out, tok.json.vocab, &vocab_json, opts.vocab_limit);
    } else {
        drop(tok);
    }

    let raws: [(bool, &str, &[u8]); 7] = [
        (opts.hf_config, "HF Config (config.json)", &cfg_bytes),
        (
            opts.generation_config,
            "Generation Config (generation_config.json)",
            &gen_bytes,
        ),
        (
            opts.tokenizer_json,
            "Tokenizer JSON (tokenizer.json)",
            &tok_json,
        ),
        (
            opts.tokenizer_config,
            "Tokenizer Config (tokenizer_config.json)",
            &tok_cfg,
        ),
        (opts.vocab_json, "Vocab JSON (vocab.json)", &vocab_json),
        (opts.merges, "Merges (merges.txt)", &merges_txt),
        (opts.modelinfo, "Model Info", &model_info),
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
        print_tensor_dump(&mut out, name, &index_bytes, &set);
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
    pub(crate) has_vision: bool,
    pub(crate) has_audio: bool,
}

fn any_string(v: Option<&Value>) -> String {
    v.and_then(Value::as_str).unwrap_or_default().to_owned()
}

/// Truncates a JSON number toward zero.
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
    let Ok(mut value) = serde_json::from_slice::<Value>(raw) else {
        return HfConfigSummary::default();
    };
    let _ = mantle_engine::params_to_config(&mut value);
    let Value::Object(root) = value else {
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
        has_vision: root.get("vision_config").is_some_and(|v| !v.is_null()),
        has_audio: root
            .get("audio_encoder_config")
            .is_some_and(|v| !v.is_null())
            || root.get("audio_config").is_some_and(|v| !v.is_null()),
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
                cfg.rope_factor,
                cfg.rope_orig_ctx,
                or_one(cfg.rope_low),
                or_one(cfg.rope_high),
                or_one(cfg.rope_attn),
            ),
        );
    }
}

// ---------------------------------------------------------------------------
// Tokenizer summary

#[derive(Default)]
struct TokenizerSummary {
    json: TokJsonCounts,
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

/// The `tokenizer.json` fields the summary reads.
#[derive(Default)]
struct TokJsonCounts {
    tokenizer_type: String,
    vocab: Map<String, Value>,
    merges: usize,
    added: usize,
    special: usize,
}

/// Returns `None` if any field has the wrong type.
fn parse_tokenizer_json_strict(raw: &[u8]) -> Option<TokJsonCounts> {
    let mut out = TokJsonCounts::default();
    let mut root = match serde_json::from_slice::<Value>(raw).ok()? {
        Value::Null => return Some(out),
        Value::Object(map) => map,
        _ => return None,
    };
    match root.remove("model") {
        None | Some(Value::Null) => {}
        Some(Value::Object(mut model)) => {
            match model.remove("type") {
                None | Some(Value::Null) => {}
                Some(Value::String(t)) => out.tokenizer_type = t,
                Some(_) => return None,
            }
            match model.remove("vocab") {
                None | Some(Value::Null) => {}
                Some(Value::Object(vocab)) => {
                    if !vocab.values().all(Value::is_i64) {
                        return None;
                    }
                    out.vocab = vocab;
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

/// Keeps every field that matches and skips the rest.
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
    let mut out = TokenizerSummary::default();
    if tok_json.is_empty() {
        return out;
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
    // The runtime resolves special IDs even for some tokenizers rejected by
    // the strict summary. Drop its decoder before retaining the display vocab.
    out.json = parse_tokenizer_json_strict(tok_json).unwrap_or_default();
    out
}

fn format_token_info(tok: &str, id: i64) -> String {
    match (tok.is_empty(), id < 0) {
        (true, true) => "-".to_owned(),
        (true, false) => format!("id={id}"),
        (false, true) => format!("{tok:?}"),
        (false, false) => format!("{tok:?} (id={id})"),
    }
}

fn print_tokenizer_block(out: &mut Out, title: &str, s: &TokenizerSummary, with_template: bool) {
    out.section(title);
    out.row("tokenizer_type", &s.json.tokenizer_type);
    out.row_int("vocab_size", s.json.vocab.len() as i64);
    out.row_int("merges", s.json.merges as i64);
    out.row_int("added_tokens", s.json.added as i64);
    out.row_int("special_tokens", s.json.special as i64);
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
            out.line(&format!("(tensor index parse error: {})", err));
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
    if !quant_bytes.is_empty() {
        match QuantInfo::parse(quant_bytes) {
            Ok(qi) => out.row_int("quant_records", qi.count() as i64),
            Err(err) => out.line(&format!("(quant info parse error: {err})")),
        }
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
            out.line(&format!("(tensor index parse error: {})", err));
            return;
        }
    };

    let mut quant_map: BTreeMap<u32, QuantRecord> = BTreeMap::new();
    if show_quant && !quant_bytes.is_empty() {
        match QuantInfo::parse(quant_bytes) {
            Ok(qi) => {
                for i in 0..qi.count() {
                    if let Ok(r) = qi.record(i) {
                        quant_map.insert(r.tensor_index, r);
                    }
                }
            }
            Err(err) => {
                out.line(&format!("(quant info parse error: {err})"));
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
        let safe_name = crate::text::sanitize_terminal(name, false);
        let mut line = format!(
            "{safe_name}  dtype={} shape={} size={}",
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
                r.min_clip,
                r.max_clip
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

fn print_tensor_dump(out: &mut Out, name: &str, index_bytes: &[u8], set: &ContainerSet) {
    out.section(&format!(
        "Tensor Dump: {}",
        crate::text::sanitize_terminal(name, false)
    ));
    if index_bytes.is_empty() {
        out.line("(no tensor index section)");
        return;
    }
    let index = match TensorIndex::parse(index_bytes) {
        Ok(index) => index,
        Err(err) => {
            out.line(&format!("(tensor index parse error: {})", err));
            return;
        }
    };
    let found = (0..index.count()).find(|&i| index.name(i).is_ok_and(|n| n == name));
    let Some(found) = found else {
        out.line(&format!("tensor {name:?} not found"));
        return;
    };
    let entry = match index.entry(found) {
        Ok(entry) => entry,
        Err(err) => {
            out.line(&format!("error reading entry: {}", err));
            return;
        }
    };
    let shape = index.shape(found).unwrap_or_default();
    out.line(&format!("Tensor: {name}"));
    out.line(&format!("DType: {}", dtype_name(entry.dtype.0)));
    out.line(&format!("Shape: {}", format_shape(&shape)));
    if set.is_split() {
        out.line(&format!("Shard: {}", entry.shard_index + 1));
    }
    out.line(&format!("Offset: {}", entry.data_off));
    out.line(&format!("Size: {}", entry.data_size));

    let Ok(shard) = set.shard(entry.shard_index) else {
        out.line("(shard unavailable)");
        return;
    };
    // The index stores absolute offsets within its shard. Check the entire
    // tensor, not just the prefix being displayed.
    if shard
        .section(SectionType::TENSOR_DATA)
        .is_none_or(|section| {
            mcf::validate_tensor_range(entry.data_off, entry.data_size, section).is_err()
        })
    {
        out.line("(data offset out of bounds)");
        return;
    }
    let raw = match shard.read_range(entry.data_off, entry.data_size.min(64)) {
        Ok(bytes) => bytes,
        Err(_) => {
            out.line("(data offset out of bounds)");
            return;
        }
    };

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

fn print_vocab(out: &mut Out, tok_vocab: Map<String, Value>, vocab_json: &[u8], limit: i64) {
    out.section("Vocab");
    let entries = if vocab_json.is_empty() {
        tok_vocab
    } else {
        drop(tok_vocab);
        serde_json::from_slice(vocab_json).unwrap_or_default()
    };
    // Only the smallest `limit` distinct ids can be displayed. A duplicate
    // repeats the lexicographically last token once per occurrence.
    let limit = usize::try_from(limit)
        .ok()
        .filter(|&n| n > 0)
        .unwrap_or(usize::MAX);
    let mut by_id: BTreeMap<i64, (&str, usize)> = BTreeMap::new();
    let mut count = 0usize;
    for (tok, id) in &entries {
        let Some(id) = id.as_i64() else { continue };
        count += 1;
        if by_id.len() == limit && by_id.last_key_value().is_some_and(|(&max, _)| id > max) {
            continue;
        }
        let (winner, copies) = by_id.entry(id).or_insert((tok.as_str(), 0));
        *winner = (*winner).max(tok.as_str());
        *copies += 1;
        if by_id.len() > limit {
            by_id.pop_last();
        }
    }
    if count == 0 {
        out.line("(no vocab section)");
        return;
    }
    let mut shown = 0usize;
    for (id, (tok, copies)) in by_id {
        let safe = crate::text::sanitize_terminal(tok, false);
        let line = format!("{id:6}  {safe}");
        for _ in 0..copies.min(limit - shown) {
            out.line(&line);
            shown += 1;
        }
        if shown == limit {
            break;
        }
    }
    if shown < count {
        out.line(&format!("... ({shown} shown of {count})"));
    }
}

// ---------------------------------------------------------------------------
// Formatting helpers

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
    match t.known_name() {
        Some(name) => name.to_owned(),
        None => format!("Section0x{:04x}", t.0),
    }
}

pub(crate) fn dtype_name(dt: u16) -> String {
    DType(dt).to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tensor_dump_reads_the_absolute_prefix_only_after_checking_the_whole_range() {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("mcf")
            .join("fixtures")
            .join("golden.mcf");
        let file = File::open(path).unwrap();
        let index = file
            .read_metadata_section(SectionType::TENSOR_INDEX)
            .unwrap()
            .unwrap();
        let set = ContainerSet::from_file(file).unwrap();
        let mut out = Out::default();
        print_tensor_dump(&mut out, "a_f32.weight", &index, &set);
        let dump = String::from_utf8(out.0).unwrap();
        assert!(dump.contains("Raw Bytes (first 64):\n00 00 40 c1 66 66 66 bf "));

        let section = set.primary().section(SectionType::TENSOR_DATA).unwrap();
        for data_off in [0, section.offset + section.size - 64, u64::MAX] {
            let index = mcf::encode_tensor_index_section(&[mcf::TensorIndexRecord {
                name: "bad".into(),
                dtype: DType::U8,
                shape: vec![65],
                shard_index: 0,
                data_off,
                data_size: 65,
            }])
            .unwrap();
            let mut out = Out::default();
            print_tensor_dump(&mut out, "bad", &index, &set);
            let dump = String::from_utf8(out.0).unwrap();
            assert!(dump.contains("(data offset out of bounds)"), "{dump}");
            assert!(!dump.contains("Raw Bytes"));
        }
    }

    #[test]
    fn limited_vocab_repeats_the_last_duplicate_and_counts_all_entries() {
        let tok = parse_tokenizer_summary(
            br#"{"model":{"type":"BPE","vocab":{"a":30,"b":20,"c":10,"d":2,"e":1,"f":2,"z":2}}}"#,
            br#"{"bos_token":"e"}"#,
        );
        assert_eq!(tok.bos_id, 1);
        let mut out = Out::default();
        print_vocab(&mut out, tok.json.vocab, b"", 3);
        let output = String::from_utf8(out.0).unwrap();
        assert!(
            output.ends_with("     1  e\n     2  z\n     2  z\n... (3 shown of 7)\n"),
            "{output}"
        );
    }

    #[test]
    fn strict_tokenizer_vocab_and_lenient_explicit_vocab_stay_distinct() {
        let tok = parse_tokenizer_summary(
            br#"{"model":{"type":"BPE","vocab":{"a":1},"merges":[["a","a"]]}}"#,
            b"",
        );
        assert!(tok.json.vocab.is_empty());
        assert!(tok.json.tokenizer_type.is_empty());
        let mut out = Out::default();
        print_vocab(&mut out, tok.json.vocab, br#"{"b":4,"c":"bad","z":-2}"#, 0);
        let output = String::from_utf8(out.0).unwrap();
        assert!(output.ends_with("    -2  z\n     4  b\n"), "{output}");
    }

    #[test]
    fn dtype_and_section_names_cover_removed_and_multimodal_sections() {
        for (dt, want) in [
            (DType(0x0010), "int8 (removed)"),
            (DType(0x0011), "int4 (removed)"),
            (DType(0x0021), "q4 (removed)"),
            (DType(0x0032), "k3 (removed)"),
            (DType(0x0033), "k2 (removed)"),
            (DType(0x0040), "uq2 (removed)"),
            (DType(0x0041), "uq3 (removed)"),
            (DType(0x0042), "uq4 (removed)"),
            (DType(0x0043), "uq5 (removed)"),
            (DType(0x0044), "uq6 (removed)"),
            (DType(0x0045), "uq7 (removed)"),
            (DType(0x0046), "uq8 (removed)"),
            (DType(0x0052), "gq4-32 (removed)"),
            (DType(0x0062), "gq4-64 (removed)"),
            (DType(0x0072), "gq4-128 (removed)"),
            (DType::NVFP4, "nvfp4"),
            (DType::MXFP8, "mxfp8"),
            (DType::MXFP4, "mxfp4"),
        ] {
            assert_eq!(dtype_name(dt.0), want);
        }
        assert_eq!(section_type_name(SectionType::TEKKEN_JSON), "TekkenJSON");
        assert_eq!(
            section_type_name(SectionType::PROCESSOR_CONFIG_JSON),
            "ProcessorConfigJSON"
        );
        assert_eq!(
            section_type_name(SectionType::AUDIO_TOKENIZER),
            "AudioTokenizer"
        );
        assert_eq!(section_type_name(SectionType(0x0200)), "Section0x0200");
    }

    #[test]
    fn quant_info_parse_errors_are_surfaced_in_summary_and_index() {
        let index_bytes = mcf::encode_tensor_index_section(&[mcf::TensorIndexRecord {
            name: "w".into(),
            dtype: DType::F32,
            shape: vec![4],
            shard_index: 0,
            data_off: 64,
            data_size: 16,
        }])
        .unwrap();
        let bad_quant = [0xFFu8; 4];

        let mut summary = Out::default();
        print_tensor_summary(&mut summary, &index_bytes, &bad_quant);
        let summary_text = String::from_utf8(summary.0).unwrap();
        assert!(
            summary_text.contains("(quant info parse error:"),
            "{summary_text}"
        );

        let mut listing = Out::default();
        print_tensor_index(&mut listing, &index_bytes, &bad_quant, "", 50, true);
        let listing_text = String::from_utf8(listing.0).unwrap();
        assert!(
            listing_text.contains("(quant info parse error:"),
            "{listing_text}"
        );
    }

    #[test]
    fn parse_hf_config_normalizes_mistral5_params_json() {
        let raw = include_bytes!("../../testdata/mistral5/params-nano.json");
        let summary = parse_hf_config(raw);
        assert_eq!(summary.model_type, "mistral_large5");
        assert_eq!(
            summary.architectures,
            vec!["MistralLarge5ForConditionalGeneration"]
        );
        assert_eq!(summary.hidden_size, 3072);
        assert_eq!(summary.intermediate, 12288);
        assert_eq!(summary.num_layers, 40);
        assert_eq!(summary.head_count, 16);
        assert_eq!(summary.kv_heads, 1);
        assert_eq!(summary.head_dim, 256);
        assert_eq!(summary.vocab_size, 262144);
        assert_eq!(summary.max_position, 1_048_576);
        assert!(summary.has_vision);
        assert!(!summary.has_audio);
    }
}
