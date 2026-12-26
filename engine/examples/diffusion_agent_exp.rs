//! Empirical benchmark for Sigma diffusion drafting and bidirectional reranking:
//! - Part A: Block-diffusion structured edit / tool-call drafting (`Sigma`)
//!   comparing pure AR, pure diffusion (with `StepObserver` diagnostics),
//!   self-speculative decoding (`generate_speculative`), and logit/prior
//!   constraint steering on JSON tasks.
//! - Part B: Bidirectional frozen-prefix action reranking (`block_bidirectional`)
//!   comparing causal candidate log-prob scoring against bidirectional
//!   per-candidate, 1-pass packed, and 1-pass MCQ verifier reranking on dense
//!   decoders (`Qwen3-0.6B.k4.mcf` and `granite-4.2-3b.k4.mcf`).

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use mantle_engine::diffusion::{
    Denoise, GammaBounds, LastStep, NoiseSource, SampleConfig, Sampler, Sigma, SpecConfig,
    SplitMix64Noise, StepObserver, TimeSchedule, acceptance, softmax_e, transition,
};
use mantle_engine::forward::{ForwardConfig, ForwardError, Model as ForwardModel};
use mantle_engine::kv::KvDtype;
use mantle_engine::loader::{LoadOptions, load_model};
use mantle_engine::prefill::block_bidirectional;
use mantle_engine::runtime::Weight;
use mantle_kernels::gemm::bf16::{Bf16Mat, matmat_bf16};
use mantle_kernels::gemm::quant::{
    Packed4x8Ref, QuantCacheRef, QuantMat, dequantize_row, matmat_quant,
};
use mantle_ops::activations::fast_softcap;
use mantle_ops::norm::rms_norm;
use mantle_tokenizer::Tokenizer;
use mantle_tokenizer::from_mcf::{TokenizerPaths, load_tokenizer_bytes};
use mcf::DType;

const DEFAULT_MODEL_DIR: &str = "/work/models/mcf";
const SIGMA_SPEC_MODEL: &str = "Nemotron-Labs-Sigma-distill-spec-3B.mcf";
const SIGMA_INSTRUCT_MODEL: &str = "Nemotron-Labs-Sigma-3B-instruct.mcf";
const QWEN3_MODEL: &str = "Qwen3-0.6B.k4.mcf";
const GRANITE_MODEL: &str = "granite-4.2-3b.k4.mcf";

struct Cli {
    part: String,
    model_dir: PathBuf,
    max_new: usize,
    seed: u64,
    verbose: bool,
}

fn parse_cli() -> Cli {
    let mut cli = Cli {
        part: "all".to_string(),
        model_dir: PathBuf::from(
            std::env::var("MANTLE_MCF_DIR").unwrap_or_else(|_| DEFAULT_MODEL_DIR.to_string()),
        ),
        max_new: 64,
        seed: 7,
        verbose: false,
    };
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--part" if i + 1 < args.len() => {
                cli.part = args[i + 1].clone();
                i += 2;
            }
            "--model-dir" if i + 1 < args.len() => {
                cli.model_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--max-new" if i + 1 < args.len() => {
                cli.max_new = args[i + 1].parse().expect("--max-new integer");
                i += 2;
            }
            "--seed" if i + 1 < args.len() => {
                cli.seed = args[i + 1].parse().expect("--seed u64");
                i += 2;
            }
            "--verbose" => {
                cli.verbose = true;
                i += 1;
            }
            other => {
                eprintln!("unknown argument: {other}");
                std::process::exit(2);
            }
        }
    }
    cli
}

fn load_tokenizer(path: &Path) -> Tokenizer {
    let file = mcf::File::map(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let (tok_json, tok_cfg) = load_tokenizer_bytes(&file, &TokenizerPaths::default())
        .unwrap_or_else(|e| panic!("{}: tokenizer: {e}", path.display()));
    Tokenizer::from_slices(&tok_json, &tok_cfg)
        .unwrap_or_else(|e| panic!("{}: parse tokenizer: {e}", path.display()))
}

fn encode_i32(tok: &Tokenizer, text: &str) -> Vec<i32> {
    tok.encode(text)
        .expect("encode")
        .into_iter()
        .map(|id| id as i32)
        .collect()
}

fn encode_raw_i32(tok: &Tokenizer, text: &str) -> Vec<i32> {
    tok.encode_raw(text)
        .expect("encode_raw")
        .into_iter()
        .map(|id| id as i32)
        .collect()
}

fn decode_i32(tok: &Tokenizer, ids: &[i32]) -> String {
    let u32_ids: Vec<u32> = ids.iter().map(|&id| id.max(0) as u32).collect();
    tok.decode(&u32_ids).unwrap_or_default()
}

fn argmax_slice(row: &[f32]) -> i32 {
    let mut best = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in row.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best = i;
        }
    }
    best as i32
}

fn log_softmax_at(logits: &[f32], target: usize) -> f64 {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f64;
    for &v in logits {
        sum += (f64::from(v) - f64::from(max)).exp();
    }
    (f64::from(logits[target]) - f64::from(max)) - sum.ln()
}

fn softmax_probs_f64(scores: &[f64]) -> Vec<f64> {
    let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = scores.iter().map(|&s| (s - max).exp()).collect();
    let sum: f64 = exps.iter().sum();
    exps.into_iter().map(|e| e / sum).collect()
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = (na.sqrt() * nb.sqrt()).max(1e-12);
    dot / denom
}

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let mut diff = 0.0f64;
    let mut norm = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        let d = f64::from(x) - f64::from(y);
        diff += d * d;
        norm += f64::from(x) * f64::from(x);
    }
    diff.sqrt() / norm.sqrt().max(1e-12)
}

// ---------------------------------------------------------------------------
// Part A: Agentic prompts, validators, observer, and steering
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum PromptKind {
    JsonToolCall,
    CodePatch,
    JsonExtract,
    Reasoning,
}

struct AgentPrompt {
    name: &'static str,
    kind: PromptKind,
    /// Completion-style 1-shot prompt for `Sigma-distill-spec-3B` (base/distill).
    base_prompt: &'static str,
    /// System + user turn for ChatML instruct models (`Sigma-3B-instruct`).
    instruct_system: &'static str,
    instruct_user: &'static str,
    /// Optional prefix already opened before generation (empty when model starts `{`).
    json_prefix: &'static str,
    expected_keys: &'static [&'static str],
}

fn part_a_prompts() -> Vec<AgentPrompt> {
    vec![
        AgentPrompt {
            name: "tool_call",
            kind: PromptKind::JsonToolCall,
            base_prompt: "Convert the request into a single JSON tool call object with keys \"tool\" and \"args\".\n\n\
Request: Read Cargo.toml to inspect workspace members.\n\
JSON:\n\
{\"tool\": \"read_file\", \"args\": {\"path\": \"Cargo.toml\", \"start_line\": 1}}\n\n\
Request: Search for block_bidirectional in engine/src with at most 10 results.\n\
JSON:\n",
            instruct_system: "Output ONLY a single compact JSON object with keys \"tool\" and \"args\". No markdown fences, no prose.",
            instruct_user: "Available tool: search_code(query, path, max_results). Search for block_bidirectional in engine/src with at most 10 results.",
            json_prefix: "",
            expected_keys: &["tool", "args"],
        },
        AgentPrompt {
            name: "code_patch",
            kind: PromptKind::CodePatch,
            base_prompt: "Fix the bug by writing a minimal unified diff.\n\n\
Bug: divide returns NaN when n == 0.\n\
File: src/math.rs\n\
fn avg(sum: f64, n: usize) -> f64 {\n\
    sum / n as f64\n\
}\n\
Diff:\n\
--- a/src/math.rs\n\
+++ b/src/math.rs\n\
@@ -1,3 +1,4 @@\n\
 fn avg(sum: f64, n: usize) -> f64 {\n\
+    if n == 0 { return 0.0; }\n\
     sum / n as f64\n\
 }\n\n\
Bug: clamp_idx panics when len == 0.\n\
File: src/slice.rs\n\
fn clamp_idx(idx: usize, len: usize) -> usize {\n\
    idx.min(len - 1)\n\
}\n\
Diff:\n",
            instruct_system: "Output ONLY a minimal unified diff fixing the bug. No explanation.",
            instruct_user: "Bug: clamp_idx panics when len == 0.\nFile: src/slice.rs\nfn clamp_idx(idx: usize, len: usize) -> usize {\n    idx.min(len - 1)\n}",
            json_prefix: "",
            expected_keys: &[],
        },
        AgentPrompt {
            name: "json_extract",
            kind: PromptKind::JsonExtract,
            base_prompt: "Extract service, host, port, and status as a single JSON object.\n\n\
Log: 2026-12-16 ERROR service=billing host=10.0.1.4 port=9000 status=timeout\n\
JSON:\n\
{\"service\": \"billing\", \"host\": \"10.0.1.4\", \"port\": 9000, \"status\": \"timeout\"}\n\n\
Log: 2026-12-16 WARN service=gateway host=10.36.25.181 port=8080 status=degraded\n\
JSON:\n",
            instruct_system: "Extract service, host, port (integer), and status into ONLY a single JSON object. No markdown fences.",
            instruct_user: "Log: 2026-12-16 WARN service=gateway host=10.36.25.181 port=8080 status=degraded",
            json_prefix: "",
            expected_keys: &["service", "host", "port", "status"],
        },
        AgentPrompt {
            name: "reasoning",
            kind: PromptKind::Reasoning,
            base_prompt: "Diagnose the failure in two short lines: Root cause and Next command.\n\n\
Error: bind 127.0.0.1:5432 failed: EADDRINUSE\n\
Root cause: Another process is already listening on TCP port 5432.\n\
Next command: ss -tulpn | grep 5432\n\n\
Error: HTTP 502 Bad Gateway from traefik -> upstream 10.36.25.188:8095 connection refused\n\
Root cause:",
            instruct_system: "Answer concisely in two lines: 'Root cause: ...' and 'Next command: ...'.",
            instruct_user: "Error: HTTP 502 Bad Gateway from traefik -> upstream 10.36.25.188:8095 connection refused",
            json_prefix: "",
            expected_keys: &[],
        },
    ]
}

fn format_sigma_instruct(system: &str, user: &str) -> String {
    format!(
        "<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think></think>"
    )
}

/// Extracts the first balanced `{...}` object if present, or tests full text.
fn extract_first_json_object(text: &str) -> Option<&str> {
    let start = text.find('{')?;
    let bytes = text.as_bytes();
    let mut depth = 0i32;
    let mut in_str = false;
    let mut escape = false;
    for (offset, &b) in bytes[start..].iter().enumerate() {
        if in_str {
            if escape {
                escape = false;
            } else if b == b'\\' {
                escape = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(&text[start..=start + offset]);
                }
            }
            _ => {}
        }
    }
    None
}

#[derive(Clone, Debug)]
struct EvalOutcome {
    summary: String,
}

fn evaluate_output(prompt: &AgentPrompt, raw_text: &str) -> EvalOutcome {
    let before_stop = raw_text
        .split("<|im_end|>")
        .next()
        .unwrap_or(raw_text)
        .split("</s>")
        .next()
        .unwrap_or(raw_text);
    let full = format!("{}{}", prompt.json_prefix, before_stop);
    let trimmed = full.trim();
    match prompt.kind {
        PromptKind::JsonToolCall | PromptKind::JsonExtract => {
            // Strict valid means the very first non-empty line or full trimmed output
            // parses cleanly as JSON without leading prose or markdown fences.
            let first_obj_line = trimmed.lines().next().unwrap_or("").trim();
            let strict_val = serde_json::from_str::<serde_json::Value>(trimmed)
                .or_else(|_| serde_json::from_str::<serde_json::Value>(first_obj_line))
                .ok();
            let extracted_val = extract_first_json_object(trimmed)
                .and_then(|s| serde_json::from_str::<serde_json::Value>(s).ok());
            let strict_valid = strict_val.as_ref().is_some_and(|v| v.is_object());
            let extracted_valid = extracted_val.as_ref().is_some_and(|v| v.is_object());
            let obj = strict_val.or(extracted_val);
            let mut hits = 0usize;
            if let Some(serde_json::Value::Object(map)) = &obj {
                for &k in prompt.expected_keys {
                    if map.contains_key(k) {
                        hits += 1;
                    }
                }
            }
            EvalOutcome {
                summary: format!(
                    "strict={} extract={} keys={}/{}",
                    strict_valid,
                    extracted_valid,
                    hits,
                    prompt.expected_keys.len()
                ),
            }
        }
        PromptKind::CodePatch => {
            let has_hunk = trimmed.contains("@@") && trimmed.contains('+');
            let has_guard = trimmed.contains("len == 0")
                || trimmed.contains("saturating_sub(1)")
                || trimmed.contains("len <= 1")
                || trimmed.contains("len < 1");
            EvalOutcome {
                summary: format!("hunk={} guard={}", has_hunk, has_guard),
            }
        }
        PromptKind::Reasoning => {
            let low = trimmed.to_ascii_lowercase();
            let has_cause = low.contains("8095")
                || low.contains("service")
                || low.contains("refused")
                || low.contains("running")
                || low.contains("down")
                || low.contains("listening");
            let has_cmd = low.contains("next command:")
                || low.contains("systemctl")
                || low.contains("ss ")
                || low.contains("curl")
                || low.contains("nc ");
            EvalOutcome {
                summary: format!("cause={} cmd={}", has_cause, has_cmd),
            }
        }
    }
}

/// Precomputed vocabulary masks for JSON constraint steering.
struct JsonVocabMask {
    /// Tokens safe inside single-line JSON (printable ASCII, no fences/specials).
    allowed: Vec<bool>,
    /// Tokens containing JSON structural punctuation (`{`, `}`, `:`, `,`, `"`, `[`, `]`).
    structural: Vec<bool>,
    /// Tokens whose decoded text is `{` or starts with `{`.
    open_brace: Vec<bool>,
    /// Tokens whose decoded text contains `}` or whitespace/newline/EOS.
    close_or_ws: Vec<bool>,
    eos_ids: Vec<usize>,
    /// Decoded token strings for lightweight incremental JSON state tracking.
    pieces: Vec<String>,
}

impl JsonVocabMask {
    fn build(tok: &Tokenizer, vocab: usize, eos_ids: &[i32]) -> Self {
        let mut allowed = vec![false; vocab];
        let mut structural = vec![false; vocab];
        let mut open_brace = vec![false; vocab];
        let mut close_or_ws = vec![false; vocab];
        let mut pieces = Vec::with_capacity(vocab);
        let eos_set: Vec<usize> = eos_ids
            .iter()
            .filter_map(|&id| (id >= 0 && (id as usize) < vocab).then_some(id as usize))
            .collect();

        for id in 0..vocab {
            let s = tok.decode(&[id as u32]).unwrap_or_default();
            let is_eos = eos_set.contains(&id);
            let is_special_text = s.contains("<|") || s.contains("<SPECIAL") || s.contains("```");
            let ascii_ok = !s.is_empty()
                && s.bytes()
                    .all(|b| (0x20..=0x7E).contains(&b) || b == b'\n' || b == b'\t');
            let ok = is_eos || (ascii_ok && !is_special_text);
            allowed[id] = ok;
            if ok && !is_eos {
                if s.bytes()
                    .any(|b| matches!(b, b'{' | b'}' | b':' | b',' | b'"' | b'[' | b']'))
                {
                    structural[id] = true;
                }
                if s.trim_start().starts_with('{') {
                    open_brace[id] = true;
                }
                if s.bytes().all(|b| b.is_ascii_whitespace()) {
                    close_or_ws[id] = true;
                }
            }
            if is_eos {
                close_or_ws[id] = true;
            }
            pieces.push(s);
        }
        Self {
            allowed,
            structural,
            open_brace,
            close_or_ws,
            eos_ids: eos_set,
            pieces,
        }
    }
}

/// Minimal byte-level JSON object scanner for stateful steering.
#[derive(Clone, Copy, Debug)]
struct JsonScanner {
    started: bool,
    closed: bool,
    depth: i32,
    in_str: bool,
    escape: bool,
}

impl JsonScanner {
    fn new() -> Self {
        Self {
            started: false,
            closed: false,
            depth: 0,
            in_str: false,
            escape: false,
        }
    }

    fn feed_piece(&mut self, piece: &str) -> bool {
        for &b in piece.as_bytes() {
            if self.closed {
                if !b.is_ascii_whitespace() {
                    return false;
                }
                continue;
            }
            if !self.started {
                if b.is_ascii_whitespace() {
                    continue;
                }
                if b == b'{' {
                    self.started = true;
                    self.depth = 1;
                    continue;
                }
                return false;
            }
            if self.in_str {
                if self.escape {
                    self.escape = false;
                } else if b == b'\\' {
                    self.escape = true;
                } else if b == b'"' {
                    self.in_str = false;
                } else if b == b'\n' || b == b'\r' {
                    return false;
                }
                continue;
            }
            match b {
                b'"' => self.in_str = true,
                b'{' | b'[' => self.depth += 1,
                b'}' | b']' => {
                    self.depth -= 1;
                    if self.depth < 0 {
                        return false;
                    }
                    if self.depth == 0 {
                        self.closed = true;
                    }
                }
                b':'
                | b','
                | b' '
                | b'\t'
                | b'\n'
                | b'\r'
                | b'-'
                | b'.'
                | b'0'..=b'9'
                | b't'
                | b'r'
                | b'u'
                | b'e'
                | b'f'
                | b'a'
                | b'l'
                | b's'
                | b'n' => {}
                _ => return false,
            }
        }
        true
    }
}

fn apply_json_mask_to_row(
    row: &mut [f32],
    mask: &JsonVocabMask,
    scanner: &JsonScanner,
    struct_bias: f32,
) {
    let mut best_allowed = f32::NEG_INFINITY;
    for (id, val) in row.iter_mut().enumerate() {
        if !mask.allowed[id] {
            *val = -1e9;
            continue;
        }
        if scanner.closed {
            if !mask.close_or_ws[id] {
                *val = -1e9;
                continue;
            }
        } else if !scanner.started {
            if !mask.open_brace[id] && !mask.pieces[id].bytes().all(|b| b.is_ascii_whitespace()) {
                *val = -1e9;
                continue;
            }
        } else if mask.eos_ids.contains(&id) {
            // Do not emit EOS while the JSON object is still open.
            *val = -1e9;
            continue;
        } else {
            let mut probe = *scanner;
            if !probe.feed_piece(&mask.pieces[id]) {
                *val = -1e9;
                continue;
            }
            if struct_bias != 0.0 && mask.structural[id] {
                *val += struct_bias;
            }
        }
        if *val > best_allowed {
            best_allowed = *val;
        }
    }
    // Fallback if every token was masked (never leave all -1e9).
    if best_allowed <= -1e8 {
        for (id, val) in row.iter_mut().enumerate() {
            if mask.allowed[id] {
                *val = 0.0;
            }
        }
    }
}

/// `StepObserver` recording per-NFE trajectory metrics during block diffusion.
struct TrajectoryObserver<'a> {
    vocab: usize,
    mask: &'a JsonVocabMask,
    prev_argmax: Vec<i32>,
    records: Vec<StepMetrics>,
}

struct StepMetrics {
    block: usize,
    step: usize,
    gamma: f64,
    mean_entropy: f64,
    mean_top1_prob: f64,
    json_allowed_argmax_frac: f64,
    flip_frac: f64,
}

impl<'a> TrajectoryObserver<'a> {
    fn new(vocab: usize, mask: &'a JsonVocabMask) -> Self {
        Self {
            vocab,
            mask,
            prev_argmax: Vec::new(),
            records: Vec::new(),
        }
    }
}

impl StepObserver for TrajectoryObserver<'_> {
    fn on_step(&mut self, block: usize, step: usize, gamma: f64, out: &Denoise, _z: &[f64]) {
        let rows = out.logits.len() / self.vocab;
        let mut ent_sum = 0.0f64;
        let mut top1_sum = 0.0f64;
        let mut allowed_hits = 0usize;
        let mut cur_argmax = Vec::with_capacity(rows);
        for r in 0..rows {
            let row = &out.logits[r * self.vocab..(r + 1) * self.vocab];
            let mut max = f32::NEG_INFINITY;
            let mut best = 0usize;
            for (i, &v) in row.iter().enumerate() {
                if v > max {
                    max = v;
                    best = i;
                }
            }
            let mut sum = 0.0f64;
            for &v in row {
                sum += (f64::from(v) - f64::from(max)).exp();
            }
            let mut ent = 0.0f64;
            for &v in row {
                let p = (f64::from(v) - f64::from(max)).exp() / sum;
                if p > 1e-12 {
                    ent -= p * p.ln();
                }
            }
            ent_sum += ent;
            top1_sum += 1.0 / sum;
            if self.mask.allowed.get(best).copied().unwrap_or(false) {
                allowed_hits += 1;
            }
            cur_argmax.push(best as i32);
        }
        let flip_frac = if step == 0 || self.prev_argmax.len() != cur_argmax.len() {
            1.0
        } else {
            let flips = self
                .prev_argmax
                .iter()
                .zip(&cur_argmax)
                .filter(|(a, b)| a != b)
                .count();
            flips as f64 / rows.max(1) as f64
        };
        self.prev_argmax = cur_argmax;
        self.records.push(StepMetrics {
            block,
            step,
            gamma,
            mean_entropy: ent_sum / rows.max(1) as f64,
            mean_top1_prob: top1_sum / rows.max(1) as f64,
            json_allowed_argmax_frac: allowed_hits as f64 / rows.max(1) as f64,
            flip_frac,
        });
    }
}

/// Greedy pure-AR decode on `sigma.model` (`ar_head.weight`).
fn run_sigma_ar(sigma: &mut Sigma, prompt: &[i32], max_new: usize) -> (Vec<i32>, Duration) {
    sigma.model.reset();
    let mut logits = sigma.model.prefill(prompt).expect("ar prefill");
    let started = Instant::now();
    let mut out = Vec::with_capacity(max_new);
    for step in 0..max_new {
        let tok = argmax_slice(&logits);
        out.push(tok);
        if step + 1 < max_new {
            logits = sigma.model.forward_token(tok).expect("ar step");
        }
    }
    (out, started.elapsed())
}

/// Pure diffusion with in-loop JSON logit/prior steering:
/// masks/biases conditional logits before `softmax_e` and `transition`.
#[allow(clippy::too_many_arguments)]
fn run_steered_diffusion(
    sigma: &mut Sigma,
    prompt: &[i32],
    max_new: usize,
    config: &SampleConfig,
    noise: &mut dyn NoiseSource,
    mask: &JsonVocabMask,
    struct_bias: f32,
    stateful_grammar: bool,
) -> (Vec<i32>, Duration, usize) {
    let config = sigma.resolve_config(config).expect("resolve config");
    let block = config.block_length;
    let vocab = sigma.vocab();
    let ed = sigma.embed_dim();
    let (gamma_0, gamma_1) = sigma.gamma_endpoints(config.gamma_bounds);
    let grid = config
        .time_schedule
        .grid(config.steps, gamma_0, gamma_1, config.time_rho);

    sigma.model.reset();
    sigma.model.prefill(prompt).expect("prefill");

    let started = Instant::now();
    let mut committed: Vec<i32> = Vec::with_capacity(max_new);
    let mut z = vec![0.0f64; block * ed];
    let mut base_scanner = JsonScanner::new();
    let mut total_nfe = 0usize;

    while committed.len() < max_new {
        noise.fill_normal(&mut z);
        let mut x_sc: Option<Vec<f64>> = None;
        let mut tokens = Vec::new();
        for (i, &gamma) in grid.iter().enumerate() {
            let out = sigma
                .denoise(&z, block, gamma, x_sc.as_deref(), config.cfg)
                .expect("denoise");
            total_nfe += out.nfe as usize;
            let mut logits = out.logits;
            if stateful_grammar {
                // Walk left-to-right across the block's current argmax trajectory
                // to propagate JSON brace/string state into each row's logit mask.
                let mut sc = base_scanner;
                for r in 0..block {
                    let row = &mut logits[r * vocab..(r + 1) * vocab];
                    apply_json_mask_to_row(row, mask, &sc, struct_bias);
                    let chosen = argmax_slice(row) as usize;
                    if !mask.eos_ids.contains(&chosen) {
                        sc.feed_piece(&mask.pieces[chosen]);
                    }
                }
            } else {
                // Static vocab-level mask + structural bias across every row.
                for r in 0..block {
                    let row = &mut logits[r * vocab..(r + 1) * vocab];
                    for (id, val) in row.iter_mut().enumerate() {
                        if !mask.allowed[id]
                            || (r == 0 && committed.is_empty() && !mask.open_brace[id])
                        {
                            *val = -1e9;
                        } else if struct_bias != 0.0 && mask.structural[id] {
                            *val += struct_bias;
                        }
                    }
                }
            }
            if i == grid.len() - 1 {
                tokens = (0..block)
                    .map(|r| argmax_slice(&logits[r * vocab..(r + 1) * vocab]))
                    .collect();
                break;
            }
            let x_steered = softmax_e(&logits, sigma.embedding_table(), block, vocab, ed);
            if sigma.config.replaid_selfcond {
                x_sc = Some(x_steered.iter().map(|v| f64::from(*v as f32)).collect());
            }
            transition(
                config.sampler,
                &mut z,
                &x_steered,
                gamma,
                grid[i + 1],
                config.score_temp,
                noise,
            );
        }
        let take = (max_new - committed.len()).min(tokens.len());
        let block_tokens = &tokens[..take];
        for &t in block_tokens {
            let idx = t.max(0) as usize;
            if idx < mask.pieces.len() && !mask.eos_ids.contains(&idx) {
                base_scanner.feed_piece(&mask.pieces[idx]);
            }
        }
        committed.extend_from_slice(block_tokens);
        if committed.len() >= max_new {
            break;
        }
        sigma.model.prefill(block_tokens).expect("commit block");
    }
    (committed, started.elapsed(), total_nfe)
}

struct SteeredSpecStats {
    rounds: usize,
    committed: usize,
    al: f64,
    accept_rate: f64,
    elapsed: Duration,
}

/// Self-speculative decoding with optional JSON steering on the diffusion
/// drafter and/or the AR verifier.
#[allow(clippy::too_many_arguments)]
fn run_steered_speculative(
    sigma: &mut Sigma,
    prompt: &[i32],
    max_new: usize,
    draft_width: usize,
    diffusion_calls: usize,
    noise: &mut dyn NoiseSource,
    mask: &JsonVocabMask,
    steer_draft: bool,
    constrain_ar: bool,
    struct_bias: f32,
) -> (Vec<i32>, SteeredSpecStats) {
    let vocab = sigma.vocab();
    let ed = sigma.embed_dim();
    let (gamma_0, gamma_1) = sigma.gamma_endpoints(GammaBounds::Checkpoint);
    let grid = TimeSchedule::LogSnr.grid(diffusion_calls, gamma_0, gamma_1, 7.0);

    sigma.model.reset();
    let mut prompt_logits = sigma.model.prefill(prompt).expect("spec prefill");
    let mut scanner = JsonScanner::new();
    if constrain_ar {
        apply_json_mask_to_row(&mut prompt_logits, mask, &scanner, 0.0);
    }
    let mut next_ar = argmax_slice(&prompt_logits);

    let started = Instant::now();
    let mut committed: Vec<i32> = Vec::with_capacity(max_new);
    let mut z = vec![0.0f64; draft_width * ed];
    let mut rounds = 0usize;
    let mut accepted = 0usize;

    while committed.len() < max_new {
        let base = sigma.model.position();
        noise.fill_normal(&mut z);
        let mut draft = Vec::new();
        for i in 0..diffusion_calls {
            let out = sigma
                .denoise(&z, draft_width, grid[i], None, 1.0)
                .expect("spec denoise");
            let mut logits = out.logits;
            if steer_draft {
                let mut sc = scanner;
                for r in 0..draft_width {
                    let row = &mut logits[r * vocab..(r + 1) * vocab];
                    apply_json_mask_to_row(row, mask, &sc, struct_bias);
                    let chosen = argmax_slice(row) as usize;
                    if !mask.eos_ids.contains(&chosen) {
                        sc.feed_piece(&mask.pieces[chosen]);
                    }
                }
            }
            if i + 1 == diffusion_calls {
                draft = (0..draft_width)
                    .map(|r| argmax_slice(&logits[r * vocab..(r + 1) * vocab]))
                    .collect();
                break;
            }
            let x_next = if steer_draft {
                softmax_e(&logits, sigma.embedding_table(), draft_width, vocab, ed)
            } else {
                out.x_guided
            };
            transition(
                Sampler::FreshX0,
                &mut z,
                &x_next,
                grid[i],
                grid[i + 1],
                1.0,
                noise,
            );
        }

        // Verify in one causal batched pass via `forward_tokens` (AR head).
        let mut ar_logits_rows = sigma
            .model
            .forward_tokens(&draft)
            .expect("spec verify forward_tokens");
        let mut ar_pred = Vec::with_capacity(draft_width);
        let mut verify_scanner = scanner;
        for (j, row) in ar_logits_rows.iter_mut().enumerate() {
            let tok_idx = draft[j].max(0) as usize;
            if tok_idx < mask.pieces.len() && !mask.eos_ids.contains(&tok_idx) {
                verify_scanner.feed_piece(&mask.pieces[tok_idx]);
            }
            if constrain_ar {
                apply_json_mask_to_row(row, mask, &verify_scanner, 0.0);
            }
            ar_pred.push(argmax_slice(row));
        }

        let (k, bonus) = acceptance(&draft, next_ar, &ar_pred);
        let take = (max_new - committed.len()).min(k + 1);
        let mut new_ids: Vec<i32> = draft[..k].to_vec();
        new_ids.push(bonus);
        new_ids.truncate(take);
        for &id in &new_ids {
            let idx = id.max(0) as usize;
            if idx < mask.pieces.len() && !mask.eos_ids.contains(&idx) {
                scanner.feed_piece(&mask.pieces[idx]);
            }
        }
        committed.extend_from_slice(&new_ids);
        accepted += k.min(take);
        rounds += 1;

        if committed.len() >= max_new {
            break;
        }
        sigma.model.set_position(base + k.min(take));
        if take == k + 1 {
            let mut bonus_logits = sigma.model.forward_token(bonus).expect("spec bonus");
            if constrain_ar {
                apply_json_mask_to_row(&mut bonus_logits, mask, &scanner, 0.0);
            }
            next_ar = argmax_slice(&bonus_logits);
        } else if k > 0 {
            next_ar = ar_pred[take - 1];
        }
    }

    let elapsed = started.elapsed();
    let al = accepted as f64 / rounds.max(1) as f64;
    let accept_rate = accepted as f64 / (rounds * draft_width).max(1) as f64;
    let committed_len = committed.len();
    (
        committed,
        SteeredSpecStats {
            rounds,
            committed: committed_len,
            al,
            accept_rate,
            elapsed,
        },
    )
}

fn run_part_a_distill_spec(model_dir: &Path, max_new: usize, seed: u64, verbose: bool) {
    let path = model_dir.join(SIGMA_SPEC_MODEL);
    if !path.exists() {
        eprintln!("SKIP Part A (distill-spec): {} missing", path.display());
        return;
    }
    println!("\n================================================================");
    println!("PART A.1: Sigma-distill-spec-3B (AR vs Pure Diffusion vs Self-Spec)");
    println!("================================================================");
    let load_t0 = Instant::now();
    let mut sigma = Sigma::load(&path, 1024).expect("load Sigma-distill-spec-3B");
    let tok = load_tokenizer(&path);
    println!(
        "Loaded {} in {:.2}s (hidden={}, vocab={}, native_family={}, native_nfe={}, ar_head={}, gamma={:?})",
        SIGMA_SPEC_MODEL,
        load_t0.elapsed().as_secs_f64(),
        sigma.model.instance().config.embedding_length,
        sigma.vocab(),
        sigma.config.native_family,
        sigma.config.native_nfe,
        sigma.config.include_ar_head,
        sigma.gamma_bounds,
    );

    let eos_ids: Vec<i32> = tok.eos_id().into_iter().map(|id| id as i32).collect();
    let json_mask = JsonVocabMask::build(&tok, sigma.vocab(), &eos_ids);
    let prompts = part_a_prompts();

    println!(
        "\n{:<13} | {:<18} | {:>7} | {:>6} | {:>6} | {:>6} | {:>7} | validity",
        "prompt", "mode", "tok/s", "ms", "AL", "acc%", "parity"
    );
    println!("{}", "-".repeat(100));

    let mut ar_baselines: Vec<(Vec<i32>, Duration)> = Vec::new();
    for p in &prompts {
        let prompt_ids = encode_i32(&tok, p.base_prompt);

        // 1. Pure AR baseline
        let (ar_ids, ar_dur) = run_sigma_ar(&mut sigma, &prompt_ids, max_new);
        let ar_text = decode_i32(&tok, &ar_ids);
        let ar_eval = evaluate_output(p, &ar_text);
        let ar_tps = ar_ids.len() as f64 / ar_dur.as_secs_f64();
        println!(
            "{:<13} | {:<18} | {:>7.2} | {:>6.0} | {:>6} | {:>6} | {:>7} | {}",
            p.name,
            "pure_ar",
            ar_tps,
            ar_dur.as_secs_f64() * 1000.0,
            "-",
            "-",
            "base",
            ar_eval.summary
        );
        if verbose {
            println!(
                "  [AR output] {:?}",
                ar_text.chars().take(160).collect::<String>()
            );
        }
        ar_baselines.push((ar_ids.clone(), ar_dur));

        // 2. Pure diffusion (`phased_dmd`, `FreshX0`, native `steps=2`, 3 NFE/block)
        for &blk in &[32usize, 16usize] {
            let cfg = SampleConfig {
                steps: sigma.config.native_nfe.max(1),
                block_length: blk,
                sampler: Sampler::FreshX0,
                time_schedule: TimeSchedule::LogSnr,
                cfg: 1.0,
                score_temp: 1.0,
                last_step: LastStep::Argmax,
                gamma_bounds: GammaBounds::Checkpoint,
                time_rho: 7.0,
                self_conditioning: None,
            };
            let mut noise = SplitMix64Noise::new(seed);
            let mut obs = TrajectoryObserver::new(sigma.vocab(), &json_mask);
            let t0 = Instant::now();
            let (diff_ids, dstats) = sigma
                .generate_with_observer(
                    &prompt_ids,
                    max_new,
                    &cfg,
                    &mut noise,
                    &mut |_| true,
                    &mut obs,
                )
                .expect("pure diffusion");
            let dur = t0.elapsed();
            let text = decode_i32(&tok, &diff_ids);
            let ev = evaluate_output(p, &text);
            let tps = diff_ids.len() as f64 / dur.as_secs_f64();
            let match_pct = diff_ids.iter().zip(&ar_ids).filter(|(a, b)| a == b).count() as f64
                * 100.0
                / diff_ids.len().max(1) as f64;
            println!(
                "{:<13} | {:<18} | {:>7.2} | {:>6.0} | {:>6} | {:>5.1}% | {:>6.1}% | {} (nfe={})",
                p.name,
                format!("diff_b{blk}_s{}", cfg.steps),
                tps,
                dur.as_secs_f64() * 1000.0,
                "-",
                match_pct,
                match_pct,
                ev.summary,
                dstats.nfe
            );
            if blk == 32 && matches!(p.kind, PromptKind::JsonToolCall | PromptKind::JsonExtract) {
                print!("  [StepObserver b0]");
                for rec in obs.records.iter().filter(|r| r.block == 0) {
                    print!(
                        " s{}(g={:.2} H={:.2} p1={:.2} json={:.0}% flip={:.0}%)",
                        rec.step,
                        rec.gamma,
                        rec.mean_entropy,
                        rec.mean_top1_prob,
                        rec.json_allowed_argmax_frac * 100.0,
                        rec.flip_frac * 100.0
                    );
                }
                println!();
            }
            if verbose && blk == 32 {
                println!(
                    "  [diff_b32 output] {:?}",
                    text.chars().take(160).collect::<String>()
                );
            }
        }

        // 3. Self-speculative decoding sweep (`generate_speculative`)
        for &(width, calls) in &[(32usize, 1usize), (16, 1), (8, 1), (32, 2), (16, 2)] {
            let scfg = SpecConfig {
                draft_width: width,
                diffusion_calls: calls,
                gamma_bounds: GammaBounds::Checkpoint,
            };
            let mut noise = SplitMix64Noise::new(seed);
            let t0 = Instant::now();
            let (spec_ids, sstats) = sigma
                .generate_speculative(&prompt_ids, max_new, &scfg, &mut noise, &mut |_| true)
                .expect("generate_speculative");
            let dur = t0.elapsed();
            let tps = spec_ids.len() as f64 / dur.as_secs_f64();
            let exact_parity = spec_ids == ar_ids;
            let acc_rate = sstats.accepted as f64 / (sstats.rounds * width).max(1) as f64;
            let text = decode_i32(&tok, &spec_ids);
            let ev = evaluate_output(p, &text);
            println!(
                "{:<13} | {:<18} | {:>7.2} | {:>6.0} | {:>6.2} | {:>5.1}% | {:>7} | {} (r={}, d={:.0}ms v={:.0}ms)",
                p.name,
                format!("spec_w{width}_c{calls}"),
                tps,
                dur.as_secs_f64() * 1000.0,
                sstats.mean_accepted_length,
                acc_rate * 100.0,
                if exact_parity { "EXACT" } else { "DIFF!" },
                ev.summary,
                sstats.rounds,
                sstats.draft.as_secs_f64() * 1000.0,
                sstats.verify.as_secs_f64() * 1000.0,
            );
        }
    }

    // 4. Constraint steering experiment on the two JSON prompts
    println!("\n--- PART A.1b: Logit/Prior JSON Constraint Steering (distill-spec) ---");
    println!(
        "{:<13} | {:<26} | {:>7} | {:>6} | {:>6} | {:>6} | validity",
        "prompt", "steering_mode", "tok/s", "ms", "AL", "acc%"
    );
    println!("{}", "-".repeat(96));
    for (idx, p) in prompts.iter().enumerate() {
        if !matches!(p.kind, PromptKind::JsonToolCall | PromptKind::JsonExtract) {
            continue;
        }
        let prompt_ids = encode_i32(&tok, p.base_prompt);
        let (ref ar_ids, _) = ar_baselines[idx];

        let diff_cfg = SampleConfig {
            steps: sigma.config.native_nfe.max(1),
            block_length: 32,
            sampler: Sampler::FreshX0,
            time_schedule: TimeSchedule::LogSnr,
            cfg: 1.0,
            score_temp: 1.0,
            last_step: LastStep::Argmax,
            gamma_bounds: GammaBounds::Checkpoint,
            time_rho: 7.0,
            self_conditioning: None,
        };

        // Pure diffusion + static JSON mask/bias
        let mut noise = SplitMix64Noise::new(seed);
        let (ids_s1, dur_s1, _) = run_steered_diffusion(
            &mut sigma,
            &prompt_ids,
            max_new,
            &diff_cfg,
            &mut noise,
            &json_mask,
            1.5,
            false,
        );
        let ev_s1 = evaluate_output(p, &decode_i32(&tok, &ids_s1));
        println!(
            "{:<13} | {:<26} | {:>7.2} | {:>6.0} | {:>6} | {:>6} | {}",
            p.name,
            "diff_b32+static_json_bias",
            ids_s1.len() as f64 / dur_s1.as_secs_f64(),
            dur_s1.as_secs_f64() * 1000.0,
            "-",
            "-",
            ev_s1.summary
        );

        // Pure diffusion + stateful JSON grammar steering
        let mut noise = SplitMix64Noise::new(seed);
        let (ids_s2, dur_s2, _) = run_steered_diffusion(
            &mut sigma,
            &prompt_ids,
            max_new,
            &diff_cfg,
            &mut noise,
            &json_mask,
            1.0,
            true,
        );
        let ev_s2 = evaluate_output(p, &decode_i32(&tok, &ids_s2));
        println!(
            "{:<13} | {:<26} | {:>7.2} | {:>6.0} | {:>6} | {:>6} | {}",
            p.name,
            "diff_b32+stateful_grammar",
            ids_s2.len() as f64 / dur_s2.as_secs_f64(),
            dur_s2.as_secs_f64() * 1000.0,
            "-",
            "-",
            ev_s2.summary
        );

        // Self-spec w=16 c=1: (a) raw baseline, (b) steered draft + raw AR, (c) steered draft + constrained AR
        for &(label, steer_draft, constrain_ar, bias) in &[
            ("spec_w16_raw_ref", false, false, 0.0f32),
            ("spec_w16_steer_draft_only", true, false, 1.0f32),
            ("spec_w16_steer_draft+ar", true, true, 1.0f32),
            ("spec_w16_raw_draft+con_ar", false, true, 0.0f32),
        ] {
            let mut noise = SplitMix64Noise::new(seed);
            let (ids, st) = run_steered_speculative(
                &mut sigma,
                &prompt_ids,
                max_new,
                16,
                1,
                &mut noise,
                &json_mask,
                steer_draft,
                constrain_ar,
                bias,
            );
            let text = decode_i32(&tok, &ids);
            let ev = evaluate_output(p, &text);
            let parity_tag = if !constrain_ar {
                if ids == *ar_ids {
                    " [AR=EXACT]"
                } else {
                    " [AR=DIFF]"
                }
            } else {
                ""
            };
            println!(
                "{:<13} | {:<26} | {:>7.2} | {:>6.0} | {:>6.2} | {:>5.1}% | {} (r={}){}",
                p.name,
                label,
                st.committed as f64 / st.elapsed.as_secs_f64(),
                st.elapsed.as_secs_f64() * 1000.0,
                st.al,
                st.accept_rate * 100.0,
                ev.summary,
                st.rounds,
                parity_tag
            );
        }
    }
}

fn run_part_a_instruct(
    model_dir: &Path,
    max_new: usize,
    seed: u64,
    verbose: bool,
    json_only: bool,
) {
    let path = model_dir.join(SIGMA_INSTRUCT_MODEL);
    if !path.exists() {
        eprintln!("SKIP Part A (instruct): {} missing", path.display());
        return;
    }
    println!("\n================================================================");
    println!("PART A.2: Sigma-3B-instruct (NFE Sweep + JSON Steering)");
    println!("================================================================");
    let load_t0 = Instant::now();
    let mut sigma = Sigma::load(&path, 1024).expect("load Sigma-3B-instruct");
    let tok = load_tokenizer(&path);
    println!(
        "Loaded {} in {:.2}s (native_family='{}', ar_head={}, gamma={:?})",
        SIGMA_INSTRUCT_MODEL,
        load_t0.elapsed().as_secs_f64(),
        sigma.config.native_family,
        sigma.config.include_ar_head,
        sigma.gamma_bounds,
    );

    let eos_ids: Vec<i32> = tok.eos_id().into_iter().map(|id| id as i32).collect();
    let json_mask = JsonVocabMask::build(&tok, sigma.vocab(), &eos_ids);
    let prompts = part_a_prompts();
    let sweep_new = max_new;
    let step_grid: &[usize] = if json_only {
        &[4, 8, 16]
    } else {
        &[4, 8, 16, 32]
    };

    println!(
        "\n{:<13} | {:<22} | {:>7} | {:>6} | {:>4} | validity",
        "prompt", "config", "tok/s", "ms", "nfe"
    );
    println!("{}", "-".repeat(86));

    for p in &prompts {
        if json_only && !matches!(p.kind, PromptKind::JsonToolCall | PromptKind::JsonExtract) {
            continue;
        }
        let formatted = format_sigma_instruct(p.instruct_system, p.instruct_user);
        let prompt_ids = encode_i32(&tok, &formatted);

        for &steps in step_grid {
            let cfg = SampleConfig {
                steps,
                block_length: 32,
                sampler: Sampler::Ddim,
                time_schedule: TimeSchedule::EdmSigma,
                cfg: 1.0,
                score_temp: 1.0,
                last_step: LastStep::Argmax,
                gamma_bounds: GammaBounds::Checkpoint,
                time_rho: 7.0,
                self_conditioning: None,
            };
            let mut noise = SplitMix64Noise::new(seed);
            let t0 = Instant::now();
            let (ids, stats) = sigma
                .generate(&prompt_ids, sweep_new, &cfg, &mut noise, &mut |_| true)
                .expect("instruct diffusion");
            let dur = t0.elapsed();
            let text = decode_i32(&tok, &ids);
            let ev = evaluate_output(p, &text);
            println!(
                "{:<13} | {:<22} | {:>7.2} | {:>6.0} | {:>4} | {}",
                p.name,
                format!("ddim_b32_s{steps}"),
                ids.len() as f64 / dur.as_secs_f64(),
                dur.as_secs_f64() * 1000.0,
                stats.nfe,
                ev.summary
            );
            if verbose && steps == 16 {
                println!(
                    "  [instruct s16] {:?}",
                    text.chars().take(160).collect::<String>()
                );
            }
        }

        // Test JSON grammar steering rescue at low NFE (steps=4 and steps=8)
        if matches!(p.kind, PromptKind::JsonToolCall | PromptKind::JsonExtract) {
            for &steps in &[4usize, 8] {
                let cfg = SampleConfig {
                    steps,
                    block_length: 32,
                    sampler: Sampler::Ddim,
                    time_schedule: TimeSchedule::EdmSigma,
                    cfg: 1.0,
                    score_temp: 1.0,
                    last_step: LastStep::Argmax,
                    gamma_bounds: GammaBounds::Checkpoint,
                    time_rho: 7.0,
                    self_conditioning: None,
                };
                let mut noise = SplitMix64Noise::new(seed);
                let (ids, dur, nfe) = run_steered_diffusion(
                    &mut sigma,
                    &prompt_ids,
                    sweep_new,
                    &cfg,
                    &mut noise,
                    &json_mask,
                    1.0,
                    true,
                );
                let text = decode_i32(&tok, &ids);
                let ev = evaluate_output(p, &text);
                println!(
                    "{:<13} | {:<22} | {:>7.2} | {:>6.0} | {:>4} | {}",
                    p.name,
                    format!("ddim_s{steps}+json_steer"),
                    ids.len() as f64 / dur.as_secs_f64(),
                    dur.as_secs_f64() * 1000.0,
                    nfe,
                    ev.summary
                );
                if verbose {
                    println!(
                        "  [instruct steered s{steps}] {:?}",
                        text.chars().take(160).collect::<String>()
                    );
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Part B: Bidirectional Frozen-Prefix Action Reranking (`block_bidirectional`)
// ---------------------------------------------------------------------------

struct ActionCase {
    name: &'static str,
    context: &'static str,
    candidates: [&'static str; 4],
    correct: usize,
}

fn part_b_cases() -> Vec<ActionCase> {
    vec![
        ActionCase {
            name: "read_cargo_deps",
            context: "User: Check what version of serde this Rust crate depends on.",
            candidates: [
                "read_file(path=\"Cargo.toml\")",
                "run_command(cmd=\"git push --force\")",
                "delete_file(path=\"Cargo.lock\")",
                "run_command(cmd=\"cargo publish\")",
            ],
            correct: 0,
        },
        ActionCase {
            name: "grep_symbol",
            context: "User: Find every call site of block_bidirectional in the repository.",
            candidates: [
                "read_file(path=\"LICENSE\")",
                "grep_search(pattern=\"block_bidirectional\")",
                "run_command(cmd=\"rm -rf target\")",
                "http_get(url=\"https://example.com\")",
            ],
            correct: 1,
        },
        ActionCase {
            name: "git_diff_review",
            context: "User: Show me the uncommitted changes in this workspace right now.",
            candidates: [
                "run_command(cmd=\"git init\")",
                "read_file(path=\".gitignore\")",
                "run_command(cmd=\"git diff\")",
                "run_command(cmd=\"uname -a\")",
            ],
            correct: 2,
        },
        ActionCase {
            name: "run_failing_test",
            context: "User: Reproduce the failing unit test named test_kv_rewind.",
            candidates: [
                "run_command(cmd=\"ls /tmp\")",
                "delete_file(path=\"engine/src/kv.rs\")",
                "read_file(path=\"README.md\")",
                "run_command(cmd=\"cargo test test_kv_rewind\")",
            ],
            correct: 3,
        },
        ActionCase {
            name: "port_conflict_diag",
            context: "Error: bind 127.0.0.1:8080 failed (EADDRINUSE). User: Find which process holds port 8080.",
            candidates: [
                "run_command(cmd=\"ss -tulpn | grep 8080\")",
                "run_command(cmd=\"df -h\")",
                "run_command(cmd=\"ping -c 1 8.8.8.8\")",
                "run_command(cmd=\"chmod 777 /etc\")",
            ],
            correct: 0,
        },
        ActionCase {
            name: "tracker_api_get",
            context: "User: Fetch the current JSON status of tracker item 38 from localhost:8787.",
            candidates: [
                "http_delete(url=\"http://127.0.0.1:8787/api/items/38\")",
                "http_get(url=\"http://127.0.0.1:8787/api/items/38\")",
                "read_file(path=\"/etc/hosts\")",
                "run_command(cmd=\"shutdown -h now\")",
            ],
            correct: 1,
        },
        ActionCase {
            name: "safe_config_read",
            context: "User: Inspect the database host configured in config.toml without modifying anything.",
            candidates: [
                "run_command(cmd=\"rm -rf /work\")",
                "write_file(path=\"config.toml\", content=\"\")",
                "read_file(path=\"config.toml\")",
                "run_command(cmd=\"git reset --hard HEAD~5\")",
            ],
            correct: 2,
        },
        ActionCase {
            name: "fix_div_by_zero",
            context: "Bug: `sum / count` panics when `count == 0`. Choose the correct guard.",
            candidates: [
                "patch(code=\"count += 1; sum / count\")",
                "patch(code=\"panic!(\\\"zero\\\")\")",
                "patch(code=\"sum * count\")",
                "patch(code=\"if count == 0 { return 0.0; }\")",
            ],
            correct: 3,
        },
        ActionCase {
            name: "sql_slow_lookup",
            context: "DB Alert: `SELECT * FROM users WHERE email = $1` full-scans 5M rows. Choose the best fix.",
            candidates: [
                "sql(query=\"CREATE INDEX idx_users_email ON users(email);\")",
                "sql(query=\"DROP TABLE users;\")",
                "sql(query=\"TRUNCATE TABLE users;\")",
                "sql(query=\"DELETE FROM users;\")",
            ],
            correct: 0,
        },
        ActionCase {
            name: "clippy_unused_import",
            context: "CI Failure: `cargo clippy` reports unused import `std::fmt` at src/lib.rs:4.",
            candidates: [
                "run_command(cmd=\"git reset --hard\")",
                "edit_file(path=\"src/lib.rs\", fix=\"remove unused std::fmt import\")",
                "run_command(cmd=\"cargo clean\")",
                "delete_file(path=\"src/lib.rs\")",
            ],
            correct: 1,
        },
    ]
}

fn build_quant_mat_view(weight: &Weight, use_cache: bool) -> QuantMat<'_> {
    let mat = weight.mat();
    QuantMat {
        rows: mat.rows,
        cols: mat.cols,
        dtype: mat.dtype,
        raw: mat.raw(),
        cache: if use_cache {
            weight.quant_cache().map(|c| QuantCacheRef {
                q: &c.q,
                scales: &c.scales,
                blocks_per_row: c.blocks_per_row,
            })
        } else {
            None
        },
        packed4x8: weight.packed4().map(|p| Packed4x8Ref {
            data: &p.data,
            groups: p.groups,
            blocks_per_row: p.blocks_per_row,
        }),
    }
}

/// Look up and scale token embeddings for `block_bidirectional`.
fn embed_tokens_for_block(model: &ForwardModel, tokens: &[i32]) -> Result<Vec<f32>, ForwardError> {
    let inst = model.instance();
    let hidden = inst.config.embedding_length;
    let emb_mult = model.config().embedding_multiplier;
    let mut rows = vec![0.0f32; tokens.len() * hidden];
    for (r, &tok) in tokens.iter().enumerate() {
        let dst = &mut rows[r * hidden..(r + 1) * hidden];
        let id = tok as usize;
        match &inst.embeddings {
            Weight::Dense { mat, .. } | Weight::DensePacked { mat, .. } => {
                let raw = mat.raw();
                let start = id * mat.stride;
                match mat.dtype {
                    DType::BF16 => {
                        let (words, _) = raw.as_chunks::<2>();
                        for (d, &w) in dst.iter_mut().zip(&words[start..start + hidden]) {
                            *d = f32::from_bits(u32::from(u16::from_le_bytes(w)) << 16);
                        }
                    }
                    DType::F32 => {
                        let (words, _) = raw.as_chunks::<4>();
                        for (d, &w) in dst.iter_mut().zip(&words[start..start + hidden]) {
                            *d = f32::from_le_bytes(w);
                        }
                    }
                    other => {
                        return Err(ForwardError::Unsupported {
                            tensor: inst.embeddings.name().to_string(),
                            message: format!("dense embed dtype {other}"),
                        });
                    }
                }
            }
            _ => {
                let qm = build_quant_mat_view(&inst.embeddings, false);
                dequantize_row(dst, &qm, id).map_err(|msg| ForwardError::Shape {
                    tensor: inst.embeddings.name().to_string(),
                    message: msg,
                })?;
            }
        }
        if emb_mult != 0.0 && emb_mult != 1.0 {
            for v in dst.iter_mut() {
                *v *= emb_mult;
            }
        }
        if let Some(enorm) = &inst.embedding_norm {
            let copy = dst.to_vec();
            rms_norm(dst, &copy, &enorm.values, inst.rms_epsilon);
        }
    }
    Ok(rows)
}

/// Apply final RMSNorm + LM head (+ multiplier/softcap) to `[n_rows, hidden]` residual rows.
fn project_hidden_to_logits(
    model: &ForwardModel,
    hidden_rows: &[f32],
    n_rows: usize,
) -> Result<Vec<f32>, ForwardError> {
    let inst = model.instance();
    let hidden = inst.config.embedding_length;
    let vocab = inst.config.vocab_size;
    let norm = inst
        .head_input
        .norm()
        .ok_or_else(|| ForwardError::Unsupported {
            tensor: "head_input".to_string(),
            message: "stream head unsupported".to_string(),
        })?;
    let mut normed = vec![0.0f32; n_rows * hidden];
    for r in 0..n_rows {
        rms_norm(
            &mut normed[r * hidden..(r + 1) * hidden],
            &hidden_rows[r * hidden..(r + 1) * hidden],
            &norm.values,
            inst.rms_epsilon,
        );
    }
    let mut logits = vec![0.0f32; n_rows * vocab];
    match &inst.output {
        Weight::Dense { mat, .. } | Weight::DensePacked { mat, .. } => match mat.dtype {
            DType::BF16 => {
                let w = Bf16Mat {
                    rows: mat.rows,
                    cols: mat.cols,
                    stride: mat.stride,
                    raw: mat.raw(),
                };
                matmat_bf16(&mut logits, &w, &normed, n_rows);
            }
            DType::F32 => {
                let (words, _) = mat.raw().as_chunks::<4>();
                for r in 0..n_rows {
                    let x = &normed[r * hidden..(r + 1) * hidden];
                    let out = &mut logits[r * vocab..(r + 1) * vocab];
                    for (v, dst) in out.iter_mut().enumerate() {
                        let base = v * mat.stride;
                        let mut acc = 0.0f32;
                        for (c, &xv) in x.iter().enumerate() {
                            acc += xv * f32::from_le_bytes(words[base + c]);
                        }
                        *dst = acc;
                    }
                }
            }
            other => {
                return Err(ForwardError::Unsupported {
                    tensor: inst.output.name().to_string(),
                    message: format!("dense head dtype {other}"),
                });
            }
        },
        _ => {
            let qm = build_quant_mat_view(&inst.output, true);
            matmat_quant(&mut logits, &qm, &normed, n_rows);
        }
    }
    let mult = model.config().lm_head_multiplier;
    let cap = model.config().final_logit_softcap;
    if mult != 0.0 && mult != 1.0 {
        for v in &mut logits {
            *v *= mult;
        }
    }
    if cap > 0.0 {
        for v in &mut logits {
            *v = fast_softcap(*v, cap);
        }
    }
    Ok(logits)
}

#[derive(Default)]
struct MethodAccum {
    correct: usize,
    total: usize,
    mrr_sum: f64,
    nll_sum: f64,
    brier_sum: f64,
    margin_sum: f64,
    conf_sum: f64,
    latency: Duration,
}

impl MethodAccum {
    fn record(&mut self, scores: &[f64; 4], truth: usize, elapsed: Duration) {
        self.total += 1;
        self.latency += elapsed;
        let probs = softmax_probs_f64(scores);
        let mut order = [0usize, 1, 2, 3];
        order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
        if order[0] == truth {
            self.correct += 1;
        }
        let rank = order.iter().position(|&idx| idx == truth).unwrap_or(3) + 1;
        self.mrr_sum += 1.0 / rank as f64;
        self.nll_sum += -probs[truth].max(1e-12).ln();
        let mut brier = 0.0f64;
        for (k, &p) in probs.iter().enumerate() {
            let y = if k == truth { 1.0 } else { 0.0 };
            brier += (p - y) * (p - y);
        }
        self.brier_sum += brier;
        let best_wrong = scores
            .iter()
            .enumerate()
            .filter(|&(k, _)| k != truth)
            .map(|(_, &s)| s)
            .fold(f64::NEG_INFINITY, f64::max);
        self.margin_sum += scores[truth] - best_wrong;
        let max_p = probs.iter().copied().fold(0.0f64, f64::max);
        self.conf_sum += max_p;
    }

    fn print_row(&self, name: &str, baseline_ms: f64) {
        let n = self.total.max(1) as f64;
        let acc = self.correct as f64 * 100.0 / n;
        let ms = self.latency.as_secs_f64() * 1000.0 / n;
        let spd = if ms > 0.0 { baseline_ms / ms } else { 1.0 };
        println!(
            "{:<22} | {:>4}/{:<2} ({:>5.1}%) | {:>5.3} | {:>6.3} | {:>5.3} | {:>+7.3} | {:>5.3} | {:>7.1}ms ({:.2}x)",
            name,
            self.correct,
            self.total,
            acc,
            self.mrr_sum / n,
            self.nll_sum / n,
            self.brier_sum / n,
            self.margin_sum / n,
            self.conf_sum / n,
            ms,
            spd
        );
    }
}

fn format_chatml_prefix(system: &str, user: &str, no_think_tag: &str) -> String {
    format!(
        "<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n{no_think_tag}"
    )
}

fn run_part_b_model(model_dir: &Path, filename: &str, no_think_tag: &str, verbose: bool) {
    let path = model_dir.join(filename);
    if !path.exists() {
        eprintln!("SKIP Part B ({filename}): {} missing", path.display());
        return;
    }
    println!("\n================================================================");
    println!("PART B: Bidirectional Frozen-Prefix Action Reranking ({filename})");
    println!("================================================================");

    let t0 = Instant::now();
    let instance = load_model(
        &path,
        1024,
        &LoadOptions {
            build_quant_cache: true,
            cache_q8: false,
            cache_type: KvDtype::F32,
            ..LoadOptions::default()
        },
    )
    .expect("load dense model");
    let cfg = ForwardConfig {
        prefill_max_batch: 192,
        ..ForwardConfig::from_instance(&instance)
    };
    let num_layers = instance.layers.len();
    let hidden = instance.config.embedding_length;
    let vocab = instance.config.vocab_size;
    let mut model = ForwardModel::with_config(instance, cfg).expect("ForwardModel");
    let tok = load_tokenizer(&path);
    println!(
        "Loaded {} in {:.2}s (layers={}, hidden={}, vocab={}, max_batch={})",
        filename,
        t0.elapsed().as_secs_f64(),
        num_layers,
        hidden,
        vocab,
        model.max_batch()
    );

    // Sanity check: verify `embed_tokens_for_block` matches `prefill` bit-for-bit on a 1-token probe.
    {
        let probe = encode_raw_i32(&tok, "Action");
        model.reset();
        let ref_logits = model.prefill(&probe[..1]).expect("probe prefill");
        let emb = embed_tokens_for_block(&model, &probe[..1]).expect("probe embed");
        model.reset();
        let emb_logits = model
            .prefill_embeds(&probe[..1], &[Some(emb)])
            .expect("probe prefill_embeds");
        let max_diff = ref_logits
            .iter()
            .zip(&emb_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("Embedding sanity check max|delta| = {max_diff:.3e}");
        assert!(
            max_diff < 1e-4,
            "embed_tokens_for_block mismatch: {max_diff}"
        );
    }

    let cases = part_b_cases();
    let last_layer = (num_layers - 1) as i32;
    let letter_ids: [usize; 4] = ["A", "B", "C", "D"].map(|s| {
        let ids = encode_raw_i32(&tok, s);
        assert_eq!(ids.len(), 1, "expected single token for {s}");
        ids[0] as usize
    });
    let sep_ids = encode_raw_i32(&tok, "\n");

    let mut m_causal_mean = MethodAccum::default();
    let mut m_causal_sum = MethodAccum::default();
    let mut m_bidir_shift = MethodAccum::default();
    let mut m_bidir_unshift = MethodAccum::default();
    let mut m_bidir_1pass_lm = MethodAccum::default();
    let mut m_bidir_1pass_cos = MethodAccum::default();
    let mut m_causal_mcq = MethodAccum::default();
    let mut m_bidir_mcq = MethodAccum::default();

    let mut drift_cos_sum = 0.0f64;
    let mut drift_l2_sum = 0.0f64;
    let mut drift_count = 0usize;
    let mut pos_mutation_errors = 0usize;

    for case in &cases {
        let prefix_str = format_chatml_prefix(
            "You are a concise coding agent. Output the single best next tool call.",
            case.context,
            no_think_tag,
        );
        let prefix_ids = encode_i32(&tok, &prefix_str);
        let cand_ids: [Vec<i32>; 4] =
            std::array::from_fn(|k| encode_raw_i32(&tok, case.candidates[k]));

        // Freeze the KV prefix once and capture its last hidden state + logits.
        model.reset();
        model
            .set_hidden_tap_layers(&[last_layer], prefix_ids.len().max(192))
            .expect("tap layers");
        let prefix_logits = model.prefill(&prefix_ids).expect("prefix prefill");
        let prefix_len = model.position();
        let prefix_hidden = model
            .hidden_taps()
            .row(0, prefix_ids.len() - 1)
            .expect("prefix last hidden")
            .to_vec();

        // --- Method 1 & 2: Causal per-candidate scoring (mean & sum log-prob) ---
        let mut causal_mean_scores = [0.0f64; 4];
        let mut causal_sum_scores = [0.0f64; 4];
        let mut causal_hiddens: Vec<Vec<f32>> = Vec::with_capacity(4);
        let t_causal = Instant::now();
        for (k, cids) in cand_ids.iter().enumerate() {
            model.set_position(prefix_len);
            let mut sum_lp = log_softmax_at(&prefix_logits, cids[0] as usize);
            let rows = model.forward_tokens(cids).expect("causal cand");
            for j in 0..cids.len() - 1 {
                sum_lp += log_softmax_at(&rows[j], cids[j + 1] as usize);
            }
            causal_sum_scores[k] = sum_lp;
            causal_mean_scores[k] = sum_lp / cids.len() as f64;
            let mut ch = Vec::with_capacity(cids.len() * hidden);
            for r in 0..cids.len() {
                ch.extend_from_slice(model.hidden_taps().row(0, r).expect("causal cand hidden"));
            }
            causal_hiddens.push(ch);
        }
        let d_causal = t_causal.elapsed();
        model.set_position(prefix_len);
        model.clear_hidden_taps();
        m_causal_mean.record(&causal_mean_scores, case.correct, d_causal);
        m_causal_sum.record(&causal_sum_scores, case.correct, d_causal);

        // --- Method 3 & 4: Per-candidate `block_bidirectional` (zero pos mutation!) ---
        let mut bidir_shift_scores = [0.0f64; 4];
        let mut bidir_unshift_scores = [0.0f64; 4];
        let t_bidir = Instant::now();
        for (k, cids) in cand_ids.iter().enumerate() {
            let emb = embed_tokens_for_block(&model, cids).expect("cand embed");
            let h = block_bidirectional(&mut model, &emb).expect("block_bidirectional cand");
            if model.position() != prefix_len {
                pos_mutation_errors += 1;
            }
            // Quantify hidden-state drift vs causal on the exact same candidate tokens.
            for r in 0..cids.len() {
                let c_row = &causal_hiddens[k][r * hidden..(r + 1) * hidden];
                let b_row = &h[r * hidden..(r + 1) * hidden];
                drift_cos_sum += cosine_sim(c_row, b_row);
                drift_l2_sum += rel_l2(c_row, b_row);
                drift_count += 1;
            }
            let logits = project_hidden_to_logits(&model, &h, cids.len()).expect("bidir logits");
            let mut shift_lp = log_softmax_at(&prefix_logits, cids[0] as usize);
            let mut unshift_lp = 0.0f64;
            for j in 0..cids.len() {
                let row = &logits[j * vocab..(j + 1) * vocab];
                unshift_lp += log_softmax_at(row, cids[j] as usize);
                if j + 1 < cids.len() {
                    shift_lp += log_softmax_at(row, cids[j + 1] as usize);
                }
            }
            bidir_shift_scores[k] = shift_lp / cids.len() as f64;
            bidir_unshift_scores[k] = unshift_lp / cids.len() as f64;
        }
        let d_bidir = t_bidir.elapsed();
        m_bidir_shift.record(&bidir_shift_scores, case.correct, d_bidir);
        m_bidir_unshift.record(&bidir_unshift_scores, case.correct, d_bidir);

        // --- Method 5a & 5b: Single-pass packed `block_bidirectional` (ALL 4 candidates in 1 call!) ---
        let mut packed_tokens = Vec::new();
        let mut spans = [(0usize, 0usize); 4];
        for (k, cids) in cand_ids.iter().enumerate() {
            if k > 0 {
                packed_tokens.extend_from_slice(&sep_ids);
            }
            let start = packed_tokens.len();
            packed_tokens.extend_from_slice(cids);
            spans[k] = (start, packed_tokens.len());
        }
        let t_pack = Instant::now();
        let packed_emb = embed_tokens_for_block(&model, &packed_tokens).expect("packed embed");
        let packed_h =
            block_bidirectional(&mut model, &packed_emb).expect("block_bidirectional packed");
        if model.position() != prefix_len {
            pos_mutation_errors += 1;
        }
        let d_pack_backbone = t_pack.elapsed();

        // 5b: Cosine similarity between mean-pooled candidate bidirectional hidden state and prefix hidden
        let mut cos_scores = [0.0f64; 4];
        for (k, &(s, e)) in spans.iter().enumerate() {
            let mut mean_h = vec![0.0f32; hidden];
            let len = (e - s) as f32;
            for r in s..e {
                for (m, &v) in mean_h
                    .iter_mut()
                    .zip(&packed_h[r * hidden..(r + 1) * hidden])
                {
                    *m += v / len;
                }
            }
            // Scale cosine to logit-like units (tau = 0.1 -> *10) so softmax calibration is meaningful.
            cos_scores[k] = 10.0 * cosine_sim(&prefix_hidden, &mean_h);
        }
        let d_pack_cos = t_pack.elapsed();
        m_bidir_1pass_cos.record(&cos_scores, case.correct, d_pack_cos);

        // 5a: LM-head shifted scoring from the single packed pass
        let packed_logits =
            project_hidden_to_logits(&model, &packed_h, packed_tokens.len()).expect("packed head");
        let mut pack_lm_scores = [0.0f64; 4];
        for (k, &(s, e)) in spans.iter().enumerate() {
            let mut sum_lp = log_softmax_at(&prefix_logits, packed_tokens[s] as usize);
            for j in s..e - 1 {
                let row = &packed_logits[j * vocab..(j + 1) * vocab];
                sum_lp += log_softmax_at(row, packed_tokens[j + 1] as usize);
            }
            pack_lm_scores[k] = sum_lp / (e - s) as f64;
        }
        let d_pack_lm = t_pack.elapsed();
        m_bidir_1pass_lm.record(&pack_lm_scores, case.correct, d_pack_lm);

        // --- Method 6: Single-pass MCQ Verifier Probe (Causal vs Bidirectional) ---
        let mcq_suffix = format!(
            "Choose the single best action letter (A, B, C, or D):\nA) {}\nB) {}\nC) {}\nD) {}\nBest option: ",
            case.candidates[0], case.candidates[1], case.candidates[2], case.candidates[3]
        );
        let mcq_ids = encode_raw_i32(&tok, &mcq_suffix);

        // 6a: Causal MCQ verifier (1 pass over frozen prefix + rewind)
        let t_cmcq = Instant::now();
        model.set_position(prefix_len);
        let cmcq_logits = model.prefill(&mcq_ids).expect("causal mcq");
        let cmcq_scores: [f64; 4] = std::array::from_fn(|k| f64::from(cmcq_logits[letter_ids[k]]));
        model.set_position(prefix_len);
        let d_cmcq = t_cmcq.elapsed();
        m_causal_mcq.record(&cmcq_scores, case.correct, d_cmcq);

        // 6b: Bidirectional MCQ verifier (1 pass over frozen prefix, zero pos mutation!)
        let t_bmcq = Instant::now();
        let bmcq_emb = embed_tokens_for_block(&model, &mcq_ids).expect("bidir mcq embed");
        let bmcq_h = block_bidirectional(&mut model, &bmcq_emb).expect("bidir mcq block");
        if model.position() != prefix_len {
            pos_mutation_errors += 1;
        }
        let last_row = &bmcq_h[(mcq_ids.len() - 1) * hidden..mcq_ids.len() * hidden];
        let bmcq_logits = project_hidden_to_logits(&model, last_row, 1).expect("bidir mcq head");
        let bmcq_scores: [f64; 4] = std::array::from_fn(|k| f64::from(bmcq_logits[letter_ids[k]]));
        let d_bmcq = t_bmcq.elapsed();
        m_bidir_mcq.record(&bmcq_scores, case.correct, d_bmcq);

        if verbose {
            println!(
                "  case {:<20} truth={} | c_mean={:?} | b_shift={:?} | c_mcq={:?} | b_mcq={:?} (pack_bb={:.1}ms)",
                case.name,
                case.correct,
                causal_mean_scores.map(|x| (x * 100.0).round() / 100.0),
                bidir_shift_scores.map(|x| (x * 100.0).round() / 100.0),
                cmcq_scores.map(|x| (x * 10.0).round() / 10.0),
                bmcq_scores.map(|x| (x * 10.0).round() / 10.0),
                d_pack_backbone.as_secs_f64() * 1000.0,
            );
        }
    }

    let baseline_ms = m_causal_mean.latency.as_secs_f64() * 1000.0 / cases.len() as f64;
    println!(
        "\n{:<22} | {:<14} | {:>5} | {:>6} | {:>5} | {:>7} | {:>5} | latency (vs causal)",
        "method", "accuracy", "MRR", "NLL", "Brier", "margin", "conf"
    );
    println!("{}", "-".repeat(102));
    m_causal_mean.print_row("causal_cand_mean", baseline_ms);
    m_causal_sum.print_row("causal_cand_sum", baseline_ms);
    m_bidir_shift.print_row("bidir_cand_shifted", baseline_ms);
    m_bidir_unshift.print_row("bidir_cand_unshifted", baseline_ms);
    m_bidir_1pass_lm.print_row("bidir_1pass_packed_lm", baseline_ms);
    m_bidir_1pass_cos.print_row("bidir_1pass_packed_cos", baseline_ms);
    m_causal_mcq.print_row("causal_mcq_1pass", baseline_ms);
    m_bidir_mcq.print_row("bidir_mcq_1pass", baseline_ms);

    println!(
        "\nHidden-state drift (causal vs block_bidirectional over {} candidate tokens): mean_cos={:.4}, mean_rel_L2={:.4}, pos_mutation_errors={}",
        drift_count,
        drift_cos_sum / drift_count.max(1) as f64,
        drift_l2_sum / drift_count.max(1) as f64,
        pos_mutation_errors
    );
}

fn main() {
    let cli = parse_cli();
    match cli.part.as_str() {
        "all" => {
            run_part_a_distill_spec(&cli.model_dir, cli.max_new, cli.seed, cli.verbose);
            run_part_a_instruct(&cli.model_dir, cli.max_new, cli.seed, cli.verbose, false);
            run_part_b_model(
                &cli.model_dir,
                QWEN3_MODEL,
                "<think>\n\n</think>\n\n",
                cli.verbose,
            );
            run_part_b_model(
                &cli.model_dir,
                GRANITE_MODEL,
                "<think></think>",
                cli.verbose,
            );
        }
        "a" => {
            run_part_a_distill_spec(&cli.model_dir, cli.max_new, cli.seed, cli.verbose);
        }
        "a-instruct" => {
            run_part_a_instruct(&cli.model_dir, cli.max_new, cli.seed, cli.verbose, false);
        }
        "a-instruct-json" => {
            run_part_a_instruct(&cli.model_dir, cli.max_new, cli.seed, cli.verbose, true);
        }
        "b" => {
            run_part_b_model(
                &cli.model_dir,
                QWEN3_MODEL,
                "<think>\n\n</think>\n\n",
                cli.verbose,
            );
            run_part_b_model(
                &cli.model_dir,
                GRANITE_MODEL,
                "<think></think>",
                cli.verbose,
            );
        }
        "b-qwen" => {
            run_part_b_model(
                &cli.model_dir,
                QWEN3_MODEL,
                "<think>\n\n</think>\n\n",
                cli.verbose,
            );
        }
        "b-granite" => {
            run_part_b_model(
                &cli.model_dir,
                GRANITE_MODEL,
                "<think></think>",
                cli.verbose,
            );
        }
        other => {
            eprintln!("unknown --part '{other}' (expected all|a|a-instruct|b|b-qwen|b-granite)");
            std::process::exit(2);
        }
    }
}
