//! D1 prompt rendering, option verbalizer, slot layout, `pack_set`, and
//! System One API readout (`prompt.py`, `api.py`, `grid.py`, `runner.py`).

use std::collections::{BTreeMap, HashSet};

use serde_json::{Map, Value, json};

use super::calibration::Calibration;
use super::parsing::{json_string_paths, parse_date, parse_number, written_unit};
use super::pointer::{PointerRead, StatePositions, decode_pointer_span, span_cap};
use super::{DecisionMask, SlotReadout};

pub const IM_START: &str = "<|im_start|>";
pub const IM_END: &str = "<|im_end|>";
const BREAK: char = '\u{200b}';

/// Tokenizer interface required by the D1 System One runtime.
///
/// Implemented over `mantle_tokenizer::Tokenizer` in `mantle-app` (and in tests),
/// keeping `mantle-engine` free of extra tokenizer dependencies.
pub trait DecisionTokenizer {
    /// Encodes `text` without adding BOS/EOS special tokens (`add_special_tokens=False`).
    fn encode_raw(&self, text: &str) -> Result<Vec<i32>, String>;

    /// Decodes a single token id (or slice) into its literal raw bytes.
    fn decode_bytes(&self, ids: &[i32]) -> Result<Vec<u8>, String>;

    /// Special/added token strings (len > 1) that must be broken with `\u{200b}`
    /// inside caller-supplied state/question text.
    fn special_tokens(&self) -> Vec<String>;

    /// BOS token text (e.g. `"<|startoftext|>"`), if the checkpoint defines one.
    fn bos_token(&self) -> Option<String>;
}

/// Runtime parameters for a D1 checkpoint (derived from `HFConfig` + `AuxData`).
#[derive(Clone, Debug)]
pub struct D1Config {
    /// `"causal"`, `"state"`, `"prompt"`, or `"set"`.
    pub attention: String,
    /// Option-code scheme (`1` = `00..`, `2` = `A..Z, AA..`).
    pub codes: usize,
    /// Whether grids use tokenizer number tokens (`d1_numbers`).
    pub numbers: bool,
    /// Max questions packed after one state under `set` attention.
    pub set_size: usize,
    /// Assistant lead string before the answer slot (e.g. `"<think></think>"` for LFM3).
    pub lead: String,
    /// Optional temperature + monotone table calibration from `calibration.json`.
    pub calibration: Option<Calibration>,
}

impl D1Config {
    /// Derives D1 runtime settings from an `HFConfig` and optional embedded
    /// `calibration.json` bytes.
    pub fn from_hf(
        hf: &mantle_model::arch::HFConfig,
        calibration_bytes: Option<&[u8]>,
    ) -> Result<Self, String> {
        let calibration = match calibration_bytes {
            Some(bytes) => Some(Calibration::from_json(bytes)?),
            None => None,
        };
        let mt = hf.model_type.to_ascii_lowercase();
        let lead = if mt == "lfm3" || mt == "lfm3_vl" || mt == "lfm3_omni" {
            "<think></think>".to_string()
        } else {
            String::new()
        };
        Ok(Self {
            attention: hf.d1_attention_mode().to_string(),
            codes: hf.d1_effective_codes(),
            numbers: hf.d1_numbers,
            set_size: hf.d1_effective_set_size(),
            lead,
            calibration,
        })
    }

    /// Parses raw HuggingFace `config.json` bytes and returns `Some(D1Config)`
    /// when the checkpoint declares System One Decision Model fields (`d1_*`).
    pub fn from_hf_bytes(
        hf_cfg_bytes: &[u8],
        calibration_bytes: Option<&[u8]>,
    ) -> Result<Option<Self>, String> {
        if hf_cfg_bytes.is_empty() {
            return Ok(None);
        }
        let Ok(parsed) = mantle_model::arch::load_hf_config_bytes(hf_cfg_bytes) else {
            return Ok(None);
        };
        if !parsed.is_d1_model() {
            return Ok(None);
        }
        Self::from_hf(&parsed, calibration_bytes).map(Some)
    }
}

/// Ordered equally-spaced grid (`grid.py`).
#[derive(Clone, Debug)]
pub struct Grid {
    pub low: f64,
    pub high: f64,
    pub size: usize,
}

impl Grid {
    pub fn new(low: f64, high: f64, size: usize) -> Result<Self, String> {
        if size < 2 || !low.is_finite() || !high.is_finite() || low >= high {
            return Err("a grid needs two values or more, low to high".to_string());
        }
        Ok(Self { low, high, size })
    }

    pub fn step(&self) -> f64 {
        (self.high - self.low) / ((self.size - 1) as f64)
    }

    pub fn values(&self) -> Vec<f64> {
        let step = self.step();
        let mut out = Vec::with_capacity(self.size);
        for i in 0..self.size - 1 {
            out.push(self.low + (i as f64) * step);
        }
        out.push(self.high);
        out
    }

    pub fn read(&self, probs: &[f64], calibration: Option<&Calibration>) -> (f64, f64, f64) {
        let total: f64 = probs.iter().sum();
        let denom = if total > 0.0 { total } else { 1.0 };
        let values = self.values();
        let q10 = calibration.map_or(0.1, |c| c.level("estimate", 0.1));
        let q50 = calibration.map_or(0.5, |c| c.level("estimate", 0.5));
        let q90 = calibration.map_or(0.9, |c| c.level("estimate", 0.9));
        let mut p10 = None;
        let mut median = None;
        let mut p90 = None;
        let mut mass = 0.0f64;
        for (&v, &p) in values.iter().zip(probs.iter()) {
            mass += p / denom;
            if p10.is_none() && mass >= q10 {
                p10 = Some(v);
            }
            if median.is_none() && mass >= q50 {
                median = Some(v);
            }
            if p90.is_none() && mass >= q90 {
                p90 = Some(v);
            }
        }
        let last = *values.last().unwrap_or(&self.high);
        (
            median.unwrap_or(last),
            p10.unwrap_or(last),
            p90.unwrap_or(last),
        )
    }
}

/// How a `score` question's probability distribution becomes its scalar answer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ScoreReadout {
    #[default]
    Median,
    Mean,
    Argmax,
}

impl ScoreReadout {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw {
            "median" => Ok(Self::Median),
            "mean" => Ok(Self::Mean),
            "argmax" => Ok(Self::Argmax),
            other => Err(format!(
                "score_readout {other:?}: expected one of median, mean, argmax"
            )),
        }
    }
}

/// Supported text System One question primitives.
#[derive(Clone, Debug)]
pub enum D1Question {
    Noul {
        instructions: String,
        true_desc: Option<String>,
        false_desc: Option<String>,
    },
    Choice {
        instructions: String,
        /// Ordered `(option_name, optional_description)` preserving caller order.
        criteria: Vec<(String, Option<String>)>,
        multiple: bool,
    },
    Score {
        instructions: String,
        criteria: Vec<String>,
    },
    Read {
        instructions: String,
        /// `"text"`, `"number"`, or `"date"`.
        kind: String,
        unit: Option<String>,
    },
    Estimate {
        instructions: String,
        grid: Grid,
        unit: Option<String>,
    },
}

impl D1Question {
    pub fn is_typed(&self) -> bool {
        matches!(
            self,
            Self::Read { .. } | Self::Estimate { .. } | Self::Choice { multiple: true, .. }
        )
    }

    pub fn bucket_kind(&self) -> &'static str {
        match self {
            Self::Noul { .. } => "noul",
            Self::Score { .. } => "score",
            _ => "choice",
        }
    }

    pub fn cardinality(&self) -> usize {
        match self {
            Self::Noul { .. } => 2,
            Self::Choice { criteria, .. } => criteria.len(),
            Self::Score { criteria, .. } => criteria.len(),
            Self::Estimate { grid, .. } => grid.size,
            Self::Read { .. } => 0,
        }
    }
}

/// Parses a single System One JSON question dict into a [`D1Question`].
pub fn parse_question(raw: &Value) -> Result<D1Question, String> {
    let obj = raw
        .as_object()
        .ok_or_else(|| "a question must be a JSON object".to_string())?;
    let kind = obj
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| "question missing string `type`".to_string())?;
    let instructions = obj
        .get("instructions")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "`instructions` must be non-empty text".to_string())?
        .to_string();
    let multiple = obj
        .get("multiple")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if multiple && kind != "choice" {
        return Err("`multiple` is only valid on `choice` questions".to_string());
    }
    let unit = obj.get("unit").and_then(Value::as_str).map(str::to_string);

    match kind {
        "noul" => {
            let (true_desc, false_desc) = match obj.get("criteria") {
                None | Some(Value::Null) => (None, None),
                Some(Value::Object(map)) => (
                    map.get("true").and_then(Value::as_str).map(str::to_string),
                    map.get("false").and_then(Value::as_str).map(str::to_string),
                ),
                Some(_) => {
                    return Err(
                        "a noul's `criteria` must be {\"true\": ..., \"false\": ...}".to_string(),
                    );
                }
            };
            Ok(D1Question::Noul {
                instructions,
                true_desc,
                false_desc,
            })
        }
        "choice" => {
            let criteria_obj = obj
                .get("criteria")
                .and_then(Value::as_object)
                .ok_or_else(|| {
                    "a choice's `criteria` must be a non-empty JSON object".to_string()
                })?;
            if criteria_obj.is_empty() {
                return Err("a choice's `criteria` must not be empty".to_string());
            }
            let mut criteria = Vec::with_capacity(criteria_obj.len());
            for (k, v) in criteria_obj {
                let desc = match v {
                    Value::Null => None,
                    Value::String(s) => Some(s.clone()),
                    other => Some(other.to_string()),
                };
                criteria.push((k.clone(), desc));
            }
            Ok(D1Question::Choice {
                instructions,
                criteria,
                multiple,
            })
        }
        "score" => {
            let arr = obj
                .get("criteria")
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    "a score's `criteria` must be a list of 2..=10 strings".to_string()
                })?;
            if !(2..=10).contains(&arr.len()) {
                return Err("a score's `criteria` requires 2 to 10 levels".to_string());
            }
            let mut criteria = Vec::with_capacity(arr.len());
            for v in arr {
                let s = v
                    .as_str()
                    .ok_or_else(|| "every score level must be a string".to_string())?;
                criteria.push(s.to_string());
            }
            Ok(D1Question::Score {
                instructions,
                criteria,
            })
        }
        "number" if obj.contains_key("range") => {
            let bounds = obj
                .get("range")
                .and_then(Value::as_array)
                .filter(|a| a.len() == 2)
                .ok_or_else(|| {
                    "`range` must be a two-element numeric array [low, high]".to_string()
                })?;
            let low = bounds[0]
                .as_f64()
                .ok_or_else(|| "`range[0]` must be a number".to_string())?;
            let high = bounds[1]
                .as_f64()
                .ok_or_else(|| "`range[1]` must be a number".to_string())?;
            if !low.is_finite() || !high.is_finite() || low >= high {
                return Err("`range` must run strictly low to high".to_string());
            }
            let step = match obj.get("step") {
                None | Some(Value::Null) => None,
                Some(v) => {
                    let s = v
                        .as_f64()
                        .ok_or_else(|| "`step` must be a positive number".to_string())?;
                    if !s.is_finite() || s <= 0.0 {
                        return Err("`step` must be positive".to_string());
                    }
                    let count = (high - low) / s;
                    if (count - count.round()).abs() > 1e-6 * count.abs().max(1.0) {
                        return Err(format!("`step` {s} does not divide [{low}, {high}]"));
                    }
                    Some(s)
                }
            };
            let size = match step {
                None => 128,
                Some(s) => (((high - low) / s).round() as usize + 1).min(128),
            };
            let grid = Grid::new(low, high, size)?;
            Ok(D1Question::Estimate {
                instructions,
                grid,
                unit,
            })
        }
        "text" | "number" | "date" => {
            if obj.contains_key("step") {
                return Err("`step` requires `range`".to_string());
            }
            Ok(D1Question::Read {
                instructions,
                kind: kind.to_string(),
                unit,
            })
        }
        "box" | "boxes" => Err(format!(
            "question type `{kind}` requires vision/image input, which is not yet wired on text-only /v1/systemone"
        )),
        other => Err(format!("unsupported question type `{other}`")),
    }
}

/// Formats a float identically to Python's `f"{v:g}"` for grid labels/prompts.
fn format_g(v: f64) -> String {
    if v == 0.0 {
        return "0".to_string();
    }
    let abs = v.abs();
    if !(1e-4..1e6).contains(&abs) {
        let s = format!("{v:.5e}");
        if let Some((mant, exp)) = s.split_once('e') {
            let trimmed = mant.trim_end_matches('0').trim_end_matches('.');
            return format!("{trimmed}e{exp}");
        }
    }
    if (v - v.round()).abs() < 1e-9 && abs < 1e15 {
        return format!("{}", v.round() as i64);
    }
    let s = format!("{v:.6}");
    s.trim_end_matches('0').trim_end_matches('.').to_string()
}

/// Renders the state as the block before `QUESTION:` (`json_only` style).
pub fn state_block(state: &Value) -> String {
    match state {
        Value::String(s) => format!("{s}\n\n"),
        other => format!(
            "{}\n\n",
            serde_json::to_string_pretty(other).unwrap_or_else(|_| other.to_string())
        ),
    }
}

/// Rendered state text without the trailing `\n\n`, matching `prompt.py:state_text`.
pub fn state_text(state: &Value) -> String {
    let block = state_block(state);
    block[..block.len().saturating_sub(2)].to_string()
}

/// Escapes every special token string in `text` by inserting `\u{200b}` after
/// its first character, returning `(escaped, char_byte_boundaries)` where
/// `boundaries[escaped_byte]` maps back to the original byte offset in `text`
/// (defined at UTF-8 char boundaries).
pub fn plain_with_offsets(specials: &[String], text: &str) -> (String, Vec<usize>) {
    if specials.is_empty() {
        let boundaries: Vec<usize> = (0..=text.len()).collect();
        return (text.to_string(), boundaries);
    }
    // Filter out single-char tokens or tokens already containing BREAK.
    let active: Vec<&str> = specials
        .iter()
        .map(String::as_str)
        .filter(|s| s.chars().count() > 1 && !s.contains(BREAK))
        .collect();
    if active.is_empty() {
        let boundaries: Vec<usize> = (0..=text.len()).collect();
        return (text.to_string(), boundaries);
    }

    let mut cur = text.to_string();
    let mut boundaries: Vec<usize> = (0..=text.len()).collect();
    loop {
        // Find all non-overlapping leftmost-longest matches (same as regex alternation sorted longest-first).
        let mut matches: Vec<usize> = Vec::new();
        let mut pos = 0usize;
        while pos < cur.len() {
            let tail = &cur[pos..];
            if let Some(&matched) = active.iter().find(|&&tok| tail.starts_with(tok)) {
                let first_len = matched.chars().next().unwrap().len_utf8();
                matches.push(pos + first_len);
                pos += matched.len();
            } else {
                let ch_len = tail.chars().next().unwrap().len_utf8();
                pos += ch_len;
            }
        }
        if matches.is_empty() {
            break;
        }
        let break_len = BREAK.len_utf8();
        for &at in matches.iter().rev() {
            cur.insert(at, BREAK);
            let orig = boundaries[at];
            for _ in 0..break_len {
                boundaries.insert(at, orig);
            }
        }
    }
    (cur, boundaries)
}

pub fn plain(specials: &[String], text: &str) -> String {
    plain_with_offsets(specials, text).0
}

/// Option codes matching `prompt.py:option_codes`.
pub fn option_codes(labels: &[String], scheme: usize) -> Vec<String> {
    let labs: Vec<String> = labels.iter().map(|s| s.trim().to_string()).collect();
    if !labs.is_empty()
        && labs
            .iter()
            .all(|k| k.chars().count() == 1 && k.chars().all(char::is_alphabetic))
    {
        return labs;
    }
    if labs.len() <= 26 {
        return (0..labs.len())
            .map(|i| ((b'A' + i as u8) as char).to_string())
            .collect();
    }
    if scheme == 2 {
        let mut out = Vec::with_capacity(labs.len());
        for a in b'A'..=b'Z' {
            out.push((a as char).to_string());
        }
        'outer: for a in b'A'..=b'Z' {
            for b in b'A'..=b'Z' {
                if out.len() >= labs.len() {
                    break 'outer;
                }
                out.push(format!("{}{}", a as char, b as char));
            }
        }
        out.truncate(labs.len());
        return out;
    }
    (0..labs.len()).map(|i| format!("{i:02}")).collect()
}

fn fallback_pool() -> Vec<String> {
    let mut pool = Vec::new();
    for c in b'A'..=b'Z' {
        pool.push((c as char).to_string());
    }
    for i in 0..100 {
        pool.push(format!("{i:02}"));
    }
    for c in b'a'..=b'z' {
        pool.push((c as char).to_string());
    }
    for i in 0..200 {
        pool.push(format!("#{i}"));
    }
    for a in b'A'..=b'Z' {
        for b in b'A'..=b'Z' {
            pool.push(format!("{}{}", a as char, b as char));
        }
    }
    pool
}

/// Resolves distinct single-token `(code, token_id)` pairs for a choice list.
pub fn aliases(
    tok: &dyn DecisionTokenizer,
    labels: &[String],
    scheme: usize,
) -> Result<Vec<(String, i32)>, String> {
    let codes = option_codes(labels, scheme);
    let mut used = HashSet::new();
    let mut out = Vec::with_capacity(codes.len());
    let pool = fallback_pool();

    let try_take = |raw: &str,
                    out: &mut Vec<(String, i32)>,
                    used: &mut HashSet<i32>|
     -> Result<bool, String> {
        let enc = tok.encode_raw(raw)?;
        if enc.len() != 1 || !used.insert(enc[0]) {
            return Ok(false);
        }
        out.push((raw.to_string(), enc[0]));
        Ok(true)
    };

    for code in &codes {
        if try_take(code, &mut out, &mut used)? {
            continue;
        }
        let mut found = false;
        for cand in &pool {
            if try_take(cand, &mut out, &mut used)? {
                found = true;
                break;
            }
        }
        if !found {
            return Err(format!(
                "no single-token alias left for {} options",
                codes.len()
            ));
        }
    }
    Ok(out)
}

fn single_token_ids(tok: &dyn DecisionTokenizer, forms: &[String]) -> Result<Vec<i32>, String> {
    let mut out = Vec::new();
    for f in forms {
        let enc = tok.encode_raw(f)?;
        if enc.len() == 1 && !out.contains(&enc[0]) {
            out.push(enc[0]);
        }
    }
    Ok(out)
}

fn number_token_groups(
    tok: &dyn DecisionTokenizer,
    grid: &Grid,
) -> Result<Option<Vec<Vec<i32>>>, String> {
    let mut groups = Vec::with_capacity(grid.size);
    for v in grid.values() {
        let n = v.round();
        if (n - v).abs() > 1e-6 {
            return Ok(None);
        }
        let plain_s = format!("{}", n as i64);
        if tok.encode_raw(&plain_s)?.len() != 1 {
            return Ok(None);
        }
        let group = single_token_ids(tok, &[plain_s.clone(), format!(" {plain_s}")])?;
        if group.is_empty() {
            return Ok(None);
        }
        groups.push(group);
    }
    Ok(Some(groups))
}

fn uses_number_tokens(
    tok: &dyn DecisionTokenizer,
    cfg: &D1Config,
    grid: &Grid,
) -> Result<bool, String> {
    if !cfg.numbers {
        return Ok(false);
    }
    Ok(number_token_groups(tok, grid)?.is_some())
}

/// Internal readout kind for one answer slot.
#[derive(Clone, Debug)]
enum SlotKind {
    Noul,
    Choice { labels: Vec<String>, scheme: usize },
    Score { levels: usize },
    NumberGrid(Grid),
    PointerStart,
    PointerEnd,
}

impl SlotKind {
    fn readout_ids(&self, tok: &dyn DecisionTokenizer) -> Result<Vec<Vec<i32>>, String> {
        match self {
            Self::Noul => {
                let yes = single_token_ids(
                    tok,
                    &["yes".to_string(), "Yes".to_string(), "YES".to_string()],
                )?;
                let no =
                    single_token_ids(tok, &["no".to_string(), "No".to_string(), "NO".to_string()])?;
                if yes.is_empty() || no.is_empty() {
                    return Err("tokenizer has no single-token yes/no".to_string());
                }
                Ok(vec![yes, no])
            }
            Self::Score { levels } => {
                let mut groups = Vec::with_capacity(*levels);
                for i in 0..*levels {
                    let g = single_token_ids(tok, &[i.to_string()])?;
                    if g.is_empty() {
                        return Err(format!("score digit {i} is not a single token"));
                    }
                    groups.push(g);
                }
                Ok(groups)
            }
            Self::Choice { labels, scheme } => {
                let pairs = aliases(tok, labels, *scheme)?;
                let mut groups = Vec::with_capacity(pairs.len());
                for (code, tid) in pairs {
                    let mut g = vec![tid];
                    for extra in single_token_ids(tok, &[format!(" {code}")])? {
                        if extra != tid {
                            g.push(extra);
                        }
                    }
                    groups.push(g);
                }
                Ok(groups)
            }
            Self::NumberGrid(grid) => number_token_groups(tok, grid)?
                .ok_or_else(|| "grid values are not single-token numbers".to_string()),
            Self::PointerStart | Self::PointerEnd => {
                Err("pointer slots read state positions, not vocab logits".to_string())
            }
        }
    }
}

fn question_slot_kinds(
    tok: &dyn DecisionTokenizer,
    cfg: &D1Config,
    q: &D1Question,
) -> Result<Vec<SlotKind>, String> {
    match q {
        D1Question::Noul { .. } => Ok(vec![SlotKind::Noul]),
        D1Question::Score { criteria, .. } => Ok(vec![SlotKind::Score {
            levels: criteria.len(),
        }]),
        D1Question::Choice {
            criteria,
            multiple: false,
            ..
        } => Ok(vec![SlotKind::Choice {
            labels: criteria.iter().map(|(k, _)| k.clone()).collect(),
            scheme: cfg.codes,
        }]),
        D1Question::Choice {
            criteria,
            multiple: true,
            ..
        } => Ok(vec![SlotKind::Noul; criteria.len()]),
        D1Question::Read { .. } => Ok(vec![SlotKind::PointerStart, SlotKind::PointerEnd]),
        D1Question::Estimate { grid, .. } => {
            if uses_number_tokens(tok, cfg, grid)? {
                Ok(vec![SlotKind::NumberGrid(grid.clone())])
            } else if grid.size <= 10 {
                Ok(vec![SlotKind::Score { levels: grid.size }])
            } else {
                Ok(vec![SlotKind::Choice {
                    labels: (0..grid.size).map(|i| i.to_string()).collect(),
                    scheme: cfg.codes,
                }])
            }
        }
    }
}

fn option_line(code: &str, label: &str, desc: Option<&str>) -> String {
    match desc {
        Some(d) if !d.is_empty() => format!("{code} {d}"),
        _ => format!("{code} {}", label.replace('_', " ")),
    }
}

/// Renders the question body (`prompt.py:question_block`).
pub fn question_block(
    tok: &dyn DecisionTokenizer,
    cfg: &D1Config,
    q: &D1Question,
) -> Result<String, String> {
    match q {
        D1Question::Noul {
            instructions,
            true_desc,
            false_desc,
        } => {
            let extra = if true_desc.is_some() || false_desc.is_some() {
                format!(
                    "\nYes: {}\nNo: {}",
                    true_desc.as_deref().unwrap_or("None"),
                    false_desc.as_deref().unwrap_or("None")
                )
            } else {
                String::new()
            };
            Ok(format!(
                "{instructions}{extra}\n\nReply with yes or no only."
            ))
        }
        D1Question::Score {
            instructions,
            criteria,
        } => {
            let legend: Vec<String> = criteria
                .iter()
                .enumerate()
                .map(|(i, name)| format!("{i} {name}"))
                .collect();
            Ok(format!(
                "{instructions}\n\n{}\n\nReply with a single digit 0-{} only.",
                legend.join("\n"),
                criteria.len() - 1
            ))
        }
        D1Question::Choice {
            instructions,
            criteria,
            multiple: true,
        } => {
            let lines: Vec<String> = criteria
                .iter()
                .map(|(name, desc)| {
                    let key_json =
                        serde_json::to_string(name).unwrap_or_else(|_| format!("\"{name}\""));
                    let shown = desc
                        .as_deref()
                        .filter(|s| !s.is_empty())
                        .unwrap_or(name.as_str());
                    format!("{key_json}: {shown}")
                })
                .collect();
            Ok(format!(
                "{instructions}\n\nOptions:\n{}\n\nReply with yes or no for each option.",
                lines.join("\n")
            ))
        }
        D1Question::Choice {
            instructions,
            criteria,
            multiple: false,
        } => {
            let labels: Vec<String> = criteria.iter().map(|(k, _)| k.clone()).collect();
            let pairs = aliases(tok, &labels, cfg.codes)?;
            let lines: Vec<String> = pairs
                .iter()
                .zip(criteria.iter())
                .map(|((code, _), (lab, desc))| option_line(code, lab, desc.as_deref()))
                .collect();
            Ok(format!(
                "{instructions}\n\nOptions:\n{}\n\nReply with the option code only.",
                lines.join("\n")
            ))
        }
        D1Question::Read {
            instructions,
            kind,
            unit,
        } => {
            let unit_part = match (kind.as_str(), unit.as_deref()) {
                ("number", Some(u)) if !u.is_empty() => format!(" (unit: {u})"),
                _ => String::new(),
            };
            Ok(format!(
                "{instructions}\n\nRead the {kind}{unit_part} from the state, or nothing if it is absent."
            ))
        }
        D1Question::Estimate {
            instructions,
            grid,
            unit,
        } => {
            let unit_part = match unit.as_deref() {
                Some(u) if !u.is_empty() => format!(" {u}"),
                _ => String::new(),
            };
            if uses_number_tokens(tok, cfg, grid)? {
                Ok(format!(
                    "{instructions}\n\nEstimate from {} to {}{unit_part}, in steps of {}. Reply with the number only.",
                    format_g(grid.low),
                    format_g(grid.high),
                    format_g(grid.step())
                ))
            } else {
                let (first_code, last_code) = if grid.size <= 10 {
                    ("0".to_string(), (grid.size - 1).to_string())
                } else {
                    let labels: Vec<String> = (0..grid.size).map(|i| i.to_string()).collect();
                    let pairs = aliases(tok, &labels, cfg.codes)?;
                    (pairs[0].0.clone(), pairs[pairs.len() - 1].0.clone())
                };
                Ok(format!(
                    "{instructions}\n\nEstimate from {} to {}{unit_part} on {} equally spaced values, step {}: {} is {}, {} is {}. Reply with the code only.",
                    format_g(grid.low),
                    format_g(grid.high),
                    grid.size,
                    format_g(grid.step()),
                    first_code,
                    format_g(grid.low),
                    last_code,
                    format_g(grid.high),
                ))
            }
        }
    }
}

/// Computes exact `(byte_start, byte_end)` offsets into `text` for each token id
/// produced by `tok.encode_raw(text)`.
pub fn token_byte_offsets(
    tok: &dyn DecisionTokenizer,
    text: &str,
    ids: &[i32],
) -> Result<Vec<(usize, usize)>, String> {
    let bytes = text.as_bytes();
    let mut offsets = Vec::with_capacity(ids.len());
    let mut cursor = 0usize;
    let mut pending: Vec<u8> = Vec::new();
    let mut pending_start = 0usize;
    let mut pending_count = 0usize;

    for &id in ids {
        let piece = tok.decode_bytes(&[id])?;
        if pending_count == 0 {
            pending_start = cursor;
        }
        pending.extend_from_slice(&piece);
        pending_count += 1;

        if cursor + pending.len() <= bytes.len()
            && &bytes[cursor..cursor + pending.len()] == pending.as_slice()
        {
            let end = cursor + pending.len();
            if pending_count == 1 {
                offsets.push((pending_start, end));
            } else {
                // Multi-token UTF-8 char split across byte tokens: assign each
                // constituent token the enclosing character's span.
                for _ in 0..pending_count {
                    offsets.push((pending_start, end));
                }
            }
            cursor = end;
            pending.clear();
            pending_count = 0;
        }
    }
    if pending_count > 0 {
        for _ in 0..pending_count {
            offsets.push((pending_start, bytes.len()));
        }
    }
    Ok(offsets)
}

/// Builds a suffix with named colon markers (`start:`, `end:`, or option names)
/// and returns `(suffix_text, slot_offsets_from_last_token)` (`prompt.py:marked_suffix`).
fn marked_suffix(
    tok: &dyn DecisionTokenizer,
    specials: &[String],
    body: &str,
    names: &[String],
    lead: &str,
) -> Result<(String, Vec<isize>), String> {
    let mut text = format!(
        "{}{IM_END}\n{IM_START}assistant\n{lead}",
        plain(specials, body)
    );
    let mut ends = Vec::with_capacity(names.len());
    for (i, name) in names.iter().enumerate() {
        if i > 0 {
            text.push('\n');
        }
        text.push_str(&plain(specials, name));
        text.push(':');
        ends.push(text.len());
    }
    let ids = tok.encode_raw(&text)?;
    let offsets = token_byte_offsets(tok, &text, &ids)?;
    let mut slots = Vec::with_capacity(names.len());
    for &chars in &ends {
        let mut found = None;
        for (i, &(start, stop)) in offsets.iter().enumerate() {
            if start < chars && chars - 1 < stop {
                if found.is_some() {
                    return Err("ambiguous colon token position in marked_suffix".to_string());
                }
                found = Some((i, stop));
            }
        }
        let Some((end_idx, stop)) = found else {
            return Err("missing colon token position in marked_suffix".to_string());
        };
        let tail = &text[chars..stop];
        if !tail.trim().is_empty() {
            return Err("slot marker colon token merged with next marker text".to_string());
        }
        let tok_bytes = tok.decode_bytes(&[ids[end_idx]])?;
        let tok_str = String::from_utf8_lossy(&tok_bytes);
        if !tok_str.trim_end().ends_with(':') {
            return Err(format!(
                "slot marker token {tok_str:?} does not end with ':'"
            ));
        }
        slots.push(end_idx as isize - ids.len() as isize + 1);
    }
    Ok((text, slots))
}

fn suffix_layout(
    tok: &dyn DecisionTokenizer,
    cfg: &D1Config,
    specials: &[String],
    q: &D1Question,
) -> Result<(String, Vec<isize>), String> {
    let body = question_block(tok, cfg, q)?;
    match q {
        D1Question::Read { .. } => marked_suffix(
            tok,
            specials,
            &body,
            &["start".to_string(), "end".to_string()],
            &cfg.lead,
        ),
        D1Question::Choice {
            criteria,
            multiple: true,
            ..
        } => {
            let names: Vec<String> = criteria
                .iter()
                .map(|(name, _)| {
                    serde_json::to_string(name).unwrap_or_else(|_| format!("\"{name}\""))
                })
                .collect();
            marked_suffix(tok, specials, &body, &names, &cfg.lead)
        }
        _ => Ok((
            format!(
                "{}{IM_END}\n{IM_START}assistant\n{}",
                plain(specials, &body),
                cfg.lead
            ),
            vec![0],
        )),
    }
}

fn prefix_text(specials: &[String], bos: &str, state: &Value) -> String {
    if state.is_null() {
        format!("{bos}{IM_START}user\n")
    } else {
        format!(
            "{bos}{IM_START}user\n{}\nQUESTION:\n",
            plain(specials, &state_block(state))
        )
    }
}

fn question_header(state: &Value) -> &'static str {
    if state.is_null() { "" } else { "QUESTION:\n" }
}

fn build_state_positions(
    tok: &dyn DecisionTokenizer,
    specials: &[String],
    state: &Value,
    prefix: &str,
    full_text: &str,
    ids: &[i32],
) -> Result<StatePositions, String> {
    if !full_text.starts_with(prefix) {
        return Err("tokenized prompt must start with state prefix".to_string());
    }
    let header = question_header(state);
    let (start, boundaries, text) = if state.is_null() {
        (prefix.len(), vec![0usize], String::new())
    } else {
        let body = state_block(state);
        let (escaped, boundaries) = plain_with_offsets(specials, &body);
        let tail = format!("{escaped}\n{header}");
        if !prefix.ends_with(&tail) {
            return Err("state rendering differs from prompt prefix".to_string());
        }
        let start = prefix.len() - tail.len();
        (start, boundaries, state_text(state))
    };

    let tok_offsets = token_byte_offsets(tok, full_text, ids)?;
    // Largest index in `boundaries` whose original offset <= text.len().
    let stop_rel = boundaries
        .partition_point(|&orig| orig <= text.len())
        .saturating_sub(1);
    let stop = start + stop_rel;

    let mut offsets = Vec::with_capacity(tok_offsets.len());
    for &(a, b) in &tok_offsets {
        let lo = a.max(start);
        let hi = b.min(stop);
        let mapped = if lo < hi
            && full_text[a..lo].trim().is_empty()
            && full_text[hi..b].trim().is_empty()
        {
            let left = boundaries[lo - start];
            let right = boundaries[hi - start];
            if left < right && right <= text.len() && !text[left..right].trim().is_empty() {
                Some((left, right))
            } else {
                None
            }
        } else {
            None
        };
        offsets.push(mapped);
    }
    if offsets.is_empty() || offsets[0].is_some() {
        return Err("position 0 must be a template token for the nothing readout".to_string());
    }
    let paths = if !state.is_null() && !state.is_string() {
        json_string_paths(&text).unwrap_or_default()
    } else {
        Vec::new()
    };
    Ok(StatePositions {
        text,
        offsets,
        paths,
    })
}

fn probabilities_from_logits(
    q: &D1Question,
    groups: &[Vec<i32>],
    logits: &[f32],
    calibration: Option<&Calibration>,
) -> Result<Vec<f64>, String> {
    let mut scores = Vec::with_capacity(groups.len());
    for g in groups {
        let mut best = f64::NEG_INFINITY;
        for &tid in g {
            let idx = usize::try_from(tid).map_err(|_| format!("negative token id {tid}"))?;
            let z = *logits
                .get(idx)
                .ok_or_else(|| format!("token id {idx} exceeds vocab {}", logits.len()))?;
            best = best.max(f64::from(z));
        }
        scores.push(best);
    }
    let scaled = match calibration {
        Some(cal) => cal.scale_scores(q.bucket_kind(), q.cardinality(), &scores),
        None => scores,
    };
    let max_s = scaled.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = scaled.iter().map(|&s| (s - max_s).exp()).collect();
    let total: f64 = exps.iter().sum();
    if !total.is_finite() || total <= 0.0 {
        return Err("non-finite softmax denominator".to_string());
    }
    Ok(exps.into_iter().map(|e| e / total).collect())
}

fn abstain_option(criteria: &[(String, Option<String>)]) -> Option<usize> {
    for (idx, (name, desc)) in criteria.iter().enumerate() {
        let text = desc
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or(name.as_str())
            .trim()
            .to_lowercase()
            .replace('\u{2019}', "'");
        let trimmed = text.trim_end_matches(['.', '!']);
        if matches!(
            trimmed,
            "i don't know"
                | "i do not know"
                | "i don't know the answer"
                | "i do not know the answer"
        ) {
            return Some(idx);
        }
    }
    None
}

fn choice_index(probs: &[f64], abstain: Option<usize>, abstain_below: Option<f64>) -> usize {
    let best = probs
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map_or(0, |(i, _)| i);
    let (Some(idk), Some(thresh)) = (abstain, abstain_below) else {
        return best;
    };
    let mut total = 0.0f64;
    let mut max_other = 0.0f64;
    for (i, &p) in probs.iter().enumerate() {
        if i != idk {
            total += p;
            max_other = max_other.max(p);
        }
    }
    if total <= 0.0 || max_other < thresh * total {
        idk
    } else {
        best
    }
}

fn score_level(probs: &[f64], readout: ScoreReadout) -> f64 {
    let total: f64 = probs.iter().sum();
    let denom = if total > 0.0 { total } else { 1.0 };
    match readout {
        ScoreReadout::Mean => probs
            .iter()
            .enumerate()
            .map(|(i, &p)| (i as f64) * (p / denom))
            .sum(),
        ScoreReadout::Median => {
            let mut mass = 0.0;
            for (i, &p) in probs.iter().enumerate() {
                mass += p / denom;
                if mass >= 0.5 {
                    return i as f64;
                }
            }
            (probs.len().saturating_sub(1)) as f64
        }
        ScoreReadout::Argmax => probs
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map_or(0.0, |(i, _)| i as f64),
    }
}

/// Output of one System One evaluation (`answers` + `input_tokens`).
#[derive(Clone, Debug)]
pub struct SystemOneResponse {
    pub answers: Map<String, Value>,
    pub input_tokens: usize,
}

/// Options for one [`run_system_one`] call.
#[derive(Clone, Copy, Debug, Default)]
pub struct SystemOneOptions {
    pub score_readout: ScoreReadout,
    pub abstain_below: Option<f64>,
    pub set_size_override: Option<usize>,
}

/// Runs a full System One request (`state` + ordered named `questions`) against
/// any model backend via `forward_fn`.
///
/// Packs up to `set_size` questions per pass under `d1_attention == "set"`,
/// executes one forward pass per pack, and returns calibrated JSON answers
/// matching `LiquidAI/d1-2B`'s `model.system_one(...)` output schema.
pub fn run_system_one<F>(
    tok: &dyn DecisionTokenizer,
    cfg: &D1Config,
    state: &Value,
    questions: &[(String, D1Question)],
    opts: SystemOneOptions,
    mut forward_fn: F,
) -> Result<SystemOneResponse, String>
where
    F: FnMut(&[i32], &DecisionMask<'_>, &[usize], &[usize], usize) -> Result<SlotReadout, String>,
{
    if questions.is_empty() {
        return Err("questions must not be empty".to_string());
    }
    if let Some(ab) = opts.abstain_below
        && (!ab.is_finite() || ab <= 0.0 || ab > 1.0)
    {
        return Err(format!("abstain_below {ab}: must be in (0, 1]"));
    }

    let specials = tok.special_tokens();
    let bos = tok.bos_token().unwrap_or_default();
    let prefix = prefix_text(&specials, &bos, state);
    let header = question_header(state);
    let step = if cfg.attention == "set" {
        opts.set_size_override.unwrap_or(cfg.set_size).max(1)
    } else {
        1
    };

    let mut layouts = Vec::with_capacity(questions.len());
    let mut slot_kinds = Vec::with_capacity(questions.len());
    for (_, q) in questions {
        layouts.push(suffix_layout(tok, cfg, &specials, q)?);
        slot_kinds.push(question_slot_kinds(tok, cfg, q)?);
    }

    let mut total_input_tokens = 0usize;
    let mut answers_by_idx: BTreeMap<usize, Value> = BTreeMap::new();
    let state_context = if state.is_null() {
        String::new()
    } else {
        state_text(state)
    };

    let mut group_start = 0usize;
    while group_start < questions.len() {
        let group_end = (group_start + step).min(questions.len());
        let first_text = format!("{prefix}{}", layouts[group_start].0);
        let first_ids = tok.encode_raw(&first_text)?;
        let first_suffix_len = tok.encode_raw(&layouts[group_start].0)?.len();
        let state_len = first_ids
            .len()
            .checked_sub(first_suffix_len)
            .ok_or_else(|| "suffix tokenized longer than prefix+suffix".to_string())?;

        let has_read = questions[group_start..group_end]
            .iter()
            .any(|(_, q)| matches!(q, D1Question::Read { .. }));
        let state_pos = if has_read {
            Some(build_state_positions(
                tok,
                &specials,
                state,
                &prefix,
                &first_text,
                &first_ids,
            )?)
        } else {
            None
        };

        let mut ids = first_ids;
        let mut question_ids: Vec<i32> = Vec::new();
        let mut q_ends: Vec<Vec<usize>> = Vec::with_capacity(group_end - group_start);

        if cfg.attention == "set" {
            question_ids.resize(state_len, -1);
            question_ids.resize(ids.len(), 1);
            let first_end = ids.len() - 1;
            q_ends.push(
                layouts[group_start]
                    .1
                    .iter()
                    .map(|&off| (first_end as isize + off) as usize)
                    .collect(),
            );
            for (offset_idx, idx) in (group_start + 1..group_end).enumerate() {
                let q_num = (offset_idx + 2) as i32;
                let own_text = format!("{header}{}", layouts[idx].0);
                let own_ids = tok.encode_raw(&own_text)?;
                ids.extend_from_slice(&own_ids);
                question_ids.resize(ids.len(), q_num);
                let end = ids.len() - 1;
                q_ends.push(
                    layouts[idx]
                        .1
                        .iter()
                        .map(|&off| (end as isize + off) as usize)
                        .collect(),
                );
            }
        } else {
            let end = ids.len() - 1;
            q_ends.push(
                layouts[group_start]
                    .1
                    .iter()
                    .map(|&off| (end as isize + off) as usize)
                    .collect(),
            );
        }

        total_input_tokens += ids.len();
        let mask = match cfg.attention.as_str() {
            "causal" => DecisionMask::Causal,
            "state" => DecisionMask::State { state_len },
            "prompt" => DecisionMask::State {
                state_len: ids.len(),
            },
            "set" => DecisionMask::Set {
                state_len,
                question: &question_ids,
            },
            other => return Err(format!("unsupported d1_attention mode `{other}`")),
        };

        // Partition slot positions into code slots vs pointer slots.
        let mut code_positions: Vec<usize> = Vec::new();
        let mut code_meta: Vec<(usize, usize)> = Vec::new(); // (question_idx, slot_sub_idx)
        let mut ptr_positions: Vec<usize> = Vec::new();
        let mut ptr_questions: Vec<usize> = Vec::new();

        for (local_k, q_idx) in (group_start..group_end).enumerate() {
            let ends = &q_ends[local_k];
            let kinds = &slot_kinds[q_idx];
            if ends.len() != kinds.len() {
                return Err(format!(
                    "slot count mismatch for question {}: {} vs {}",
                    questions[q_idx].0,
                    ends.len(),
                    kinds.len()
                ));
            }
            if matches!(questions[q_idx].1, D1Question::Read { .. }) {
                ptr_positions.push(ends[0]);
                ptr_positions.push(ends[1]);
                ptr_questions.push(q_idx);
            } else {
                for (sub_i, &pos) in ends.iter().enumerate() {
                    code_positions.push(pos);
                    code_meta.push((q_idx, sub_i));
                }
            }
        }

        let ptr_mask = state_pos.as_ref().map(StatePositions::pointer_mask);
        let state_width = ptr_mask.as_ref().map_or(0, Vec::len);

        let readout = forward_fn(&ids, &mask, &code_positions, &ptr_positions, state_width)?;

        // Decode pointer answers.
        if let (Some(sp), Some(valid)) = (&state_pos, &ptr_mask) {
            let d = readout.hidden_size;
            for (p_idx, &q_idx) in ptr_questions.iter().enumerate() {
                let D1Question::Read { kind, unit, .. } = &questions[q_idx].1 else {
                    continue;
                };
                let start_q = &readout.pointer_hidden[(2 * p_idx) * d..(2 * p_idx + 1) * d];
                let end_q = &readout.pointer_hidden[(2 * p_idx + 1) * d..(2 * p_idx + 2) * d];
                let cap = span_cap(kind);
                let (first, last, raw_found) =
                    decode_pointer_span(start_q, end_q, &readout.state_hidden, d, valid, cap);
                let pr = sp.read(first, last, cap, raw_found)?;
                answers_by_idx.insert(
                    q_idx,
                    format_read_answer(
                        kind,
                        unit.as_deref(),
                        &pr,
                        &state_context,
                        cfg.calibration.as_ref(),
                    ),
                );
            }
        }

        // Decode code-slot answers.
        let mut multi_probs: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
        for (slot_i, &(q_idx, sub_i)) in code_meta.iter().enumerate() {
            let q = &questions[q_idx].1;
            let kind = &slot_kinds[q_idx][sub_i];
            let groups = kind.readout_ids(tok)?;
            // Option answers use temperature scaling; typed answers (`multiple`,
            // `estimate`) use raw probabilities + calibration tables (`runner.py:126`).
            let cal = if q.is_typed() {
                None
            } else {
                cfg.calibration.as_ref()
            };
            let probs = probabilities_from_logits(q, &groups, &readout.code_logits[slot_i], cal)?;
            match q {
                D1Question::Choice { multiple: true, .. } => {
                    multi_probs.entry(q_idx).or_default().push(probs[0]);
                }
                D1Question::Noul { .. } => {
                    answers_by_idx.insert(q_idx, json!({ "type": "noul", "noul": probs[0] }));
                }
                D1Question::Choice {
                    criteria,
                    multiple: false,
                    ..
                } => {
                    let idk = opts.abstain_below.and_then(|_| abstain_option(criteria));
                    let pick = choice_index(&probs, idk, opts.abstain_below);
                    let mut prob_map = Map::new();
                    for ((name, _), &p) in criteria.iter().zip(probs.iter()) {
                        prob_map.insert(name.clone(), json!(p));
                    }
                    answers_by_idx.insert(
                        q_idx,
                        json!({
                            "type": "choice",
                            "choice": criteria[pick].0,
                            "confidence": probs[pick],
                            "probabilities": prob_map,
                        }),
                    );
                }
                D1Question::Score { criteria, .. } => {
                    let best_p = probs.iter().copied().fold(0.0f64, f64::max);
                    let level = score_level(&probs, opts.score_readout);
                    let mut prob_map = Map::new();
                    let mut legend = Map::new();
                    for (i, (label, &p)) in criteria.iter().zip(probs.iter()).enumerate() {
                        prob_map.insert(i.to_string(), json!(p));
                        legend.insert(i.to_string(), json!(label));
                    }
                    answers_by_idx.insert(
                        q_idx,
                        json!({
                            "type": "score",
                            "score": level,
                            "confidence": best_p,
                            "probabilities": prob_map,
                            "legend": legend,
                        }),
                    );
                }
                D1Question::Estimate { grid, unit, .. } => {
                    let (median, p10, p90) = grid.read(&probs, cfg.calibration.as_ref());
                    answers_by_idx.insert(
                        q_idx,
                        json!({
                            "type": "number",
                            "number": median,
                            "interval": [p10, p90],
                            "unit": unit,
                        }),
                    );
                }
                D1Question::Read { .. } => {}
            }
        }

        for (q_idx, raw_probs) in multi_probs {
            if let D1Question::Choice { criteria, .. } = &questions[q_idx].1 {
                let probs: Vec<f64> = raw_probs
                    .into_iter()
                    .map(|p| {
                        cfg.calibration
                            .as_ref()
                            .map_or(p, |c| c.through("multiple", p))
                    })
                    .collect();
                let mut choices = Vec::new();
                let mut prob_map = Map::new();
                for ((name, _), &p) in criteria.iter().zip(probs.iter()) {
                    if p >= 0.5 {
                        choices.push(name.clone());
                    }
                    prob_map.insert(name.clone(), json!(p));
                }
                answers_by_idx.insert(
                    q_idx,
                    json!({
                        "type": "choice",
                        "choices": choices,
                        "probabilities": prob_map,
                    }),
                );
            }
        }

        group_start = group_end;
    }

    let mut answers = Map::new();
    for (idx, (name, _)) in questions.iter().enumerate() {
        let ans = answers_by_idx
            .remove(&idx)
            .ok_or_else(|| format!("missing answer for question `{name}`"))?;
        answers.insert(name.clone(), ans);
    }

    Ok(SystemOneResponse {
        answers,
        input_tokens: total_input_tokens,
    })
}

fn format_read_answer(
    kind: &str,
    unit: Option<&str>,
    pr: &PointerRead,
    context: &str,
    calibration: Option<&Calibration>,
) -> Value {
    let table_name = format!("found:{kind}");
    let found = calibration.map_or(pr.found, |c| c.through(&table_name, pr.found));
    let present = found >= 0.5;
    let text = if present { pr.text.clone() } else { None };
    let span = if present { pr.span } else { None };

    let mut effective_unit = unit.map(str::to_string);
    let value: Value = match (kind, text.as_deref()) {
        (_, None) => Value::Null,
        ("text", Some(t)) => Value::String(t.to_string()),
        ("number", Some(t)) => {
            if effective_unit.is_none() {
                effective_unit = written_unit(t);
            }
            parse_number(t, context, unit).unwrap_or(Value::Null)
        }
        ("date", Some(t)) => parse_date(t).map_or(Value::Null, Value::String),
        (_, Some(t)) => Value::String(t.to_string()),
    };

    let mut map = Map::new();
    map.insert("type".to_string(), json!(kind));
    map.insert(kind.to_string(), value);
    map.insert("span".to_string(), json!(span));
    map.insert("found".to_string(), json!(found));
    if kind != "text" {
        map.insert("text".to_string(), json!(text));
    }
    if present && let Some(path) = &pr.path {
        map.insert("path".to_string(), json!(path));
    }
    if kind == "number" {
        map.insert("unit".to_string(), json!(effective_unit));
    }
    Value::Object(map)
}
