//! Single-prefill, zero-decode option scoring endpoint (`POST /v1/decisions`).

use std::collections::{HashSet, VecDeque};
use std::fmt::Write as _;
use std::sync::Mutex;

use axum::Json;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderValue};
use mantle_app::template::{Message, Value};
use serde::{Deserialize, Serialize};
use serde_json::json;

use super::ServeState;
use super::error::ApiError;
use super::slots::{DecideItem, DecideJob, SystemOneJob};
use super::wire::{extract_text_from_content, normalize_optional_model};

const SYSTEM_FRAMING: &str = "You are a precise classification and scoring assistant. Reply with only the single requested label.";
const MAX_CHOICE_OPTIONS: usize = 62;
const MAX_SCORE_LEVELS: usize = 26;

#[derive(Debug, Deserialize)]
pub(crate) struct DecideRequest {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    input: Option<DecideInput>,
    #[serde(default)]
    questions: Vec<DecideQuestion>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum DecideInput {
    Text(String),
    Messages(Vec<serde_json::Value>),
}

#[derive(Debug, Deserialize)]
struct DecideQuestion {
    #[serde(default)]
    name: String,
    #[serde(default, rename = "type")]
    kind: String,
    #[serde(default)]
    instructions: String,
    #[serde(default)]
    choices: Vec<ChoiceOption>,
    #[serde(default)]
    levels: Vec<ScoreLevel>,
}

#[derive(Debug, Deserialize)]
struct ChoiceOption {
    value: serde_json::Value,
    #[serde(default)]
    description: String,
}

#[derive(Debug, Deserialize)]
struct ScoreLevel {
    #[serde(default)]
    label: String,
    #[serde(default)]
    description: String,
}

#[derive(Serialize)]
struct DecideInputTokensDetails {
    cached_tokens: usize,
    cache_write_tokens: usize,
}

#[derive(Serialize)]
struct DecideOutputTokensDetails {
    reasoning_tokens: usize,
}

#[derive(Serialize)]
struct DecideUsage {
    input_tokens: usize,
    output_tokens: usize,
    total_tokens: usize,
    input_tokens_details: DecideInputTokensDetails,
    output_tokens_details: DecideOutputTokensDetails,
}

#[derive(Serialize)]
struct MantleDecideMeta {
    backend: String,
    latency_ms: f64,
    slot: &'static str,
}

#[derive(Serialize)]
struct DecideResponse {
    model: String,
    answers: Vec<serde_json::Value>,
    usage: DecideUsage,
    mantle: MantleDecideMeta,
}

/// Response header indicating whether a decision query hit the LRU cache.
pub(crate) const DECISION_CACHE_HEADER: &str = "x-mantle-decision-cache";

/// Default maximum number of cached decision responses (`--decide-cache-size`).
pub(crate) const DEFAULT_DECIDE_CACHE_SIZE: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum DecisionEndpointKind {
    Decisions,
    SystemOne,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct DecisionCacheKey {
    pub model_id: String,
    pub endpoint: DecisionEndpointKind,
    pub canonical_request: String,
}

struct DecisionCacheInner {
    max_entries: usize,
    entries: VecDeque<(DecisionCacheKey, serde_json::Value)>,
}

/// Bounded LRU cache for `/v1/decisions` and `/v1/systemone` responses.
pub(crate) struct DecisionCache {
    inner: Mutex<DecisionCacheInner>,
}

impl DecisionCache {
    pub(crate) fn new(max_entries: usize) -> Self {
        Self {
            inner: Mutex::new(DecisionCacheInner {
                max_entries,
                entries: VecDeque::new(),
            }),
        }
    }

    #[cfg(test)]
    pub(crate) fn is_enabled(&self) -> bool {
        self.inner.lock().unwrap().max_entries > 0
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.inner.lock().unwrap().entries.len()
    }

    pub(crate) fn get(&self, key: &DecisionCacheKey) -> Option<serde_json::Value> {
        let mut inner = self.inner.lock().unwrap();
        if inner.max_entries == 0 {
            return None;
        }
        let pos = inner.entries.iter().position(|(k, _)| k == key)?;
        let entry = inner.entries.remove(pos)?;
        let value = entry.1.clone();
        inner.entries.push_back(entry);
        Some(value)
    }

    pub(crate) fn insert(&self, key: DecisionCacheKey, value: serde_json::Value) {
        let mut inner = self.inner.lock().unwrap();
        if inner.max_entries == 0 {
            return;
        }
        if let Some(pos) = inner.entries.iter().position(|(k, _)| k == &key) {
            inner.entries.remove(pos);
        }
        inner.entries.push_back((key, value));
        while inner.entries.len() > inner.max_entries {
            inner.entries.pop_front();
        }
    }
}

fn decision_cache_response(
    hit: bool,
    value: serde_json::Value,
) -> (HeaderMap, Json<serde_json::Value>) {
    let mut headers = HeaderMap::new();
    let label = if hit { "hit" } else { "miss" };
    headers.insert(DECISION_CACHE_HEADER, HeaderValue::from_static(label));
    (headers, Json(value))
}

fn write_canonical_json(value: &serde_json::Value, out: &mut String) {
    match value {
        serde_json::Value::Null => out.push_str("null"),
        serde_json::Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        serde_json::Value::Number(n) => {
            let _ = write!(out, "{n}");
        }
        serde_json::Value::String(s) => {
            let _ = write!(
                out,
                "{}",
                serde_json::to_string(s).expect("string JSON serialization")
            );
        }
        serde_json::Value::Array(arr) => {
            out.push('[');
            for (i, item) in arr.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_canonical_json(item, out);
            }
            out.push(']');
        }
        serde_json::Value::Object(map) => {
            let mut entries: Vec<(&str, &serde_json::Value)> =
                map.iter().map(|(k, v)| (k.as_str(), v)).collect();
            entries.sort_unstable_by_key(|(k, _)| *k);
            out.push('{');
            for (i, (k, v)) in entries.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                let _ = write!(
                    out,
                    "{}:",
                    serde_json::to_string(k).expect("key JSON serialization")
                );
                write_canonical_json(v, out);
            }
            out.push('}');
        }
    }
}

fn canonical_decisions_key(evidence: &str, questions: &[DecideQuestion]) -> String {
    let mut out = String::new();
    write_canonical_json(&serde_json::Value::String(evidence.to_string()), &mut out);
    out.push('|');
    out.push('[');
    for (i, q) in questions.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push('{');
        let _ = write!(
            out,
            "name:{},type:{},instructions:{},choices:[",
            serde_json::to_string(&q.name).expect("json"),
            serde_json::to_string(&q.kind).expect("json"),
            serde_json::to_string(&q.instructions).expect("json"),
        );
        for (ci, c) in q.choices.iter().enumerate() {
            if ci > 0 {
                out.push(',');
            }
            out.push('{');
            out.push_str("value:");
            write_canonical_json(&c.value, &mut out);
            let _ = write!(
                out,
                ",description:{}}}",
                serde_json::to_string(&c.description).expect("json")
            );
        }
        out.push_str("],levels:[");
        for (li, l) in q.levels.iter().enumerate() {
            if li > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{label:{},description:{}}}",
                serde_json::to_string(&l.label).expect("json"),
                serde_json::to_string(&l.description).expect("json")
            );
        }
        out.push_str("]}");
    }
    out.push(']');
    out
}

fn canonical_system_one_key(
    state: &serde_json::Value,
    questions: &serde_json::Map<String, serde_json::Value>,
    readout: mantle_engine::d1::prompt::ScoreReadout,
    abstain_below: Option<f64>,
    set_size: Option<usize>,
) -> String {
    let mut out = String::new();
    write_canonical_json(state, &mut out);
    out.push('|');
    let mut entries: Vec<(&str, &serde_json::Value)> =
        questions.iter().map(|(k, v)| (k.as_str(), v)).collect();
    entries.sort_unstable_by_key(|(k, _)| *k);
    out.push('{');
    for (i, (k, v)) in entries.into_iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{}:",
            serde_json::to_string(k).expect("key JSON serialization")
        );
        write_canonical_json(v, &mut out);
    }
    out.push('}');
    let _ = write!(
        out,
        "|{readout:?}|{:?}|{set_size:?}",
        abstain_below.map(f64::to_bits)
    );
    out
}

/// `POST /v1/decisions` handler.
pub(crate) async fn create_decision(
    State(state): State<ServeState>,
    Json(req): Json<DecideRequest>,
) -> Result<(HeaderMap, Json<serde_json::Value>), ApiError> {
    let evidence = extract_evidence(req.input.as_ref())?;
    validate_questions(&req.questions)?;

    let normalized_model = normalize_optional_model(req.model);
    let resolved_model_id = state
        .slots
        .resolve_decision_model_id(normalized_model.as_deref())?;
    let cache_key = DecisionCacheKey {
        model_id: resolved_model_id,
        endpoint: DecisionEndpointKind::Decisions,
        canonical_request: canonical_decisions_key(&evidence, &req.questions),
    };
    if let Some(cached) = state.decision_cache.get(&cache_key) {
        return Ok(decision_cache_response(true, cached));
    }

    let items: Vec<DecideItem> = req
        .questions
        .iter()
        .map(build_decide_item)
        .collect::<Result<Vec<_>, _>>()?;
    let d1_questions: Vec<(String, mantle_engine::d1::prompt::D1Question)> = req
        .questions
        .iter()
        .map(to_d1_question)
        .collect::<Result<Vec<_>, _>>()?;

    let job = DecideJob {
        model: normalized_model,
        evidence,
        items,
        d1_questions,
    };

    let outcome = state.slots.decide(job).await?;
    if outcome.items.len() != req.questions.len() {
        return Err(ApiError::internal(format!(
            "decision item count mismatch: expected {}, got {}",
            req.questions.len(),
            outcome.items.len()
        )));
    }

    let mut answers = Vec::with_capacity(req.questions.len());
    for (question, result) in req.questions.iter().zip(&outcome.items) {
        answers.push(score_question(question, &result.candidate_logits)?);
    }

    let payload = DecideResponse {
        model: outcome.model,
        answers,
        usage: DecideUsage {
            input_tokens: outcome.total_input_tokens,
            output_tokens: 0,
            total_tokens: outcome.total_input_tokens,
            input_tokens_details: DecideInputTokensDetails {
                cached_tokens: outcome.cached_tokens,
                cache_write_tokens: 0,
            },
            output_tokens_details: DecideOutputTokensDetails {
                reasoning_tokens: 0,
            },
        },
        mantle: MantleDecideMeta {
            backend: outcome.backend,
            latency_ms: outcome.latency_ms,
            slot: outcome.slot,
        },
    };
    let value = serde_json::to_value(payload)
        .map_err(|err| ApiError::internal(format!("serialize decision response: {err}")))?;
    state.decision_cache.insert(cache_key, value.clone());
    Ok(decision_cache_response(false, value))
}

#[derive(Debug, Deserialize)]
pub(crate) struct SystemOneRequest {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    state: serde_json::Value,
    #[serde(default)]
    questions: serde_json::Map<String, serde_json::Value>,
    #[serde(default)]
    score_readout: Option<String>,
    #[serde(default)]
    abstain_below: Option<f64>,
    #[serde(default)]
    set_size: Option<usize>,
}

/// `POST /v1/systemone` handler for native Decision Models (`LiquidAI/d1-*`).
pub(crate) async fn create_system_one(
    State(state): State<ServeState>,
    Json(req): Json<SystemOneRequest>,
) -> Result<(HeaderMap, Json<serde_json::Value>), ApiError> {
    if req.state.is_null() {
        return Err(ApiError::invalid_request(
            "invalid_state",
            "systemone request requires non-null `state`",
        ));
    }
    if req.questions.is_empty() {
        return Err(ApiError::invalid_request(
            "invalid_questions",
            "systemone request requires at least one named question",
        ));
    }
    let score_readout = match req.score_readout.as_deref() {
        Some(raw) => mantle_engine::d1::prompt::ScoreReadout::parse(raw)
            .map_err(|msg| ApiError::invalid_request("invalid_score_readout", msg))?,
        None => mantle_engine::d1::prompt::ScoreReadout::Median,
    };
    if let Some(ab) = req.abstain_below
        && (!ab.is_finite() || ab <= 0.0 || ab > 1.0)
    {
        return Err(ApiError::invalid_request(
            "invalid_abstain_below",
            format!("abstain_below {ab} must be in (0, 1]"),
        ));
    }
    if let Some(sz) = req.set_size
        && sz == 0
    {
        return Err(ApiError::invalid_request(
            "invalid_set_size",
            "set_size must be at least 1",
        ));
    }

    let mut questions = Vec::with_capacity(req.questions.len());
    for (name, raw_q) in &req.questions {
        if name.trim().is_empty() {
            return Err(ApiError::invalid_request(
                "invalid_question",
                "question name must not be empty",
            ));
        }
        let parsed = mantle_engine::d1::prompt::parse_question(raw_q).map_err(|msg| {
            ApiError::invalid_request("invalid_question", format!("question `{name}`: {msg}"))
        })?;
        questions.push((name.clone(), parsed));
    }

    let normalized_model = normalize_optional_model(req.model);
    let resolved_model_id = state
        .slots
        .resolve_decision_model_id(normalized_model.as_deref())?;
    let cache_key = DecisionCacheKey {
        model_id: resolved_model_id,
        endpoint: DecisionEndpointKind::SystemOne,
        canonical_request: canonical_system_one_key(
            &req.state,
            &req.questions,
            score_readout,
            req.abstain_below,
            req.set_size,
        ),
    };
    if let Some(cached) = state.decision_cache.get(&cache_key) {
        return Ok(decision_cache_response(true, cached));
    }

    let job = SystemOneJob {
        model: normalized_model,
        state: req.state,
        questions,
        options: mantle_engine::d1::prompt::SystemOneOptions {
            score_readout,
            abstain_below: req.abstain_below,
            set_size_override: req.set_size,
        },
    };

    let outcome = state.slots.system_one(job).await?;
    let value = json!({
        "model": outcome.model,
        "answers": outcome.response.answers,
        "usage": {
            "input_tokens": outcome.response.input_tokens,
            "output_tokens": 0,
        },
        "mantle": {
            "backend": outcome.backend,
            "latency_ms": outcome.latency_ms,
            "slot": outcome.slot,
        },
    });
    state.decision_cache.insert(cache_key, value.clone());
    Ok(decision_cache_response(false, value))
}

fn to_d1_question(
    question: &DecideQuestion,
) -> Result<(String, mantle_engine::d1::prompt::D1Question), ApiError> {
    use mantle_engine::d1::prompt::D1Question;
    let q = match question.kind.as_str() {
        "predicate" => D1Question::Noul {
            instructions: question.instructions.clone(),
            true_desc: None,
            false_desc: None,
        },
        "choice" => {
            let mut seen_display = HashSet::with_capacity(question.choices.len());
            let all_distinct = question
                .choices
                .iter()
                .all(|c| seen_display.insert(display_choice_value(&c.value)));
            let criteria = question
                .choices
                .iter()
                .map(|c| {
                    let key = if all_distinct {
                        display_choice_value(&c.value)
                    } else {
                        c.value.to_string()
                    };
                    let desc = (!c.description.trim().is_empty()).then(|| c.description.clone());
                    (key, desc)
                })
                .collect();
            D1Question::Choice {
                instructions: question.instructions.clone(),
                criteria,
                multiple: false,
            }
        }
        "score" => {
            let criteria = question
                .levels
                .iter()
                .map(|l| {
                    if l.description.trim().is_empty() {
                        l.label.clone()
                    } else {
                        format!("{} - {}", l.label, l.description)
                    }
                })
                .collect();
            D1Question::Score {
                instructions: question.instructions.clone(),
                criteria,
            }
        }
        other => {
            return Err(ApiError::invalid_request(
                "invalid_question_type",
                format!("unsupported question type `{other}`"),
            ));
        }
    };
    Ok((question.name.clone(), q))
}

fn extract_evidence(input: Option<&DecideInput>) -> Result<String, ApiError> {
    let Some(input) = input else {
        return Err(ApiError::invalid_request(
            "invalid_input",
            "decisions request requires non-empty `input`",
        ));
    };
    match input {
        DecideInput::Text(text) => {
            if text.trim().is_empty() {
                return Err(ApiError::invalid_request(
                    "invalid_input",
                    "decisions `input` must not be empty",
                ));
            }
            Ok(text.clone())
        }
        DecideInput::Messages(messages) => {
            if messages.is_empty() {
                return Err(ApiError::invalid_request(
                    "invalid_input",
                    "decisions `input` message array must not be empty",
                ));
            }
            let mut parts = Vec::with_capacity(messages.len());
            for (idx, msg) in messages.iter().enumerate() {
                let Some(obj) = msg.as_object() else {
                    return Err(ApiError::invalid_request(
                        "invalid_input",
                        format!("input message at index {idx} must be a JSON object"),
                    ));
                };
                let text = match obj.get("content") {
                    Some(content) => extract_text_from_content(content)?,
                    None => String::new(),
                };
                if text.trim().is_empty() {
                    return Err(ApiError::invalid_request(
                        "invalid_input",
                        format!("input message at index {idx} must have non-empty text content"),
                    ));
                }
                parts.push(text);
            }
            Ok(parts.join("\n\n"))
        }
    }
}

fn validate_questions(questions: &[DecideQuestion]) -> Result<(), ApiError> {
    if questions.is_empty() {
        return Err(ApiError::invalid_request(
            "invalid_questions",
            "decisions request requires at least one question",
        ));
    }
    let mut names = HashSet::with_capacity(questions.len());
    for (idx, q) in questions.iter().enumerate() {
        if q.name.trim().is_empty() {
            return Err(ApiError::invalid_request(
                "invalid_question",
                format!("question at index {idx} requires a non-empty `name`"),
            ));
        }
        if !names.insert(q.name.as_str()) {
            return Err(ApiError::invalid_request(
                "duplicate_question",
                format!("duplicate question name `{}`", q.name),
            ));
        }
        if q.instructions.trim().is_empty() {
            return Err(ApiError::invalid_request(
                "invalid_question",
                format!("question `{}` requires non-empty `instructions`", q.name),
            ));
        }
        match q.kind.as_str() {
            "predicate" => {
                if !q.choices.is_empty() || !q.levels.is_empty() {
                    return Err(ApiError::invalid_request(
                        "invalid_question",
                        format!(
                            "predicate question `{}` cannot have choices or levels",
                            q.name
                        ),
                    ));
                }
            }
            "choice" => {
                if !q.levels.is_empty() {
                    return Err(ApiError::invalid_request(
                        "invalid_question",
                        format!("choice question `{}` cannot have levels", q.name),
                    ));
                }
                if q.choices.len() < 2 || q.choices.len() > MAX_CHOICE_OPTIONS {
                    return Err(ApiError::invalid_request(
                        "invalid_question",
                        format!(
                            "choice question `{}` requires between 2 and {MAX_CHOICE_OPTIONS} choices",
                            q.name
                        ),
                    ));
                }
                let mut seen = HashSet::with_capacity(q.choices.len());
                for choice in &q.choices {
                    if !choice.value.is_string() && !choice.value.is_boolean() {
                        return Err(ApiError::invalid_request(
                            "invalid_choice",
                            format!(
                                "choice values for `{}` must be JSON string or boolean",
                                q.name
                            ),
                        ));
                    }
                    // JSON encoding preserves the distinction between `true` and `"true"`.
                    let key = choice.value.to_string();
                    if !seen.insert(key) {
                        return Err(ApiError::invalid_request(
                            "duplicate_choice",
                            format!(
                                "choice question `{}` contains duplicate choice values",
                                q.name
                            ),
                        ));
                    }
                }
            }
            "score" => {
                if !q.choices.is_empty() {
                    return Err(ApiError::invalid_request(
                        "invalid_question",
                        format!("score question `{}` cannot have choices", q.name),
                    ));
                }
                if q.levels.len() < 2 || q.levels.len() > MAX_SCORE_LEVELS {
                    return Err(ApiError::invalid_request(
                        "invalid_question",
                        format!(
                            "score question `{}` requires between 2 and {MAX_SCORE_LEVELS} levels",
                            q.name
                        ),
                    ));
                }
                let mut seen = HashSet::with_capacity(q.levels.len());
                for level in &q.levels {
                    if level.label.trim().is_empty() || !seen.insert(level.label.as_str()) {
                        return Err(ApiError::invalid_request(
                            "invalid_score_level",
                            format!(
                                "score question `{}` requires unique non-empty level labels",
                                q.name
                            ),
                        ));
                    }
                }
            }
            other => {
                return Err(ApiError::invalid_request(
                    "invalid_question_type",
                    format!("unsupported question type `{other}` for `{}`", q.name),
                ));
            }
        }
    }
    Ok(())
}

fn choice_labels(count: usize) -> Vec<String> {
    const ALPHABET: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
    ALPHABET
        .iter()
        .take(count)
        .map(|&ch| (ch as char).to_string())
        .collect()
}

fn score_labels(count: usize) -> Vec<String> {
    if count <= 10 {
        (0..count).map(|i| i.to_string()).collect()
    } else {
        (0..count)
            .map(|i| ((b'A' + i as u8) as char).to_string())
            .collect()
    }
}

fn display_choice_value(value: &serde_json::Value) -> String {
    match value {
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Bool(b) => b.to_string(),
        other => other.to_string(),
    }
}

fn build_decide_item(question: &DecideQuestion) -> Result<DecideItem, ApiError> {
    let mut prompt = format!("{}\n", question.instructions);
    let candidate_groups = match question.kind.as_str() {
        "predicate" => {
            prompt.push_str("Respond with Yes or No.");
            vec![
                vec!["Yes".to_string(), "No".to_string()],
                vec!["1".to_string(), "0".to_string()],
            ]
        }
        "choice" => {
            let labels = choice_labels(question.choices.len());
            for (label, opt) in labels.iter().zip(&question.choices) {
                let shown = display_choice_value(&opt.value);
                if opt.description.trim().is_empty() {
                    prompt.push_str(&format!("{label}: {shown}\n"));
                } else {
                    prompt.push_str(&format!("{label}: {shown} - {}\n", opt.description));
                }
            }
            prompt.push_str("Respond with the single option label.");
            let mut groups = vec![labels];
            if question.choices.len() <= 10 {
                groups.push((0..question.choices.len()).map(|i| i.to_string()).collect());
            }
            groups
        }
        "score" => {
            let labels = score_labels(question.levels.len());
            for (label, level) in labels.iter().zip(&question.levels) {
                if level.description.trim().is_empty() {
                    prompt.push_str(&format!("{label}: {}\n", level.label));
                } else {
                    prompt.push_str(&format!(
                        "{label}: {} - {}\n",
                        level.label, level.description
                    ));
                }
            }
            if question.levels.len() <= 10 {
                prompt.push_str("Respond with the single score digit.");
            } else {
                prompt.push_str("Respond with the single score letter.");
            }
            vec![labels]
        }
        other => {
            return Err(ApiError::invalid_request(
                "invalid_question_type",
                format!("unsupported question type `{other}`"),
            ));
        }
    };

    Ok(DecideItem {
        question: prompt,
        candidate_groups,
    })
}

impl DecideItem {
    // Only the question being scored needs a copy of the shared KV prefix.
    pub(super) fn messages(&self, evidence: &str) -> [Message; 2] {
        let prompt = format!("Evidence:\n{evidence}\n\nQuestion:\n{}", self.question);
        [
            Message {
                role: "system".to_string(),
                content: Some(Value::String(SYSTEM_FRAMING.to_string())),
                ..Message::default()
            },
            Message {
                role: "user".to_string(),
                content: Some(Value::String(prompt)),
                ..Message::default()
            },
        ]
    }
}

/// Computes stable `(probability, logprob)` pairs via `f64` log-sum-exp.
pub(crate) fn log_softmax_f64(logits: &[f32]) -> Result<Vec<(f64, f64)>, ApiError> {
    if logits.is_empty() {
        return Err(ApiError::internal("decision candidate logits are empty"));
    }
    let mut max_z = f64::NEG_INFINITY;
    for &z in logits {
        let z64 = f64::from(z);
        if !z64.is_finite() {
            return Err(ApiError::internal("non-finite candidate logit"));
        }
        if z64 > max_z {
            max_z = z64;
        }
    }
    let sum_exp: f64 = logits.iter().map(|&z| (f64::from(z) - max_z).exp()).sum();
    let log_z = max_z + sum_exp.ln();
    Ok(logits
        .iter()
        .map(|&z| {
            let logp = f64::from(z) - log_z;
            let p = logp.exp().clamp(0.0, 1.0);
            (p, logp)
        })
        .collect())
}

fn score_question(
    question: &DecideQuestion,
    logits: &[f32],
) -> Result<serde_json::Value, ApiError> {
    let probs = log_softmax_f64(logits)?;
    match question.kind.as_str() {
        "predicate" => {
            if probs.len() != 2 {
                return Err(ApiError::internal(format!(
                    "predicate `{}` expected 2 candidate logits, got {}",
                    question.name,
                    probs.len()
                )));
            }
            let p_yes = probs[0].0;
            let confidence = p_yes.max(1.0 - p_yes);
            Ok(json!({
                "name": question.name,
                "type": "predicate",
                "probability": p_yes,
                "confidence": confidence,
            }))
        }
        "choice" => {
            if probs.len() != question.choices.len() {
                return Err(ApiError::internal(format!(
                    "choice `{}` expected {} candidate logits, got {}",
                    question.name,
                    question.choices.len(),
                    probs.len()
                )));
            }
            let mut best_idx = 0usize;
            let mut best_prob = -1.0_f64;
            let mut entries = Vec::with_capacity(question.choices.len());
            for (idx, (opt, &(prob, logprob))) in question.choices.iter().zip(&probs).enumerate() {
                if prob > best_prob {
                    best_prob = prob;
                    best_idx = idx;
                }
                entries.push(json!({
                    "value": opt.value,
                    "probability": prob,
                    "logprob": logprob,
                }));
            }
            Ok(json!({
                "name": question.name,
                "type": "choice",
                "choice": question.choices[best_idx].value,
                "confidence": best_prob,
                "probabilities": entries,
            }))
        }
        "score" => {
            if probs.len() != question.levels.len() {
                return Err(ApiError::internal(format!(
                    "score `{}` expected {} candidate logits, got {}",
                    question.name,
                    question.levels.len(),
                    probs.len()
                )));
            }
            let denom = (question.levels.len() - 1) as f64;
            let mut expected = 0.0_f64;
            let mut best_prob = -1.0_f64;
            let mut entries = Vec::with_capacity(question.levels.len());
            for (idx, (level, &(prob, logprob))) in question.levels.iter().zip(&probs).enumerate() {
                expected += (idx as f64) * prob;
                if prob > best_prob {
                    best_prob = prob;
                }
                entries.push(json!({
                    "label": level.label,
                    "value": idx,
                    "probability": prob,
                    "logprob": logprob,
                }));
            }
            let score = (expected / denom).clamp(0.0, 1.0);
            Ok(json!({
                "name": question.name,
                "type": "score",
                "score": score,
                "confidence": best_prob,
                "probabilities": entries,
            }))
        }
        other => Err(ApiError::invalid_request(
            "invalid_question_type",
            format!("unsupported question type `{other}`"),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_softmax_f64_is_shift_invariant_and_overflow_safe() {
        let base = log_softmax_f64(&[1.0_f32, 3.0_f32, -2.0_f32]).expect("base");
        let shifted = log_softmax_f64(&[1001.0_f32, 1003.0_f32, 998.0_f32]).expect("shifted");
        let sum: f64 = shifted.iter().map(|(p, _)| *p).sum();
        assert!((sum - 1.0).abs() < 1e-12);
        for ((p1, lp1), (p2, lp2)) in base.iter().zip(&shifted) {
            assert!((p1 - p2).abs() < 1e-12);
            assert!((lp1 - lp2).abs() < 1e-12);
        }
    }

    #[test]
    fn score_labels_use_digits_up_to_ten_and_letters_above_ten() {
        assert_eq!(score_labels(3), vec!["0", "1", "2"]);
        assert_eq!(
            score_labels(10),
            vec!["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]
        );
        let eleven = score_labels(11);
        assert_eq!(eleven.len(), 11);
        assert_eq!(eleven[0], "A");
        assert_eq!(eleven[10], "K");
    }

    #[test]
    fn to_d1_question_disambiguates_bool_vs_string_choices() {
        let q = DecideQuestion {
            name: "flag".to_string(),
            kind: "choice".to_string(),
            instructions: "Pick bool or string".to_string(),
            choices: vec![
                ChoiceOption {
                    value: json!(true),
                    description: String::new(),
                },
                ChoiceOption {
                    value: json!("true"),
                    description: String::new(),
                },
            ],
            levels: Vec::new(),
        };
        let (_, d1q) = to_d1_question(&q).expect("convert");
        let mantle_engine::d1::prompt::D1Question::Choice { criteria, .. } = d1q else {
            panic!("expected Choice");
        };
        assert_eq!(criteria[0].0, "true");
        assert_eq!(criteria[1].0, "\"true\"");
    }

    #[test]
    fn decision_cache_hits_promote_mru_and_evict_lru() {
        let cache = DecisionCache::new(2);
        assert!(cache.is_enabled());

        let k1 = DecisionCacheKey {
            model_id: "m1".to_string(),
            endpoint: DecisionEndpointKind::Decisions,
            canonical_request: "q1".to_string(),
        };
        let k2 = DecisionCacheKey {
            model_id: "m1".to_string(),
            endpoint: DecisionEndpointKind::SystemOne,
            canonical_request: "q2".to_string(),
        };
        let k3 = DecisionCacheKey {
            model_id: "m2".to_string(),
            endpoint: DecisionEndpointKind::Decisions,
            canonical_request: "q1".to_string(),
        };

        cache.insert(k1.clone(), json!({"v": 1}));
        cache.insert(k2.clone(), json!({"v": 2}));
        assert_eq!(cache.len(), 2);

        // Touch k1 so k2 becomes the LRU entry.
        assert_eq!(cache.get(&k1), Some(json!({"v": 1})));

        // Inserting k3 evicts k2 while keeping k1 and k3.
        cache.insert(k3.clone(), json!({"v": 3}));
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.get(&k2), None);
        assert_eq!(cache.get(&k1), Some(json!({"v": 1})));
        assert_eq!(cache.get(&k3), Some(json!({"v": 3})));
    }

    #[test]
    fn decision_cache_zero_capacity_disables_caching() {
        let cache = DecisionCache::new(0);
        assert!(!cache.is_enabled());
        let key = DecisionCacheKey {
            model_id: "m1".to_string(),
            endpoint: DecisionEndpointKind::Decisions,
            canonical_request: "q1".to_string(),
        };
        cache.insert(key.clone(), json!({"v": 1}));
        assert_eq!(cache.len(), 0);
        assert_eq!(cache.get(&key), None);
    }

    #[test]
    fn canonical_json_key_ignores_object_key_order() {
        let mut a = serde_json::Map::new();
        a.insert("b".to_string(), json!(2));
        a.insert("a".to_string(), json!({"y": true, "x": 1}));

        let mut b = serde_json::Map::new();
        b.insert("a".to_string(), json!({"x": 1, "y": true}));
        b.insert("b".to_string(), json!(2));

        let q_a: serde_json::Map<String, serde_json::Value> = [(
            "q".to_string(),
            json!({"type": "noul", "instructions": "ok"}),
        )]
        .into_iter()
        .collect();
        let q_b: serde_json::Map<String, serde_json::Value> = [(
            "q".to_string(),
            json!({"instructions": "ok", "type": "noul"}),
        )]
        .into_iter()
        .collect();

        let key_a = canonical_system_one_key(
            &serde_json::Value::Object(a),
            &q_a,
            mantle_engine::d1::prompt::ScoreReadout::Median,
            None,
            None,
        );
        let key_b = canonical_system_one_key(
            &serde_json::Value::Object(b),
            &q_b,
            mantle_engine::d1::prompt::ScoreReadout::Median,
            None,
            None,
        );
        assert_eq!(key_a, key_b);
    }
}
