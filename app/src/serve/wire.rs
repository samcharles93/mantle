//! Shared wire parsing, validation, and formatting helpers for HTTP endpoints.

use std::collections::{BTreeMap, VecDeque};
use std::convert::Infallible;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::response::sse::{Event, KeepAlive};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use futures_core::Stream;
use mantle_app::template::{self, Message, ToolCall, ToolCallFunction, Value};
use mantle_decoding::constraint::JsonSchema;
use mantle_engine::audio::{SAMPLE_RATE, decode_wav};
use mantle_engine::multimodal::MediaInput;
use serde::{Deserialize, Serialize};

use crate::SamplerOverrides;

use super::error::ApiError;
use super::slots::{EventStream, GenerateOutcome, StreamEvent};

/// Keepalive comment interval for SSE streams (`: keepalive\n\n`).
pub(crate) const SSE_KEEPALIVE_SECS: u64 = 15;

/// Maximum total decoded audio bytes per request (`2 MiB`).
pub(crate) const MAX_AUDIO_BYTES: usize = 2 * 1024 * 1024;

/// Maximum total decoded image bytes per request (`8 MiB`).
pub(crate) const MAX_IMAGE_BYTES: usize = 8 * 1024 * 1024;

/// Mantle execution metadata attached to non-streaming and terminal responses.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct MantleRunMeta {
    pub backend: String,
    pub prompt_tps: f64,
    pub gen_tps: f64,
    pub stop_reason: &'static str,
}

impl From<&GenerateOutcome> for MantleRunMeta {
    fn from(outcome: &GenerateOutcome) -> Self {
        Self {
            backend: outcome.backend.clone(),
            prompt_tps: outcome.prompt_tps,
            gen_tps: outcome.gen_tps,
            stop_reason: outcome.stop_reason,
        }
    }
}

/// OpenAI `stop` field accepting either a single string or a list of strings.
#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub(crate) enum StopInput {
    Single(String),
    Multiple(Vec<String>),
}

impl StopInput {
    pub(crate) fn into_vec(self) -> Vec<String> {
        match self {
            Self::Single(s) => vec![s],
            Self::Multiple(list) => list,
        }
    }
}

/// Returns the current Unix timestamp in seconds.
pub(crate) fn unix_timestamp_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// Standard `15s` SSE comment keepalive used across all streaming endpoints.
pub(crate) fn sse_keepalive() -> KeepAlive {
    KeepAlive::new()
        .interval(Duration::from_secs(SSE_KEEPALIVE_SECS))
        .text("keepalive")
}

/// Protocol-specific encoder translating [`StreamEvent`] into SSE frames.
pub(crate) trait StreamEncoder: Unpin {
    /// Appends SSE frames for `event` into `out`; returns `true` when the
    /// stream should terminate after draining `out`.
    fn on_event(&mut self, event: StreamEvent, out: &mut VecDeque<Event>) -> bool;
}

/// Generic SSE [`Stream`] owning [`EventStream`] directly so client disconnect
/// drops the inner stream and immediately triggers [`super::slots::CancelOnDrop`].
pub(crate) struct MappedSseStream<E: StreamEncoder> {
    inner: EventStream,
    encoder: E,
    pending: VecDeque<Event>,
    finished: bool,
}

impl<E: StreamEncoder> MappedSseStream<E> {
    pub(crate) fn new(inner: EventStream, encoder: E, initial: VecDeque<Event>) -> Self {
        Self {
            inner,
            encoder,
            pending: initial,
            finished: false,
        }
    }
}

impl<E: StreamEncoder> Stream for MappedSseStream<E> {
    type Item = Result<Event, Infallible>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        loop {
            if let Some(ev) = this.pending.pop_front() {
                return Poll::Ready(Some(Ok(ev)));
            }
            if this.finished {
                return Poll::Ready(None);
            }
            match Pin::new(&mut this.inner).poll_next(cx) {
                Poll::Ready(Some(stream_event)) => {
                    let event = match stream_event {
                        StreamEvent::Error(err) => {
                            StreamEvent::Error(normalize_media_engine_error(err))
                        }
                        other => other,
                    };
                    if this.encoder.on_event(event, &mut this.pending) {
                        this.finished = true;
                    }
                }
                Poll::Ready(None) => {
                    this.finished = true;
                    return Poll::Ready(None);
                }
                Poll::Pending => return Poll::Pending,
            }
        }
    }
}

/// Trims an optional model identifier, turning empty strings into `None`.
pub(crate) fn normalize_optional_model(model: Option<String>) -> Option<String> {
    model.and_then(|raw| {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        }
    })
}

/// Maps `reasoning.effort` / `reasoning_effort` to `(effort, disable_thinking)`.
/// `"none"` disables thinking; other non-empty strings pass through.
pub(crate) fn parse_reasoning_effort(effort: Option<&str>) -> (Option<String>, bool) {
    match effort.map(str::trim).filter(|s| !s.is_empty()) {
        Some(level) if level.eq_ignore_ascii_case("none") => (None, true),
        Some(level) => (Some(level.to_string()), false),
        None => (None, false),
    }
}

/// Per-request sampling inputs accepted on `/v1/chat/completions` and `/v1/responses`.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct SamplingInput {
    pub temperature: Option<f32>,
    pub top_k: Option<i32>,
    pub top_p: Option<f32>,
    pub min_p: Option<f32>,
    pub repeat_penalty: Option<f32>,
    pub seed: Option<i64>,
}

/// Validates and converts per-request sampling parameters.
pub(crate) fn validate_sampling(input: SamplingInput) -> Result<SamplerOverrides, ApiError> {
    if let Some(t) = input.temperature
        && (!t.is_finite() || t < 0.0)
    {
        return Err(ApiError::invalid_request(
            "invalid_temperature",
            "temperature must be a finite number >= 0",
        ));
    }
    if let Some(k) = input.top_k
        && k < 0
    {
        return Err(ApiError::invalid_request(
            "invalid_top_k",
            "top_k must be >= 0",
        ));
    }
    if let Some(p) = input.top_p
        && (!p.is_finite() || p <= 0.0 || p > 1.0)
    {
        return Err(ApiError::invalid_request(
            "invalid_top_p",
            "top_p must be a finite number in (0, 1]",
        ));
    }
    if let Some(p) = input.min_p
        && (!p.is_finite() || !(0.0..=1.0).contains(&p))
    {
        return Err(ApiError::invalid_request(
            "invalid_min_p",
            "min_p must be a finite number in [0, 1]",
        ));
    }
    if let Some(rp) = input.repeat_penalty
        && (!rp.is_finite() || rp <= 0.0)
    {
        return Err(ApiError::invalid_request(
            "invalid_repeat_penalty",
            "repeat_penalty must be a finite number > 0",
        ));
    }
    Ok(SamplerOverrides {
        temperature: input.temperature,
        top_k: input.top_k,
        top_p: input.top_p,
        min_p: input.min_p,
        repeat_penalty: input.repeat_penalty,
        seed: input.seed,
    })
}

/// Parses OpenAI Chat Completions `response_format` into a compiled [`JsonSchema`].
pub(crate) fn parse_response_format_chat(
    raw: Option<&serde_json::Value>,
) -> Result<Option<JsonSchema>, ApiError> {
    let Some(val) = raw else {
        return Ok(None);
    };
    let obj = val.as_object().ok_or_else(|| {
        ApiError::invalid_request("invalid_request", "response_format must be a JSON object")
    })?;
    parse_format_object(obj, false)
}

/// Parses OpenAI Responses API `text` options (`text.format`) into a compiled [`JsonSchema`].
pub(crate) fn parse_response_format_responses(
    raw: Option<&serde_json::Value>,
) -> Result<Option<JsonSchema>, ApiError> {
    let Some(val) = raw else {
        return Ok(None);
    };
    let text_obj = val.as_object().ok_or_else(|| {
        ApiError::invalid_request("invalid_request", "text must be a JSON object")
    })?;
    let Some(format_val) = text_obj.get("format") else {
        return Ok(None);
    };
    if format_val.is_null() {
        return Ok(None);
    }
    let format_obj = format_val.as_object().ok_or_else(|| {
        ApiError::invalid_request("invalid_request", "text.format must be a JSON object")
    })?;
    parse_format_object(format_obj, true)
}

fn parse_format_object(
    obj: &serde_json::Map<String, serde_json::Value>,
    allow_top_level_schema: bool,
) -> Result<Option<JsonSchema>, ApiError> {
    let ty = obj
        .get("type")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| {
            ApiError::invalid_request(
                "invalid_request",
                "response format requires a string `type` field",
            )
        })?;
    match ty {
        "text" => Ok(None),
        "json_object" => Ok(Some(JsonSchema::any_object())),
        "json_schema" => {
            let schema_holder = if allow_top_level_schema && obj.contains_key("schema") {
                obj
            } else {
                obj.get("json_schema")
                    .and_then(serde_json::Value::as_object)
                    .ok_or_else(|| {
                        ApiError::invalid_request(
                            "invalid_request",
                            "json_schema response format requires a `json_schema` object",
                        )
                    })?
            };
            if let Some(name) = schema_holder.get("name")
                && name.as_str().map(str::trim).is_none_or(str::is_empty)
            {
                return Err(ApiError::invalid_request(
                    "invalid_request",
                    "json_schema.name must be a non-empty string",
                ));
            }
            let schema_val = schema_holder.get("schema").ok_or_else(|| {
                ApiError::invalid_request(
                    "invalid_request",
                    "json_schema response format requires a `schema` field",
                )
            })?;
            let schema_str = serde_json::to_string(schema_val).map_err(|err| {
                ApiError::invalid_request("invalid_request", format!("invalid schema: {err}"))
            })?;
            let schema = JsonSchema::parse(&schema_str).map_err(|err| {
                ApiError::invalid_request("invalid_request", format!("invalid JSON schema: {err}"))
            })?;
            Ok(Some(schema))
        }
        other => Err(ApiError::invalid_request(
            "invalid_request",
            format!("unsupported response format type `{other}`"),
        )),
    }
}

/// Maps OpenAI message roles to template roles. `"developer"` maps to
/// `"system"` so every chat template (ChatML, Qwen3, Mistral3, Gemma3/4)
/// renders it in the system slot.
pub(crate) fn normalize_role(role: &str) -> Result<&'static str, ApiError> {
    match role.trim().to_ascii_lowercase().as_str() {
        "system" | "developer" => Ok("system"),
        "user" => Ok("user"),
        "assistant" => Ok("assistant"),
        "tool" => Ok("tool"),
        other => Err(ApiError::invalid_request(
            "invalid_role",
            format!("unsupported message role `{other}`"),
        )),
    }
}

/// Normalizes engine-level media capability errors (such as missing vision
/// towers) into `400 unsupported_media` for HTTP and SSE callers.
pub(crate) fn normalize_media_engine_error(err: ApiError) -> ApiError {
    if err.code == "internal_error" {
        let lower = err.message.to_ascii_lowercase();
        if lower.contains("no vision tower")
            || lower.contains("vision tower declared")
            || lower.contains("cannot take images")
        {
            return ApiError::invalid_request("unsupported_media", err.message);
        }
    }
    err
}

pub(crate) fn append_audio(media: &mut Arc<MediaInput>, wav: Vec<u8>) -> Result<(), ApiError> {
    let bytes = media.audio.iter().map(Vec::len).sum::<usize>();
    if wav.len() > MAX_AUDIO_BYTES.saturating_sub(bytes) {
        return Err(ApiError::invalid_request(
            "audio_too_large",
            "audio history exceeds 2 MiB",
        ));
    }
    Arc::make_mut(media).audio.push(wav);
    Ok(())
}

pub(crate) fn append_image(media: &mut Arc<MediaInput>, image: Vec<u8>) -> Result<(), ApiError> {
    let bytes = media.images.iter().map(Vec::len).sum::<usize>();
    if image.len() > MAX_IMAGE_BYTES.saturating_sub(bytes) {
        return Err(ApiError::invalid_request(
            "image_too_large",
            "image history exceeds 8 MiB",
        ));
    }
    Arc::make_mut(media).images.push(image);
    Ok(())
}

fn is_supported_image_bytes(bytes: &[u8]) -> bool {
    bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a])
        || (bytes.len() >= 3 && bytes.starts_with(&[0xff, 0xd8]))
}

fn decode_image_data_url(url: &str) -> Result<Vec<u8>, ApiError> {
    let Some(rest) = url.strip_prefix("data:") else {
        return Err(ApiError::invalid_request(
            "unsupported_media",
            "remote image URLs are not supported; pass a base64 data: URL",
        ));
    };
    let Some((meta, b64)) = rest.split_once(',') else {
        return Err(ApiError::invalid_request(
            "invalid_image",
            "image data URL must contain `,`",
        ));
    };
    let Some(mime) = meta.strip_suffix(";base64") else {
        return Err(ApiError::invalid_request(
            "unsupported_media",
            "image data URL must use base64 encoding",
        ));
    };
    if !mime.eq_ignore_ascii_case("image/png")
        && !mime.eq_ignore_ascii_case("image/jpeg")
        && !mime.eq_ignore_ascii_case("image/jpg")
    {
        return Err(ApiError::invalid_request(
            "unsupported_media",
            format!(
                "unsupported image media type `{mime}`; only image/png and image/jpeg are supported"
            ),
        ));
    }
    let bytes = STANDARD
        .decode(b64)
        .map_err(|e| ApiError::invalid_request("invalid_image", format!("invalid base64: {e}")))?;
    if !is_supported_image_bytes(&bytes) {
        return Err(ApiError::invalid_request(
            "invalid_image",
            "image data must be a non-empty PNG or JPEG",
        ));
    }
    Ok(bytes)
}

fn extract_image_url<'a>(part: &'a serde_json::Value, ty: &str) -> Result<&'a str, ApiError> {
    let url = part
        .get("image_url")
        .and_then(|v| {
            v.as_str()
                .or_else(|| v.get("url").and_then(serde_json::Value::as_str))
        })
        .ok_or_else(|| {
            ApiError::invalid_request("invalid_image", format!("{ty}.image_url must be a string"))
        })?;
    Ok(url)
}

pub(crate) fn message_content(
    role: &str,
    content: Option<&serde_json::Value>,
    media: &mut Arc<MediaInput>,
) -> Result<Value, ApiError> {
    let Some(content) = content else {
        return Ok(Value::String(String::new()));
    };
    let is_media = |part: &serde_json::Value| {
        matches!(
            part["type"].as_str(),
            Some("input_audio" | "image_url" | "input_image")
        )
    };
    let Some(parts) = content
        .as_array()
        .filter(|parts| role == "user" && parts.iter().any(is_media))
    else {
        return extract_text_from_content(content).map(Value::String);
    };
    let mut blocks = Vec::with_capacity(parts.len());
    for part in parts {
        match part["type"].as_str() {
            Some("input_audio") => {
                let input = &part["input_audio"];
                if input["format"] != "wav" {
                    return Err(ApiError::invalid_request(
                        "unsupported_media",
                        "input_audio.format must be wav",
                    ));
                }
                let data = input["data"].as_str().ok_or_else(|| {
                    ApiError::invalid_request(
                        "invalid_audio",
                        "input_audio.data must be a base64 string",
                    )
                })?;
                let wav = STANDARD.decode(data).map_err(|e| {
                    ApiError::invalid_request("invalid_audio", format!("invalid base64: {e}"))
                })?;
                let (samples, rate) = decode_wav(&wav)
                    .map_err(|e| ApiError::invalid_request("invalid_audio", e.to_string()))?;
                if rate != SAMPLE_RATE
                    || samples.is_empty()
                    || samples.iter().any(|s| !s.is_finite())
                {
                    return Err(ApiError::invalid_request(
                        "invalid_audio",
                        format!("expected non-empty {SAMPLE_RATE} Hz WAV with finite samples"),
                    ));
                }
                append_audio(media, wav)?;
                blocks.push(json_to_template_value(
                    &serde_json::json!({"type": "audio"}),
                )?);
            }
            Some(ty @ ("image_url" | "input_image")) => {
                let url = extract_image_url(part, ty)?;
                let image = decode_image_data_url(url)?;
                append_image(media, image)?;
                blocks.push(json_to_template_value(
                    &serde_json::json!({"type": "image"}),
                )?);
            }
            _ => {
                let text = extract_text_parts(std::slice::from_ref(part))?;
                blocks.push(json_to_template_value(
                    &serde_json::json!({"type": "text", "text": text}),
                )?);
            }
        }
    }
    Ok(Value::Array(blocks))
}

pub(crate) fn is_unsupported_media_type(ty: &str) -> bool {
    matches!(
        ty,
        "input_image" | "input_audio" | "input_file" | "image_url" | "image" | "audio" | "file"
    )
}

/// Extracts plain text from an OpenAI content field (string, null, or array of
/// content parts). Rejects image/audio/file parts with `400 unsupported_media`.
pub(crate) fn extract_text_from_content(content: &serde_json::Value) -> Result<String, ApiError> {
    match content {
        serde_json::Value::Null => Ok(String::new()),
        serde_json::Value::String(s) => Ok(s.clone()),
        serde_json::Value::Array(parts) => extract_text_parts(parts),
        _ => Err(ApiError::invalid_request(
            "invalid_content",
            "message content must be a string or array of content parts",
        )),
    }
}

fn extract_text_parts(parts: &[serde_json::Value]) -> Result<String, ApiError> {
    let mut out = String::new();
    for part in parts {
        let Some(obj) = part.as_object() else {
            return Err(ApiError::invalid_request(
                "invalid_content_part",
                "content part must be a JSON object",
            ));
        };
        let Some(ty) = obj.get("type").and_then(serde_json::Value::as_str) else {
            return Err(ApiError::invalid_request(
                "invalid_content_part",
                "content part is missing `type`",
            ));
        };
        if is_unsupported_media_type(ty) {
            return Err(ApiError::invalid_request(
                "unsupported_media",
                format!("media content part `{ty}` is not supported"),
            ));
        }
        match ty {
            "text" | "input_text" | "output_text" | "summary_text" | "reasoning_text" => {
                if let Some(text) = obj.get("text").and_then(serde_json::Value::as_str) {
                    out.push_str(text);
                }
            }
            "refusal" => {
                if let Some(text) = obj.get("refusal").and_then(serde_json::Value::as_str) {
                    out.push_str(text);
                }
            }
            other => {
                return Err(ApiError::invalid_request(
                    "invalid_content_part",
                    format!("unsupported content part type `{other}`"),
                ));
            }
        }
    }
    Ok(out)
}

/// Converts a `serde_json::Value` into a template [`Value`].
pub(crate) fn json_to_template_value(value: &serde_json::Value) -> Result<Value, ApiError> {
    serde_json::from_value::<Value>(value.clone()).map_err(|err| {
        ApiError::invalid_request("invalid_json", format!("invalid JSON value: {err}"))
    })
}

/// Normalizes either Responses flat function tools
/// (`{"type":"function","name":...,"description":...,"parameters":...}`) or
/// Chat Completions nested function tools
/// (`{"type":"function","function":{"name":...}}`) into the canonical
/// Chat Completions template schema expected by Mantle's chat templates.
pub(crate) fn normalize_tools(raw_tools: &[serde_json::Value]) -> Result<Vec<Value>, ApiError> {
    let mut out = Vec::with_capacity(raw_tools.len());
    for (idx, raw) in raw_tools.iter().enumerate() {
        let Some(obj) = raw.as_object() else {
            return Err(ApiError::invalid_request(
                "invalid_tool",
                format!("tool at index {idx} must be a JSON object"),
            ));
        };
        let tool_type = obj
            .get("type")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("function");
        if tool_type != "function" {
            return Err(ApiError::invalid_request(
                "invalid_tool",
                format!("unsupported tool type `{tool_type}` at index {idx}"),
            ));
        }

        let fn_source = obj
            .get("function")
            .and_then(serde_json::Value::as_object)
            .unwrap_or(obj);
        let Some(name) = fn_source
            .get("name")
            .and_then(serde_json::Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            return Err(ApiError::invalid_request(
                "invalid_tool",
                format!("function tool at index {idx} is missing a non-empty `name`"),
            ));
        };

        let mut function_map = BTreeMap::new();
        function_map.insert("name".to_string(), Value::String(name.to_string()));
        if let Some(desc) = fn_source
            .get("description")
            .and_then(serde_json::Value::as_str)
            && !desc.is_empty()
        {
            function_map.insert("description".to_string(), Value::String(desc.to_string()));
        }
        if let Some(params) = fn_source.get("parameters")
            && !params.is_null()
        {
            function_map.insert("parameters".to_string(), json_to_template_value(params)?);
        }

        let canonical = Value::Object(BTreeMap::from([
            ("type".to_string(), Value::String("function".to_string())),
            ("function".to_string(), Value::Object(function_map)),
        ]));
        out.push(canonical);
    }
    Ok(out)
}

/// Applies `tool_choice` (`"auto"`, `"none"`, `"required"`, or named function
/// object in either Responses or Chat Completions shape) to normalized tools.
pub(crate) fn apply_tool_choice(
    tools: Vec<Value>,
    tool_choice: Option<&serde_json::Value>,
) -> Result<Vec<Value>, ApiError> {
    let Some(choice) = tool_choice else {
        return Ok(tools);
    };
    if choice.is_null() {
        return Ok(tools);
    }
    if let Some(mode) = choice.as_str() {
        return match mode {
            "auto" => Ok(tools),
            "none" => Ok(Vec::new()),
            "required" => {
                if tools.is_empty() {
                    return Err(ApiError::invalid_request(
                        "invalid_tool_choice",
                        "tool_choice `required` requires at least one declared tool",
                    ));
                }
                Ok(tools)
            }
            other => Err(ApiError::invalid_request(
                "invalid_tool_choice",
                format!("unsupported tool_choice `{other}`"),
            )),
        };
    }
    let Some(obj) = choice.as_object() else {
        return Err(ApiError::invalid_request(
            "invalid_tool_choice",
            "tool_choice must be a string or function selector object",
        ));
    };
    let ty = obj
        .get("type")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("");
    if ty != "function" {
        return Err(ApiError::invalid_request(
            "invalid_tool_choice",
            format!("unsupported tool_choice type `{ty}`"),
        ));
    }
    let name = obj
        .get("name")
        .and_then(serde_json::Value::as_str)
        .or_else(|| {
            obj.get("function")
                .and_then(serde_json::Value::as_object)
                .and_then(|f| f.get("name"))
                .and_then(serde_json::Value::as_str)
        })
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            ApiError::invalid_request(
                "invalid_tool_choice",
                "function tool_choice requires a non-empty function `name`",
            )
        })?;

    let filtered: Vec<Value> = tools
        .into_iter()
        .filter(|t| {
            t.get("function")
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
                .is_some_and(|n| n == name)
        })
        .collect();
    if filtered.is_empty() {
        return Err(ApiError::invalid_request(
            "invalid_tool_choice",
            format!("tool_choice references undeclared function `{name}`"),
        ));
    }
    Ok(filtered)
}

/// Parses a wire `arguments` value (JSON string or JSON object) into a
/// template [`Value`].
pub(crate) fn parse_tool_arguments(raw: &serde_json::Value) -> Option<Value> {
    match raw {
        serde_json::Value::Null => None,
        serde_json::Value::String(text) => {
            let trimmed = text.trim();
            if trimmed.is_empty() {
                None
            } else {
                serde_json::from_str::<Value>(trimmed)
                    .ok()
                    .or_else(|| Some(Value::String(text.clone())))
            }
        }
        other => serde_json::from_value::<Value>(other.clone()).ok(),
    }
}

/// Formats parsed [`ToolCallFunction::arguments`] as a JSON string for wire
/// responses (`"{}"` when absent).
pub(crate) fn tool_call_arguments_json(args: Option<&Value>) -> String {
    match args {
        None => "{}".to_string(),
        Some(Value::String(s)) if !s.is_empty() => s.clone(),
        Some(Value::String(_)) => "{}".to_string(),
        Some(v) => template::json_string(v).unwrap_or_else(|_| "{}".to_string()),
    }
}

/// Builds a [`ToolCall`] from wire fields.
pub(crate) fn make_tool_call(id: String, name: String, arguments: Option<Value>) -> ToolCall {
    ToolCall {
        id,
        call_type: "function".to_string(),
        function: ToolCallFunction { name, arguments },
    }
}

/// Looks up the function name for a `tool_call_id` by scanning prior messages.
pub(crate) fn resolve_tool_name(
    messages: &[impl std::borrow::Borrow<Message>],
    call_id: &str,
) -> String {
    for message in messages.iter().rev() {
        for call in &message.borrow().tool_calls {
            if call.id == call_id {
                return call.function.name.clone();
            }
        }
    }
    String::new()
}

/// Converts a completed [`GenerateOutcome`] into the canonical assistant
/// [`Message`] stored for subsequent turns.
pub(crate) fn assistant_message_from_outcome(outcome: &GenerateOutcome) -> Message {
    Message {
        role: "assistant".to_string(),
        content: if outcome.text.is_empty() && !outcome.tool_calls.is_empty() {
            None
        } else {
            Some(Value::String(outcome.text.clone()))
        },
        reasoning_content: (!outcome.reasoning.is_empty()).then(|| outcome.reasoning.clone()),
        tool_calls: outcome.tool_calls.clone(),
        name: String::new(),
        tool_call_id: String::new(),
    }
}

/// Maps internal stop reasons to OpenAI `finish_reason` (`"stop"`, `"length"`,
/// or `"tool_calls"`).
pub(crate) fn finish_reason_for(outcome: &GenerateOutcome) -> &'static str {
    if !outcome.tool_calls.is_empty() {
        "tool_calls"
    } else if matches!(outcome.stop_reason, "length" | "context") {
        "length"
    } else {
        "stop"
    }
}

/// Drains an [`EventStream`] for a non-streaming request until completion or
/// error.
pub(crate) async fn collect_outcome(stream: &mut EventStream) -> Result<GenerateOutcome, ApiError> {
    while let Some(event) = stream.next_event().await {
        match event {
            StreamEvent::Done(outcome) => return Ok(outcome),
            StreamEvent::Error(err) => return Err(normalize_media_engine_error(err)),
            StreamEvent::ReasoningDelta(_)
            | StreamEvent::TextDelta(_)
            | StreamEvent::ToolCallStart { .. }
            | StreamEvent::ToolCallArgsDelta { .. }
            | StreamEvent::ToolCallDone { .. }
            | StreamEvent::ToolCalls(_) => {}
        }
    }
    Err(ApiError::service_unavailable(
        "stream_closed",
        "generation worker closed stream before completion",
    ))
}

/// Replaces or prepends the leading `system` message with `instructions`.
pub(crate) fn apply_instructions(
    messages: &mut Vec<std::sync::Arc<Message>>,
    instructions: Option<&str>,
) {
    let Some(inst) = instructions.map(str::trim).filter(|s| !s.is_empty()) else {
        return;
    };
    let sys = Message {
        role: "system".to_string(),
        content: Some(Value::String(inst.to_string())),
        ..Message::default()
    };
    if messages
        .first()
        .is_some_and(|m| m.role == "system" || m.role == "developer")
    {
        messages[0] = sys.into();
    } else {
        messages.insert(0, sys.into());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::StatusCode;

    #[test]
    fn normalize_media_engine_error_maps_missing_vision_tower_to_400() {
        let vision_err = normalize_media_engine_error(ApiError::internal("media: no vision tower"));
        assert_eq!(vision_err.status, StatusCode::BAD_REQUEST);
        assert_eq!(vision_err.code, "unsupported_media");

        let backend_err = normalize_media_engine_error(ApiError::internal(
            "this backend cannot take images, video or audio",
        ));
        assert_eq!(backend_err.status, StatusCode::BAD_REQUEST);
        assert_eq!(backend_err.code, "unsupported_media");

        let other_err = normalize_media_engine_error(ApiError::internal("cuda OOM"));
        assert_eq!(other_err.status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(other_err.code, "internal_error");
    }
}
