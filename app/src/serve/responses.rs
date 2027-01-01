//! OpenAI Responses API endpoints:
//! - `POST /v1/responses` (non-streaming JSON, SSE streaming, and `background: true`)
//! - `GET /v1/responses/{id}` (polling JSON and `?stream=true&starting_after=N` resume)
//! - `POST /v1/responses/{id}/cancel`
//! - `DELETE /v1/responses/{id}`

use std::collections::VecDeque;
use std::sync::Arc;

use axum::Json;
use axum::extract::{Path, Query, State};
use axum::http::HeaderMap;
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use mantle_app::template::{Message, ToolCall, Value};
use mantle_engine::multimodal::MediaInput;
use serde::{Deserialize, Serialize};
use serde_json::json;

use super::ServeState;
use super::background::{BackgroundJob, BackgroundRegistry, CancelResult, StreamLog};
use super::error::ApiError;
use super::slots::{EventStream, GenerateJob, GenerateOutcome, StreamEvent};
use super::store::{ResponseRecord, ResponseStore};
use super::wire::{
    MantleRunMeta, MappedSseStream, SamplingInput, StopInput, StreamEncoder, apply_instructions,
    apply_tool_choice, assistant_message_from_outcome, collect_outcome, extract_text_from_content,
    is_unsupported_media_type, make_tool_call, message_content, normalize_media_engine_error,
    normalize_optional_model, normalize_role, normalize_tools, parse_reasoning_effort,
    parse_response_format_responses, parse_tool_arguments, resolve_tool_name, sse_keepalive,
    tool_call_arguments_json, unix_timestamp_secs, validate_sampling,
};

#[derive(Debug, Deserialize)]
pub(crate) struct CreateResponseRequest {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    previous_response_id: Option<String>,
    #[serde(default)]
    instructions: Option<String>,
    #[serde(default)]
    input: Option<ResponsesInput>,
    #[serde(default)]
    tools: Vec<serde_json::Value>,
    #[serde(default)]
    tool_choice: Option<serde_json::Value>,
    #[serde(default)]
    max_output_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_k: Option<i32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    repeat_penalty: Option<f32>,
    #[serde(default)]
    seed: Option<i64>,
    #[serde(default)]
    stop: Option<StopInput>,
    #[serde(default)]
    reasoning: Option<ReasoningOptions>,
    #[serde(default)]
    text: Option<serde_json::Value>,
    #[serde(default = "default_store")]
    store: bool,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    background: bool,
}

#[derive(Debug, Default, Deserialize)]
pub(crate) struct GetResponseQuery {
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    starting_after: Option<u64>,
}

fn default_store() -> bool {
    true
}

#[derive(Debug, Deserialize)]
struct ReasoningOptions {
    #[serde(default)]
    effort: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum ResponsesInput {
    Text(String),
    Items(Vec<serde_json::Value>),
}

#[derive(Clone, Debug, Serialize)]
struct InputTokensDetails {
    cached_tokens: usize,
}

#[derive(Clone, Debug, Serialize)]
struct OutputTokensDetails {
    reasoning_tokens: usize,
}

#[derive(Clone, Debug, Serialize)]
struct ResponsesUsage {
    input_tokens: usize,
    output_tokens: usize,
    total_tokens: usize,
    input_tokens_details: InputTokensDetails,
    output_tokens_details: OutputTokensDetails,
}

#[derive(Clone, Debug, Serialize)]
struct ResponseError {
    code: String,
    message: String,
}

#[derive(Clone, Debug, Serialize)]
struct ResponseObject {
    id: String,
    object: &'static str,
    created_at: i64,
    status: &'static str,
    model: String,
    previous_response_id: Option<String>,
    background: bool,
    error: Option<ResponseError>,
    incomplete_details: Option<serde_json::Value>,
    output: Vec<serde_json::Value>,
    usage: Option<ResponsesUsage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mantle: Option<MantleRunMeta>,
}

/// `POST /v1/responses` handler.
pub(crate) async fn create_response(
    State(state): State<ServeState>,
    headers: HeaderMap,
    Json(req): Json<CreateResponseRequest>,
) -> Result<Response, ApiError> {
    if req.background {
        if !req.store {
            return Err(ApiError::invalid_request(
                "background_requires_store",
                "background responses require `store: true`",
            ));
        }
        if state.store.capacity() == 0 {
            return Err(ApiError::invalid_request(
                "background_requires_store",
                "background responses require response storage (--max-responses > 0)",
            ));
        }
    }

    let previous_response_id = req
        .previous_response_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    let (mut messages, mut media) = match previous_response_id.as_deref() {
        Some(prev_id) => {
            if let Some(active) = state.background.get_active(prev_id) {
                return Err(ApiError::invalid_request(
                    "previous_response_not_ready",
                    format!(
                        "previous response {prev_id} is not completed (status: {})",
                        active.status()
                    ),
                ));
            }
            let parent = state.store.get(prev_id).ok_or_else(|| {
                ApiError::not_found(
                    "previous_response_not_found",
                    format!("previous response not found: {prev_id}"),
                )
            })?;
            let status = parent
                .response
                .get("status")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("completed");
            if status != "completed" {
                return Err(ApiError::invalid_request(
                    "previous_response_not_completed",
                    format!("previous response {prev_id} cannot be chained (status: {status})"),
                ));
            }
            (parent.messages.clone(), Arc::clone(&parent.media))
        }
        None => (Vec::new(), Arc::default()),
    };

    apply_instructions(&mut messages, req.instructions.as_deref());
    if let Some(input) = req.input {
        append_input_messages(&mut messages, &mut media, input)?;
    }
    if messages.is_empty() {
        return Err(ApiError::invalid_request(
            "invalid_input",
            "responses request requires non-empty `input` or `previous_response_id`",
        ));
    }

    let normalized_tools = normalize_tools(&req.tools)?;
    let tools = apply_tool_choice(normalized_tools, req.tool_choice.as_ref())?;
    let sampling = validate_sampling(SamplingInput {
        temperature: req.temperature,
        top_k: req.top_k,
        top_p: req.top_p,
        min_p: req.min_p,
        repeat_penalty: req.repeat_penalty,
        seed: req.seed,
    })?;
    let response_format = parse_response_format_responses(req.text.as_ref())?;
    let (reasoning_effort, disable_thinking) =
        parse_reasoning_effort(req.reasoning.as_ref().and_then(|r| r.effort.as_deref()));

    // Only the renderer needs a contiguous slice. Retained turns share their
    // message bodies even when a child replaces instructions or adds a call.
    let history = (req.store && state.store.capacity() > 0).then(|| messages.clone());
    let model = normalize_optional_model(req.model);
    let lookup_index = super::resolve_lookup_header(&state, &headers, model.as_deref()).await?;
    let job = GenerateJob {
        final_only: !req.stream,
        model,
        messages: messages.into_iter().map(Arc::unwrap_or_clone).collect(),
        media: Arc::clone(&media),
        tools,
        max_output_tokens: req.max_output_tokens,
        sampling,
        stop: req.stop.map(StopInput::into_vec).unwrap_or_default(),
        reasoning_effort,
        disable_thinking,
        reasoning_budget: -1,
        lookup_index,
        response_format,
    };

    let mut stream = state.slots.generate(job)?;
    let response_id = state.store.next_id();
    let created_at = unix_timestamp_secs();
    let model_id = stream.model_id().to_string();

    if req.background {
        let stream_log = req.stream.then(|| Arc::new(StreamLog::new()));
        let bg_job = Arc::new(BackgroundJob::new(
            response_id.clone(),
            created_at,
            model_id.clone(),
            previous_response_id.clone(),
            stream.started_handle(),
            stream.cancel_handle(),
            stream_log.clone(),
        ));
        state.background.register(Arc::clone(&bg_job));
        let initial_status = if bg_job.is_started() {
            "in_progress"
        } else {
            "queued"
        };
        let initial_payload = pending_response_json(
            &response_id,
            created_at,
            &model_id,
            previous_response_id.as_deref(),
            initial_status,
            None,
        );
        if let Some(ref log) = stream_log {
            log.push(
                "response.created",
                json!({
                    "type": "response.created",
                    "response": &initial_payload,
                }),
            );
        }
        let stored_history = history.unwrap_or_default();
        tokio::spawn(run_background_job(
            Arc::clone(&bg_job),
            stream,
            stored_history,
            media,
            Arc::clone(&state.store),
            Arc::clone(&state.background),
            initial_status == "in_progress",
        ));
        if let Some(log) = stream_log {
            return Ok(Sse::new(log.tail(None))
                .keep_alive(sse_keepalive())
                .into_response());
        }
        return Ok(Json(initial_payload).into_response());
    }

    if req.stream {
        let initial = VecDeque::from([sse_event(
            "response.created",
            json!({
                "type": "response.created",
                "response": {
                    "id": response_id,
                    "object": "response",
                    "created_at": created_at,
                    "status": "in_progress",
                    "model": model_id,
                    "previous_response_id": previous_response_id,
                    "background": false,
                    "output": [],
                }
            }),
        )]);
        let encoder = ResponsesEncoder {
            meta: ResponsesStreamMeta {
                id: response_id,
                created_at,
                previous_response_id,
                history,
                media,
                response_store: Arc::clone(&state.store),
            },
            items: ResponsesItemEncoder::default(),
        };
        let sse_stream = MappedSseStream::new(stream, encoder, initial);
        return Ok(Sse::new(sse_stream)
            .keep_alive(sse_keepalive())
            .into_response());
    }

    let outcome = collect_outcome(&mut stream).await?;
    let payload = build_response_object(
        response_id.clone(),
        created_at,
        previous_response_id,
        false,
        "completed",
        &outcome,
    );
    let Some(mut stored_messages) = history else {
        return Ok(Json(payload).into_response());
    };
    let payload_value = serde_json::to_value(&payload)
        .map_err(|err| ApiError::internal(format!("serialize response: {err}")))?;
    let response = Json(&payload_value).into_response();
    stored_messages.push(Arc::new(assistant_message_from_outcome(&outcome)));
    state.store.insert(ResponseRecord {
        id: response_id,
        created_at_unix: u64::try_from(created_at).unwrap_or(0),
        messages: stored_messages,
        media,
        response: payload_value,
    });
    Ok(response)
}

/// `GET /v1/responses/{id}` handler.
pub(crate) async fn get_response(
    State(state): State<ServeState>,
    Path(id): Path<String>,
    Query(query): Query<GetResponseQuery>,
) -> Result<Response, ApiError> {
    if query.stream {
        if let Some(log) = state.background.get_stream_log(&id) {
            return Ok(Sse::new(log.tail(query.starting_after))
                .keep_alive(sse_keepalive())
                .into_response());
        }
        if state.background.get_active(&id).is_some() || state.store.get(&id).is_some() {
            return Err(ApiError::invalid_request(
                "stream_not_available",
                "response was not created with streaming enabled",
            ));
        }
        return Err(ApiError::not_found(
            "response_not_found",
            format!("response not found: {id}"),
        ));
    }

    if let Some(job) = state.background.get_active(&id) {
        let payload = job.snapshot_json(|status| {
            pending_response_json(
                &job.id,
                job.created_at,
                &job.model,
                job.previous_response_id.as_deref(),
                status,
                None,
            )
        });
        return Ok(Json(payload).into_response());
    }

    let record = state.store.get(&id).ok_or_else(|| {
        ApiError::not_found("response_not_found", format!("response not found: {id}"))
    })?;
    Ok(Json(&record.response).into_response())
}

/// `POST /v1/responses/{id}/cancel` handler.
pub(crate) async fn cancel_response(
    State(state): State<ServeState>,
    Path(id): Path<String>,
) -> Result<Response, ApiError> {
    if let Some(job) = state.background.get_active(&id) {
        return match job.request_cancel(|| {
            pending_response_json(
                &job.id,
                job.created_at,
                &job.model,
                job.previous_response_id.as_deref(),
                "cancelled",
                None,
            )
        }) {
            CancelResult::Cancelled(payload) => Ok(Json(payload).into_response()),
            CancelResult::AlreadyFinished(payload) => cancel_terminal_response(&payload),
            CancelResult::Deleted => Err(ApiError::not_found(
                "response_not_found",
                format!("response not found: {id}"),
            )),
        };
    }

    let record = state.store.get(&id).ok_or_else(|| {
        ApiError::not_found("response_not_found", format!("response not found: {id}"))
    })?;
    cancel_terminal_response(&record.response)
}

fn cancel_terminal_response(payload: &serde_json::Value) -> Result<Response, ApiError> {
    if payload
        .get("background")
        .and_then(serde_json::Value::as_bool)
        != Some(true)
    {
        return Err(ApiError::invalid_request(
            "cannot_cancel_response",
            "only background responses can be cancelled",
        ));
    }
    let status = payload
        .get("status")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("unknown");
    if status == "cancelled" {
        return Ok(Json(payload).into_response());
    }
    Err(ApiError::invalid_request(
        "cannot_cancel_response",
        format!("cannot cancel response with status `{status}`"),
    ))
}

/// `DELETE /v1/responses/{id}` handler.
pub(crate) async fn delete_response(
    State(state): State<ServeState>,
    Path(id): Path<String>,
) -> Result<Json<serde_json::Value>, ApiError> {
    if !state.background.delete(&id, &state.store) {
        return Err(ApiError::not_found(
            "response_not_found",
            format!("response not found: {id}"),
        ));
    }
    Ok(Json(json!({
        "id": id,
        "object": "response.deleted",
        "deleted": true,
    })))
}

fn append_input_messages(
    messages: &mut Vec<Arc<Message>>,
    media: &mut Arc<MediaInput>,
    input: ResponsesInput,
) -> Result<(), ApiError> {
    match input {
        ResponsesInput::Text(text) => {
            if !text.is_empty() {
                messages.push(Arc::new(Message {
                    role: "user".to_string(),
                    content: Some(Value::String(text)),
                    ..Message::default()
                }));
            }
            Ok(())
        }
        ResponsesInput::Items(items) => {
            let mut pending_reasoning: Option<String> = None;
            for (idx, item) in items.iter().enumerate() {
                let Some(obj) = item.as_object() else {
                    return Err(ApiError::invalid_request(
                        "invalid_input_item",
                        format!("input item at index {idx} must be a JSON object"),
                    ));
                };
                let item_type = obj.get("type").and_then(serde_json::Value::as_str);
                if let Some(ty) = item_type
                    && is_unsupported_media_type(ty)
                {
                    return Err(ApiError::invalid_request(
                        "unsupported_media",
                        format!("input item type `{ty}` is not supported"),
                    ));
                }

                match item_type {
                    Some("reasoning") => {
                        let text = extract_reasoning_text(obj)?;
                        if !text.is_empty() {
                            match pending_reasoning.as_mut() {
                                Some(buf) => buf.push_str(&text),
                                None => pending_reasoning = Some(text),
                            }
                        }
                    }
                    Some("function_call") => {
                        let name = obj
                            .get("name")
                            .and_then(serde_json::Value::as_str)
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .ok_or_else(|| {
                                ApiError::invalid_request(
                                    "invalid_input_item",
                                    format!("function_call at index {idx} is missing `name`"),
                                )
                            })?;
                        let call_id = obj
                            .get("call_id")
                            .or_else(|| obj.get("id"))
                            .and_then(serde_json::Value::as_str)
                            .filter(|s| !s.is_empty())
                            .map(str::to_string)
                            .unwrap_or_else(|| format!("call_{idx}"));
                        let arguments = obj.get("arguments").and_then(parse_tool_arguments);
                        let call = make_tool_call(call_id, name.to_string(), arguments);

                        attach_assistant_tool_call(messages, &mut pending_reasoning, call);
                    }
                    Some("function_call_output") => {
                        flush_pending_reasoning(messages, &mut pending_reasoning);
                        let call_id = obj
                            .get("call_id")
                            .and_then(serde_json::Value::as_str)
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .ok_or_else(|| {
                                ApiError::invalid_request(
                                    "invalid_input_item",
                                    format!(
                                        "function_call_output at index {idx} is missing `call_id`"
                                    ),
                                )
                            })?;
                        let output_text = match obj.get("output") {
                            None | Some(serde_json::Value::Null) => String::new(),
                            Some(serde_json::Value::String(s)) => s.clone(),
                            Some(other) => other.to_string(),
                        };
                        let name = resolve_tool_name(messages, call_id);
                        messages.push(Arc::new(Message {
                            role: "tool".to_string(),
                            content: Some(Value::String(output_text)),
                            tool_call_id: call_id.to_string(),
                            name,
                            ..Message::default()
                        }));
                    }
                    Some("message") | None => {
                        let role_raw = obj
                            .get("role")
                            .and_then(serde_json::Value::as_str)
                            .ok_or_else(|| {
                                ApiError::invalid_request(
                                    "invalid_input_item",
                                    format!("message item at index {idx} is missing `role`"),
                                )
                            })?;
                        let role = normalize_role(role_raw)?;
                        let content = message_content(role, obj.get("content"), media)?;
                        if role == "assistant" {
                            let reasoning_content = pending_reasoning.take();
                            messages.push(Arc::new(Message {
                                role: "assistant".to_string(),
                                content: Some(content),
                                reasoning_content,
                                ..Message::default()
                            }));
                        } else {
                            flush_pending_reasoning(messages, &mut pending_reasoning);
                            messages.push(Arc::new(Message {
                                role: role.to_string(),
                                content: Some(content),
                                ..Message::default()
                            }));
                        }
                    }
                    Some(other) => {
                        return Err(ApiError::invalid_request(
                            "invalid_input_item",
                            format!("unsupported input item type `{other}` at index {idx}"),
                        ));
                    }
                }
            }
            flush_pending_reasoning(messages, &mut pending_reasoning);
            Ok(())
        }
    }
}

fn extract_reasoning_text(
    obj: &serde_json::Map<String, serde_json::Value>,
) -> Result<String, ApiError> {
    let mut out = String::new();
    for field in ["summary", "content"] {
        if let Some(val) = obj.get(field)
            && !val.is_null()
        {
            out.push_str(&extract_text_from_content(val)?);
        }
    }
    Ok(out)
}

fn attach_assistant_tool_call(
    messages: &mut Vec<Arc<Message>>,
    pending_reasoning: &mut Option<String>,
    call: ToolCall,
) {
    if let Some(last) = messages.last_mut()
        && last.role == "assistant"
    {
        let last = Arc::make_mut(last);
        if let Some(reasoning) = pending_reasoning.take() {
            match last.reasoning_content.as_mut() {
                Some(existing) => existing.push_str(&reasoning),
                None => last.reasoning_content = Some(reasoning),
            }
        }
        last.tool_calls.push(call);
        return;
    }
    messages.push(Arc::new(Message {
        role: "assistant".to_string(),
        content: None,
        reasoning_content: pending_reasoning.take(),
        tool_calls: vec![call],
        ..Message::default()
    }));
}

fn flush_pending_reasoning(
    messages: &mut Vec<Arc<Message>>,
    pending_reasoning: &mut Option<String>,
) {
    if let Some(reasoning) = pending_reasoning.take() {
        messages.push(Arc::new(Message {
            role: "assistant".to_string(),
            content: None,
            reasoning_content: Some(reasoning),
            ..Message::default()
        }));
    }
}

fn build_output_items(outcome: &GenerateOutcome) -> Vec<serde_json::Value> {
    let mut items = Vec::new();
    let mut idx = 0usize;
    if !outcome.reasoning.is_empty() {
        items.push(reasoning_item_json(idx, &outcome.reasoning));
        idx += 1;
    }
    if !outcome.text.is_empty() || (outcome.reasoning.is_empty() && outcome.tool_calls.is_empty()) {
        items.push(message_item_json(idx, &outcome.text, "completed"));
        idx += 1;
    }
    for call in &outcome.tool_calls {
        let call_id = if call.id.is_empty() {
            format!("call_{idx}")
        } else {
            call.id.clone()
        };
        let args = tool_call_arguments_json(call.function.arguments.as_ref());
        items.push(function_call_item_json(
            idx,
            &call_id,
            &call.function.name,
            &args,
            "completed",
        ));
        idx += 1;
    }
    items
}

fn reasoning_item_json(idx: usize, text: &str) -> serde_json::Value {
    let summary = if text.is_empty() {
        json!([])
    } else {
        json!([{ "type": "summary_text", "text": text }])
    };
    json!({
        "id": format!("rs_{idx}"),
        "type": "reasoning",
        "summary": summary,
    })
}

fn message_item_json(idx: usize, text: &str, status: &str) -> serde_json::Value {
    let content = if status == "in_progress" {
        json!([])
    } else {
        json!([{ "type": "output_text", "text": text }])
    };
    json!({
        "id": format!("msg_{idx}"),
        "type": "message",
        "role": "assistant",
        "status": status,
        "content": content,
    })
}

fn function_call_item_json(
    idx: usize,
    call_id: &str,
    name: &str,
    arguments: &str,
    status: &str,
) -> serde_json::Value {
    json!({
        "id": format!("fc_{idx}"),
        "type": "function_call",
        "call_id": call_id,
        "name": name,
        "arguments": arguments,
        "status": status,
    })
}

fn build_response_object(
    id: String,
    created_at: i64,
    previous_response_id: Option<String>,
    background: bool,
    status: &'static str,
    outcome: &GenerateOutcome,
) -> ResponseObject {
    ResponseObject {
        id,
        object: "response",
        created_at,
        status,
        model: outcome.model.clone(),
        previous_response_id,
        background,
        error: None,
        incomplete_details: None,
        output: build_output_items(outcome),
        usage: Some(ResponsesUsage {
            input_tokens: outcome.input_tokens,
            output_tokens: outcome.output_tokens,
            total_tokens: outcome.input_tokens + outcome.output_tokens,
            input_tokens_details: InputTokensDetails {
                cached_tokens: outcome.cached_tokens,
            },
            output_tokens_details: OutputTokensDetails {
                reasoning_tokens: outcome.reasoning_tokens,
            },
        }),
        mantle: Some(MantleRunMeta::from(outcome)),
    }
}

fn pending_response_json(
    id: &str,
    created_at: i64,
    model: &str,
    previous_response_id: Option<&str>,
    status: &str,
    error: Option<ResponseError>,
) -> serde_json::Value {
    json!({
        "id": id,
        "object": "response",
        "created_at": created_at,
        "status": status,
        "model": model,
        "previous_response_id": previous_response_id,
        "background": true,
        "error": error,
        "incomplete_details": null,
        "output": [],
        "usage": null,
    })
}

fn sse_event(event_type: &str, payload: serde_json::Value) -> Event {
    Event::default().event(event_type).data(payload.to_string())
}

struct EncodedSse {
    event: &'static str,
    payload: serde_json::Value,
}

impl EncodedSse {
    fn into_event(self) -> Event {
        sse_event(self.event, self.payload)
    }
}

struct ResponsesStreamMeta {
    id: String,
    created_at: i64,
    previous_response_id: Option<String>,
    history: Option<Vec<Arc<Message>>>,
    media: Arc<MediaInput>,
    response_store: Arc<ResponseStore>,
}

#[derive(Default)]
struct ResponsesItemEncoder {
    next_index: usize,
    reasoning_open: Option<(usize, String)>,
    message_open: Option<(usize, String)>,
    open_tool_calls: std::collections::BTreeMap<usize, usize>,
}

impl ResponsesItemEncoder {
    fn close_reasoning(&mut self, out: &mut VecDeque<EncodedSse>) {
        if let Some((idx, text)) = self.reasoning_open.take() {
            out.push_back(EncodedSse {
                event: "response.output_item.done",
                payload: json!({
                    "type": "response.output_item.done",
                    "output_index": idx,
                    "item": reasoning_item_json(idx, &text),
                }),
            });
        }
    }

    fn close_message(&mut self, out: &mut VecDeque<EncodedSse>) {
        if let Some((idx, text)) = self.message_open.take() {
            out.push_back(EncodedSse {
                event: "response.output_item.done",
                payload: json!({
                    "type": "response.output_item.done",
                    "output_index": idx,
                    "item": message_item_json(idx, &text, "completed"),
                }),
            });
        }
    }

    fn close_open_items(&mut self, out: &mut VecDeque<EncodedSse>) {
        self.close_reasoning(out);
        self.close_message(out);
    }

    fn push_delta(&mut self, event: StreamEvent, out: &mut VecDeque<EncodedSse>) {
        match event {
            StreamEvent::ReasoningDelta(delta) => {
                let idx = if let Some((idx, buf)) = self.reasoning_open.as_mut() {
                    buf.push_str(&delta);
                    *idx
                } else {
                    let idx = self.next_index;
                    self.next_index += 1;
                    out.push_back(EncodedSse {
                        event: "response.output_item.added",
                        payload: json!({
                            "type": "response.output_item.added",
                            "output_index": idx,
                            "item": reasoning_item_json(idx, ""),
                        }),
                    });
                    self.reasoning_open = Some((idx, delta.clone()));
                    idx
                };
                out.push_back(EncodedSse {
                    event: "response.reasoning_text.delta",
                    payload: json!({
                        "type": "response.reasoning_text.delta",
                        "item_id": format!("rs_{idx}"),
                        "output_index": idx,
                        "delta": delta,
                    }),
                });
            }
            StreamEvent::TextDelta(delta) => {
                self.close_reasoning(out);
                let idx = if let Some((idx, buf)) = self.message_open.as_mut() {
                    buf.push_str(&delta);
                    *idx
                } else {
                    let idx = self.next_index;
                    self.next_index += 1;
                    out.push_back(EncodedSse {
                        event: "response.output_item.added",
                        payload: json!({
                            "type": "response.output_item.added",
                            "output_index": idx,
                            "item": message_item_json(idx, "", "in_progress"),
                        }),
                    });
                    self.message_open = Some((idx, delta.clone()));
                    idx
                };
                out.push_back(EncodedSse {
                    event: "response.output_text.delta",
                    payload: json!({
                        "type": "response.output_text.delta",
                        "item_id": format!("msg_{idx}"),
                        "output_index": idx,
                        "delta": delta,
                    }),
                });
            }
            StreamEvent::ToolCallStart {
                index,
                call_id,
                name,
            } => {
                self.close_open_items(out);
                let idx = self.next_index;
                self.next_index += 1;
                self.open_tool_calls.insert(index, idx);
                out.push_back(EncodedSse {
                    event: "response.output_item.added",
                    payload: json!({
                        "type": "response.output_item.added",
                        "output_index": idx,
                        "item": function_call_item_json(idx, &call_id, &name, "", "in_progress"),
                    }),
                });
            }
            StreamEvent::ToolCallArgsDelta {
                index,
                call_id,
                name,
                delta,
            } => {
                if let Some(&idx) = self.open_tool_calls.get(&index) {
                    out.push_back(EncodedSse {
                        event: "response.function_call_arguments.delta",
                        payload: json!({
                            "type": "response.function_call_arguments.delta",
                            "item_id": format!("fc_{idx}"),
                            "output_index": idx,
                            "call_id": call_id,
                            "name": name,
                            "delta": delta,
                        }),
                    });
                }
            }
            StreamEvent::ToolCallDone {
                index,
                call_id,
                name,
                arguments,
            } => {
                if let Some(idx) = self.open_tool_calls.remove(&index) {
                    let item_id = format!("fc_{idx}");
                    out.push_back(EncodedSse {
                        event: "response.function_call_arguments.done",
                        payload: json!({
                            "type": "response.function_call_arguments.done",
                            "item_id": item_id,
                            "output_index": idx,
                            "call_id": call_id,
                            "name": name,
                            "arguments": arguments,
                        }),
                    });
                    out.push_back(EncodedSse {
                        event: "response.output_item.done",
                        payload: json!({
                            "type": "response.output_item.done",
                            "output_index": idx,
                            "item": function_call_item_json(
                                idx,
                                &call_id,
                                &name,
                                &arguments,
                                "completed",
                            ),
                        }),
                    });
                }
            }
            StreamEvent::ToolCalls(calls) => {
                self.close_open_items(out);
                for call in calls {
                    let idx = self.next_index;
                    self.next_index += 1;
                    let item_id = format!("fc_{idx}");
                    let call_id = if call.id.is_empty() {
                        format!("call_{idx}")
                    } else {
                        call.id
                    };
                    let args = tool_call_arguments_json(call.function.arguments.as_ref());
                    out.push_back(EncodedSse {
                        event: "response.output_item.added",
                        payload: json!({
                            "type": "response.output_item.added",
                            "output_index": idx,
                            "item": function_call_item_json(
                                idx,
                                &call_id,
                                &call.function.name,
                                "",
                                "in_progress",
                            ),
                        }),
                    });
                    out.push_back(EncodedSse {
                        event: "response.function_call_arguments.delta",
                        payload: json!({
                            "type": "response.function_call_arguments.delta",
                            "item_id": item_id,
                            "output_index": idx,
                            "call_id": call_id,
                            "name": call.function.name,
                            "delta": args,
                        }),
                    });
                    out.push_back(EncodedSse {
                        event: "response.function_call_arguments.done",
                        payload: json!({
                            "type": "response.function_call_arguments.done",
                            "item_id": item_id,
                            "output_index": idx,
                            "call_id": call_id,
                            "name": call.function.name,
                            "arguments": args,
                        }),
                    });
                    out.push_back(EncodedSse {
                        event: "response.output_item.done",
                        payload: json!({
                            "type": "response.output_item.done",
                            "output_index": idx,
                            "item": function_call_item_json(
                                idx,
                                &call_id,
                                &call.function.name,
                                &args,
                                "completed",
                            ),
                        }),
                    });
                }
            }
            StreamEvent::Done(_) | StreamEvent::Error(_) => {}
        }
    }
}

struct ResponsesEncoder {
    meta: ResponsesStreamMeta,
    items: ResponsesItemEncoder,
}

impl StreamEncoder for ResponsesEncoder {
    fn on_event(&mut self, event: StreamEvent, out: &mut VecDeque<Event>) -> bool {
        let mut frames = VecDeque::new();
        match event {
            StreamEvent::Done(outcome) => {
                self.items.close_open_items(&mut frames);
                out.extend(frames.into_iter().map(EncodedSse::into_event));
                let payload = build_response_object(
                    self.meta.id.clone(),
                    self.meta.created_at,
                    self.meta.previous_response_id.clone(),
                    false,
                    "completed",
                    &outcome,
                );
                let payload_value = match serde_json::to_value(&payload) {
                    Ok(value) => value,
                    Err(err) => {
                        return self.on_event(
                            StreamEvent::Error(ApiError::internal(format!(
                                "serialize response: {err}"
                            ))),
                            out,
                        );
                    }
                };
                out.push_back(sse_event(
                    "response.completed",
                    json!({
                        "type": "response.completed",
                        "response": &payload_value,
                    }),
                ));
                if let Some(mut stored_messages) = self.meta.history.take() {
                    stored_messages.push(Arc::new(assistant_message_from_outcome(&outcome)));
                    self.meta.response_store.insert(ResponseRecord {
                        id: self.meta.id.clone(),
                        created_at_unix: u64::try_from(self.meta.created_at).unwrap_or(0),
                        messages: stored_messages,
                        media: Arc::clone(&self.meta.media),
                        response: payload_value,
                    });
                }
                true
            }
            StreamEvent::Error(err) => {
                out.push_back(sse_event(
                    "error",
                    json!({
                        "type": "error",
                        "error": {
                            "type": err.error_type,
                            "code": err.code,
                            "message": err.message,
                        }
                    }),
                ));
                true
            }
            other => {
                self.items.push_delta(other, &mut frames);
                out.extend(frames.into_iter().map(EncodedSse::into_event));
                false
            }
        }
    }
}

async fn run_background_job(
    job: Arc<BackgroundJob>,
    mut stream: EventStream,
    mut history: Vec<Arc<Message>>,
    media: Arc<MediaInput>,
    store: Arc<ResponseStore>,
    background: Arc<BackgroundRegistry>,
    mut in_progress_sent: bool,
) {
    let stream_log = job.stream_log();
    let mut items = ResponsesItemEncoder::default();
    let mut frames = VecDeque::new();

    let emit_in_progress = |in_progress_sent: &mut bool| {
        if !*in_progress_sent && let Some(ref log) = stream_log {
            *in_progress_sent = true;
            let resp = pending_response_json(
                &job.id,
                job.created_at,
                &job.model,
                job.previous_response_id.as_deref(),
                "in_progress",
                None,
            );
            log.push(
                "response.in_progress",
                json!({
                    "type": "response.in_progress",
                    "response": resp,
                }),
            );
        }
    };

    enum Terminal {
        Done(GenerateOutcome),
        Error(ApiError),
        Cancelled,
        Closed,
    }

    let terminal = loop {
        let next = tokio::select! {
            biased;
            () = job.cancelled() => break Terminal::Cancelled,
            ev = stream.next_event() => ev,
        };
        match next {
            Some(StreamEvent::Done(outcome)) => break Terminal::Done(outcome),
            Some(StreamEvent::Error(err)) => {
                break Terminal::Error(normalize_media_engine_error(err));
            }
            Some(event) => {
                if let Some(ref log) = stream_log {
                    emit_in_progress(&mut in_progress_sent);
                    items.push_delta(event, &mut frames);
                    while let Some(frame) = frames.pop_front() {
                        log.push(frame.event, frame.payload);
                    }
                }
            }
            None => break Terminal::Closed,
        }
    };

    // Dropping `stream` ensures CancelOnDrop flips the worker flag if we exited
    // via `job.cancelled()` while the worker was still queued or generating.
    drop(stream);

    if let Some(ref log) = stream_log
        && matches!(terminal, Terminal::Done(_))
    {
        emit_in_progress(&mut in_progress_sent);
        items.close_open_items(&mut frames);
        while let Some(frame) = frames.pop_front() {
            log.push(frame.event, frame.payload);
        }
    }

    let created_at_unix = u64::try_from(job.created_at).unwrap_or(0);
    let (terminal_event, persisted_payload) = match terminal {
        Terminal::Done(outcome) => {
            let mut event_name = "response.completed";
            let payload = background.finish(&job, &store, |cancel_requested| {
                let cancelled = cancel_requested || outcome.stop_reason == "cancelled";
                let status = if cancelled {
                    event_name = "response.cancelled";
                    "cancelled"
                } else {
                    "completed"
                };
                let obj = build_response_object(
                    job.id.clone(),
                    job.created_at,
                    job.previous_response_id.clone(),
                    true,
                    status,
                    &outcome,
                );
                let response = serde_json::to_value(&obj).unwrap_or_else(|_| {
                    pending_response_json(
                        &job.id,
                        job.created_at,
                        &job.model,
                        job.previous_response_id.as_deref(),
                        status,
                        None,
                    )
                });
                if !cancelled {
                    history.push(Arc::new(assistant_message_from_outcome(&outcome)));
                }
                ResponseRecord {
                    id: job.id.clone(),
                    created_at_unix,
                    messages: history,
                    media,
                    response,
                }
            });
            (event_name, payload)
        }
        Terminal::Error(err) => {
            let mut event_name = "response.failed";
            let payload = background.finish(&job, &store, |cancel_requested| {
                let (status, error) = if cancel_requested {
                    event_name = "response.cancelled";
                    ("cancelled", None)
                } else {
                    (
                        "failed",
                        Some(ResponseError {
                            code: err.code.to_string(),
                            message: err.message.clone(),
                        }),
                    )
                };
                let response = pending_response_json(
                    &job.id,
                    job.created_at,
                    &job.model,
                    job.previous_response_id.as_deref(),
                    status,
                    error,
                );
                ResponseRecord {
                    id: job.id.clone(),
                    created_at_unix,
                    messages: history,
                    media,
                    response,
                }
            });
            (event_name, payload)
        }
        Terminal::Cancelled => {
            let payload = background.finish(&job, &store, |_cancel_requested| {
                let response = pending_response_json(
                    &job.id,
                    job.created_at,
                    &job.model,
                    job.previous_response_id.as_deref(),
                    "cancelled",
                    None,
                );
                ResponseRecord {
                    id: job.id.clone(),
                    created_at_unix,
                    messages: history,
                    media,
                    response,
                }
            });
            ("response.cancelled", payload)
        }
        Terminal::Closed => {
            let mut event_name = "response.failed";
            let payload = background.finish(&job, &store, |cancel_requested| {
                let (status, error) = if cancel_requested {
                    event_name = "response.cancelled";
                    ("cancelled", None)
                } else {
                    (
                        "failed",
                        Some(ResponseError {
                            code: "stream_closed".to_string(),
                            message: "generation worker closed stream before completion"
                                .to_string(),
                        }),
                    )
                };
                let response = pending_response_json(
                    &job.id,
                    job.created_at,
                    &job.model,
                    job.previous_response_id.as_deref(),
                    status,
                    error,
                );
                ResponseRecord {
                    id: job.id.clone(),
                    created_at_unix,
                    messages: history,
                    media,
                    response,
                }
            });
            (event_name, payload)
        }
    };

    if let Some(ref log) = stream_log {
        if let Some(payload) = persisted_payload {
            log.push(
                terminal_event,
                json!({
                    "type": terminal_event,
                    "response": payload,
                }),
            );
        }
        log.close();
    }
}
