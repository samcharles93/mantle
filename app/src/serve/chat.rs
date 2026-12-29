//! OpenAI Chat Completions endpoint (`POST /v1/chat/completions`), sharing the
//! Main Slot generation pipeline with `/v1/responses`.

use std::collections::VecDeque;
use std::sync::Arc;

use axum::Json;
use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use mantle_app::template::{Message, ToolCall, Value};
use mantle_engine::multimodal::MediaInput;
use serde::{Deserialize, Serialize};
use serde_json::json;

use super::ServeState;
use super::error::ApiError;
use super::slots::{GenerateJob, GenerateOutcome, StreamEvent};
use super::wire::{
    MantleRunMeta, MappedSseStream, SamplingInput, StopInput, StreamEncoder, apply_tool_choice,
    collect_outcome, finish_reason_for, make_tool_call, message_content, normalize_optional_model,
    normalize_role, normalize_tools, parse_reasoning_effort, parse_response_format_chat,
    parse_tool_arguments, resolve_tool_name, sse_keepalive, tool_call_arguments_json,
    unix_timestamp_secs, validate_sampling,
};

#[derive(Debug, Deserialize)]
pub(crate) struct ChatCompletionRequest {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    messages: Vec<ChatMessageInput>,
    #[serde(default)]
    tools: Vec<serde_json::Value>,
    #[serde(default)]
    tool_choice: Option<serde_json::Value>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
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
    reasoning_effort: Option<String>,
    #[serde(default)]
    response_format: Option<serde_json::Value>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stream_options: Option<StreamOptions>,
}

#[derive(Debug, Default, Deserialize)]
struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
}

#[derive(Debug, Deserialize)]
struct ChatMessageInput {
    role: String,
    #[serde(default)]
    content: Option<serde_json::Value>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    tool_call_id: Option<String>,
    #[serde(default)]
    tool_calls: Vec<ChatToolCallInput>,
    #[serde(default)]
    reasoning_content: Option<String>,
    #[serde(default)]
    reasoning: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ChatToolCallInput {
    #[serde(default)]
    id: String,
    function: ChatFunctionCallInput,
}

#[derive(Debug, Deserialize)]
struct ChatFunctionCallInput {
    name: String,
    #[serde(default)]
    arguments: serde_json::Value,
}

#[derive(Clone, Debug, Serialize)]
struct PromptTokensDetails {
    cached_tokens: usize,
}

#[derive(Clone, Debug, Serialize)]
struct CompletionTokensDetails {
    reasoning_tokens: usize,
}

#[derive(Clone, Debug, Serialize)]
struct ChatUsage {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
    prompt_tokens_details: PromptTokensDetails,
    completion_tokens_details: CompletionTokensDetails,
}

#[derive(Clone, Debug, Serialize)]
struct WireFunctionCall {
    name: String,
    arguments: String,
}

#[derive(Clone, Debug, Serialize)]
struct WireToolCall {
    id: String,
    #[serde(rename = "type")]
    call_type: &'static str,
    function: WireFunctionCall,
}

#[derive(Clone, Debug, Serialize)]
struct WireAssistantMessage {
    role: &'static str,
    content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tool_calls: Vec<WireToolCall>,
}

#[derive(Clone, Debug, Serialize)]
struct WireChoice {
    index: usize,
    message: WireAssistantMessage,
    finish_reason: &'static str,
}

#[derive(Clone, Debug, Serialize)]
struct ChatCompletionResponse {
    id: String,
    object: &'static str,
    created: i64,
    model: String,
    choices: Vec<WireChoice>,
    usage: ChatUsage,
    mantle: MantleRunMeta,
}

#[derive(Clone, Debug, Serialize)]
struct DeltaFunctionCall {
    #[serde(skip_serializing_if = "Option::is_none")]
    name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    arguments: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
struct DeltaToolCall {
    index: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    id: Option<String>,
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    call_type: Option<&'static str>,
    function: DeltaFunctionCall,
}

#[derive(Clone, Debug, Default, Serialize)]
struct ChunkDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tool_calls: Vec<DeltaToolCall>,
}

#[derive(Clone, Debug, Serialize)]
struct ChunkChoice {
    index: usize,
    delta: ChunkDelta,
    finish_reason: Option<&'static str>,
}

#[derive(Clone, Debug, Serialize)]
struct ChatCompletionChunk {
    id: String,
    object: &'static str,
    created: i64,
    model: String,
    choices: Vec<ChunkChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<ChatUsage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mantle: Option<MantleRunMeta>,
}

/// `POST /v1/chat/completions` handler.
pub(crate) async fn create_chat_completion(
    State(state): State<ServeState>,
    headers: HeaderMap,
    Json(req): Json<ChatCompletionRequest>,
) -> Result<Response, ApiError> {
    if req.messages.is_empty() {
        return Err(ApiError::invalid_request(
            "invalid_messages",
            "chat completion request requires at least one message",
        ));
    }

    let mut media = Arc::default();
    let messages = convert_messages(&req.messages, &mut media)?;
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
    let response_format = parse_response_format_chat(req.response_format.as_ref())?;
    let (reasoning_effort, disable_thinking) =
        parse_reasoning_effort(req.reasoning_effort.as_deref());
    let max_output_tokens = req.max_completion_tokens.or(req.max_tokens);
    let include_usage = req
        .stream_options
        .as_ref()
        .is_some_and(|opts| opts.include_usage);
    let model = normalize_optional_model(req.model);
    let lookup_index = super::resolve_lookup_header(&state, &headers, model.as_deref()).await?;

    let job = GenerateJob {
        final_only: !req.stream,
        model,
        messages,
        media,
        tools,
        max_output_tokens,
        sampling,
        stop: req.stop.map(StopInput::into_vec).unwrap_or_default(),
        reasoning_effort,
        disable_thinking,
        reasoning_budget: -1,
        lookup_index,
        response_format,
    };

    let mut stream = state.slots.generate(job)?;
    let id = state.store.next_prefixed_id("chatcmpl_");
    let created = unix_timestamp_secs();
    let model = stream.model_id().to_string();

    if req.stream {
        let initial_chunk = ChatCompletionChunk {
            id: id.clone(),
            object: "chat.completion.chunk",
            created,
            model: model.clone(),
            choices: vec![ChunkChoice {
                index: 0,
                delta: ChunkDelta {
                    role: Some("assistant"),
                    ..ChunkDelta::default()
                },
                finish_reason: None,
            }],
            usage: None,
            mantle: None,
        };
        let initial = VecDeque::from([chunk_event(&initial_chunk)]);
        let encoder = ChatEncoder {
            id,
            created,
            model,
            include_usage,
        };
        let sse_stream = MappedSseStream::new(stream, encoder, initial);
        return Ok(Sse::new(sse_stream)
            .keep_alive(sse_keepalive())
            .into_response());
    }

    let outcome = collect_outcome(&mut stream).await?;
    let finish_reason = finish_reason_for(&outcome);
    let usage = chat_usage(&outcome);
    let mantle = MantleRunMeta::from(&outcome);
    let wire_tool_calls = format_wire_tool_calls(&outcome.tool_calls);
    let content = if outcome.text.is_empty() && !wire_tool_calls.is_empty() {
        None
    } else {
        Some(outcome.text)
    };
    let reasoning_content = (!outcome.reasoning.is_empty()).then_some(outcome.reasoning);
    let response = ChatCompletionResponse {
        id,
        object: "chat.completion",
        created,
        model: outcome.model,
        choices: vec![WireChoice {
            index: 0,
            message: WireAssistantMessage {
                role: "assistant",
                content,
                reasoning_content,
                tool_calls: wire_tool_calls,
            },
            finish_reason,
        }],
        usage,
        mantle,
    };
    Ok(Json(response).into_response())
}

fn convert_messages(
    inputs: &[ChatMessageInput],
    media: &mut Arc<MediaInput>,
) -> Result<Vec<Message>, ApiError> {
    let mut messages = Vec::with_capacity(inputs.len());
    for (idx, input) in inputs.iter().enumerate() {
        let role = normalize_role(&input.role)?;
        let content = message_content(role, input.content.as_ref(), media)?;
        let mut tool_calls = Vec::new();
        if role == "assistant" {
            for (call_idx, call) in input.tool_calls.iter().enumerate() {
                let name = call.function.name.trim();
                if name.is_empty() {
                    return Err(ApiError::invalid_request(
                        "invalid_tool_call",
                        format!(
                            "assistant message at index {idx} has tool_call {call_idx} with empty name"
                        ),
                    ));
                }
                let call_id = if call.id.is_empty() {
                    format!("call_{call_idx}")
                } else {
                    call.id.clone()
                };
                let args = parse_tool_arguments(&call.function.arguments);
                tool_calls.push(make_tool_call(call_id, name.to_string(), args));
            }
        }

        let mut tool_call_id = String::new();
        let mut name = input.name.clone().unwrap_or_default();
        if role == "tool" {
            let Some(cid) = input
                .tool_call_id
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                return Err(ApiError::invalid_request(
                    "invalid_tool_message",
                    format!("tool message at index {idx} is missing `tool_call_id`"),
                ));
            };
            tool_call_id = cid.to_string();
            if name.is_empty() {
                name = resolve_tool_name(&messages, &tool_call_id);
            }
        }

        let reasoning_content = if role == "assistant" {
            input
                .reasoning_content
                .as_deref()
                .or(input.reasoning.as_deref())
                .filter(|s| !s.is_empty())
                .map(str::to_string)
        } else {
            None
        };

        let content = if role == "assistant"
            && matches!(&content, Value::String(s) if s.is_empty())
            && !tool_calls.is_empty()
        {
            None
        } else {
            Some(content)
        };

        messages.push(Message {
            role: role.to_string(),
            content,
            reasoning_content,
            tool_calls,
            name,
            tool_call_id,
        });
    }
    Ok(messages)
}

fn chat_usage(outcome: &GenerateOutcome) -> ChatUsage {
    ChatUsage {
        prompt_tokens: outcome.input_tokens,
        completion_tokens: outcome.output_tokens,
        total_tokens: outcome.input_tokens + outcome.output_tokens,
        prompt_tokens_details: PromptTokensDetails {
            cached_tokens: outcome.cached_tokens,
        },
        completion_tokens_details: CompletionTokensDetails {
            reasoning_tokens: outcome.reasoning_tokens,
        },
    }
}

fn format_wire_tool_calls(calls: &[ToolCall]) -> Vec<WireToolCall> {
    calls
        .iter()
        .enumerate()
        .map(|(idx, call)| {
            let id = if call.id.is_empty() {
                format!("call_{idx}")
            } else {
                call.id.clone()
            };
            WireToolCall {
                id,
                call_type: "function",
                function: WireFunctionCall {
                    name: call.function.name.clone(),
                    arguments: tool_call_arguments_json(call.function.arguments.as_ref()),
                },
            }
        })
        .collect()
}

fn chunk_event(chunk: &ChatCompletionChunk) -> Event {
    let data = serde_json::to_string(chunk).unwrap_or_else(|_| "{}".to_string());
    Event::default().data(data)
}

struct ChatEncoder {
    id: String,
    created: i64,
    model: String,
    include_usage: bool,
}

impl ChatEncoder {
    fn emit_delta(
        &self,
        delta: ChunkDelta,
        finish_reason: Option<&'static str>,
        out: &mut VecDeque<Event>,
    ) {
        let chunk = ChatCompletionChunk {
            id: self.id.clone(),
            object: "chat.completion.chunk",
            created: self.created,
            model: self.model.clone(),
            choices: vec![ChunkChoice {
                index: 0,
                delta,
                finish_reason,
            }],
            usage: None,
            mantle: None,
        };
        out.push_back(chunk_event(&chunk));
    }
}

impl StreamEncoder for ChatEncoder {
    fn on_event(&mut self, event: StreamEvent, out: &mut VecDeque<Event>) -> bool {
        match event {
            StreamEvent::ReasoningDelta(text) => {
                self.emit_delta(
                    ChunkDelta {
                        reasoning_content: Some(text),
                        ..ChunkDelta::default()
                    },
                    None,
                    out,
                );
                false
            }
            StreamEvent::TextDelta(text) => {
                self.emit_delta(
                    ChunkDelta {
                        content: Some(text),
                        ..ChunkDelta::default()
                    },
                    None,
                    out,
                );
                false
            }
            StreamEvent::ToolCallStart {
                index,
                call_id,
                name,
            } => {
                self.emit_delta(
                    ChunkDelta {
                        tool_calls: vec![DeltaToolCall {
                            index,
                            id: Some(call_id),
                            call_type: Some("function"),
                            function: DeltaFunctionCall {
                                name: Some(name),
                                arguments: Some(String::new()),
                            },
                        }],
                        ..ChunkDelta::default()
                    },
                    None,
                    out,
                );
                false
            }
            StreamEvent::ToolCallArgsDelta { index, delta, .. } => {
                if !delta.is_empty() {
                    self.emit_delta(
                        ChunkDelta {
                            tool_calls: vec![DeltaToolCall {
                                index,
                                id: None,
                                call_type: None,
                                function: DeltaFunctionCall {
                                    name: None,
                                    arguments: Some(delta),
                                },
                            }],
                            ..ChunkDelta::default()
                        },
                        None,
                        out,
                    );
                }
                false
            }
            StreamEvent::ToolCallDone { .. } => false,
            StreamEvent::ToolCalls(calls) => {
                let deltas: Vec<DeltaToolCall> = format_wire_tool_calls(&calls)
                    .into_iter()
                    .enumerate()
                    .map(|(index, call)| DeltaToolCall {
                        index,
                        id: Some(call.id),
                        call_type: Some(call.call_type),
                        function: DeltaFunctionCall {
                            name: Some(call.function.name),
                            arguments: Some(call.function.arguments),
                        },
                    })
                    .collect();
                if !deltas.is_empty() {
                    self.emit_delta(
                        ChunkDelta {
                            tool_calls: deltas,
                            ..ChunkDelta::default()
                        },
                        None,
                        out,
                    );
                }
                false
            }
            StreamEvent::Done(outcome) => {
                self.model = outcome.model.clone();
                let finish_reason = finish_reason_for(&outcome);
                self.emit_delta(ChunkDelta::default(), Some(finish_reason), out);
                if self.include_usage {
                    let usage_chunk = ChatCompletionChunk {
                        id: self.id.clone(),
                        object: "chat.completion.chunk",
                        created: self.created,
                        model: outcome.model.clone(),
                        choices: Vec::new(),
                        usage: Some(chat_usage(&outcome)),
                        mantle: Some(MantleRunMeta::from(&outcome)),
                    };
                    out.push_back(chunk_event(&usage_chunk));
                }
                out.push_back(Event::default().data("[DONE]"));
                true
            }
            StreamEvent::Error(err) => {
                let payload = json!({
                    "error": {
                        "type": err.error_type,
                        "code": err.code,
                        "message": err.message,
                    }
                });
                out.push_back(Event::default().data(payload.to_string()));
                true
            }
        }
    }
}
