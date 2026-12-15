use std::sync::Arc;

use axum::extract::ws::{Message as Frame, WebSocket, WebSocketUpgrade};
use axum::extract::{Query, State};
use axum::response::Response;
use base64::{Engine as _, engine::general_purpose::STANDARD};
use mantle_app::template::Message;
use mantle_engine::audio::SAMPLE_RATE;
use mantle_engine::multimodal::MediaInput;
use serde::Deserialize;
use serde_json::{Value, json};

use super::error::ApiError;
use super::slots::{EventStream, GenerateJob, StreamEvent};
use super::wire::{append_audio, assistant_message_from_outcome, normalize_optional_model};
use super::{MAX_REQUEST_BODY_BYTES, ServeState};

#[derive(Deserialize)]
pub(super) struct Params {
    model: Option<String>,
}

pub(super) async fn upgrade(
    State(state): State<ServeState>,
    Query(params): Query<Params>,
    ws: WebSocketUpgrade,
) -> Result<Response, ApiError> {
    let target = state
        .slots
        .resolve_main_target(normalize_optional_model(params.model).as_deref())?;
    Ok(ws
        .protocols(["realtime"])
        .max_message_size(MAX_REQUEST_BODY_BYTES)
        .max_frame_size(MAX_REQUEST_BODY_BYTES)
        .on_upgrade(move |socket| run(socket, state, target.id)))
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct Options {
    instructions: Option<String>,
    input_audio_format: Option<String>,
    input_audio_sample_rate: Option<usize>,
    #[serde(alias = "modalities")]
    output_modalities: Option<Vec<String>>,
    turn_detection: Option<Value>,
    max_output_tokens: Option<usize>,
}

impl Options {
    fn validate(&self) -> Result<(), ApiError> {
        if self
            .input_audio_format
            .as_deref()
            .is_some_and(|v| v != "pcm16")
            || self
                .input_audio_sample_rate
                .is_some_and(|rate| rate != SAMPLE_RATE)
            || self
                .output_modalities
                .as_ref()
                .is_some_and(|m| m != &["text"])
            || self.turn_detection.is_some()
            || self.max_output_tokens == Some(0)
        {
            return Err(ApiError::invalid_request(
                "invalid_session",
                format!(
                    "expected mono pcm16 at {SAMPLE_RATE} Hz, manual turns, text output and a positive token limit"
                ),
            ));
        }
        Ok(())
    }
}

#[derive(Deserialize)]
#[serde(tag = "type")]
enum Command {
    #[serde(rename = "session.update")]
    Update { session: Options },
    #[serde(rename = "input_audio_buffer.append")]
    Append { audio: String },
    #[serde(rename = "input_audio_buffer.clear")]
    Clear,
    #[serde(rename = "input_audio_buffer.commit")]
    Commit,
    #[serde(rename = "response.create")]
    Create {
        #[serde(default)]
        response: Options,
    },
    #[serde(rename = "response.cancel")]
    Cancel { response_id: Option<String> },
}

struct Session {
    id: String,
    model: String,
    instructions: Option<String>,
    max_output_tokens: Option<usize>,
    pcm: Vec<u8>,
    media: Arc<MediaInput>,
    messages: Vec<Message>,
    active: Option<(String, EventStream)>,
}

impl Session {
    fn info(&self, event: &str) -> Value {
        json!({"type":event,"session":{
            "id":self.id, "model":self.model, "instructions":self.instructions,
            "input_audio_format":"pcm16", "input_audio_sample_rate":SAMPLE_RATE,
            "turn_detection":null, "output_modalities":["text"], "max_output_tokens":self.max_output_tokens
        }})
    }

    fn append(&mut self, bytes: &[u8]) -> Result<(), ApiError> {
        if bytes.is_empty() || bytes.len() > MAX_REQUEST_BODY_BYTES - 44 - self.pcm.len() {
            return Err(ApiError::invalid_request(
                "invalid_audio",
                "empty or oversized PCM chunk",
            ));
        }
        self.pcm.extend_from_slice(bytes);
        Ok(())
    }

    fn command(&mut self, state: &ServeState, cmd: Command) -> Result<Option<Value>, ApiError> {
        let busy = || {
            ApiError::invalid_request(
                "response_in_progress",
                "finish or cancel the current response first",
            )
        };
        let event = match cmd {
            Command::Update { session } => {
                session.validate()?;
                if session.instructions.is_some() {
                    self.instructions = session.instructions;
                }
                if session.max_output_tokens.is_some() {
                    self.max_output_tokens = session.max_output_tokens;
                }
                self.info("session.updated")
            }
            Command::Append { audio } => {
                let bytes = STANDARD
                    .decode(audio)
                    .map_err(|e| ApiError::invalid_request("invalid_audio", e.to_string()))?;
                self.append(&bytes)?;
                return Ok(None);
            }
            Command::Clear => {
                self.pcm.clear();
                json!({"type":"input_audio_buffer.cleared"})
            }
            Command::Commit => {
                if self.active.is_some() {
                    return Err(busy());
                }
                if self.pcm.is_empty() || !self.pcm.len().is_multiple_of(2) {
                    return Err(ApiError::invalid_request(
                        "invalid_audio",
                        "commit requires complete PCM16 samples",
                    ));
                }
                let wav = pcm_wav(&self.pcm);
                append_audio(&mut self.media, wav)?;
                self.pcm.clear();
                self.messages.push(Message {
                    role: "user".into(),
                    content: Some(super::wire::json_to_template_value(
                        &json!([{"type":"audio"}]),
                    )?),
                    ..Message::default()
                });
                json!({"type":"input_audio_buffer.committed","item_id":state.store.next_prefixed_id("item_")})
            }
            Command::Create { response } => {
                if self.active.is_some() {
                    return Err(busy());
                }
                response.validate()?;
                if self.messages.last().is_none_or(|msg| msg.role != "user") {
                    return Err(ApiError::invalid_request(
                        "no_input",
                        "commit audio before response.create",
                    ));
                }
                let mut messages = self.messages.clone();
                crate::add_system(
                    &mut messages,
                    response
                        .instructions
                        .as_deref()
                        .or(self.instructions.as_deref()),
                );
                let stream = state.slots.generate(GenerateJob {
                    messages,
                    model: Some(self.model.clone()),
                    media: Arc::clone(&self.media),
                    max_output_tokens: response.max_output_tokens.or(self.max_output_tokens),
                    disable_thinking: true,
                    reasoning_budget: -1,
                    ..GenerateJob::default()
                })?;
                let id = state.store.next_id();
                self.active = Some((id.clone(), stream));
                json!({"type":"response.created","response":{"id":id,"status":"in_progress","output":[]}})
            }
            Command::Cancel { response_id } => {
                if !self
                    .active
                    .as_ref()
                    .is_some_and(|(id, _)| response_id.as_ref().is_none_or(|want| id == want))
                {
                    return Err(ApiError::invalid_request(
                        "response_not_active",
                        "no matching active response",
                    ));
                }
                let (id, _) = self.active.take().expect("matched response");
                json!({"type":"response.done","response":{"id":id,"status":"cancelled","output":[]}})
            }
        };
        Ok(Some(event))
    }

    fn finish(&mut self, event: Option<StreamEvent>) -> Value {
        let (id, _) = self.active.take().expect("active response");
        let err = match event {
            Some(StreamEvent::Done(outcome)) => {
                self.messages.push(assistant_message_from_outcome(&outcome));
                return json!({"type":"response.done","response":{
                    "id":id,"status":"completed","output":[{"type":"message","id":format!("msg_{id}"),"role":"assistant",
                    "content":[{"type":"output_text","text":outcome.text}]}],
                    "usage":{"input_tokens":outcome.input_tokens,"output_tokens":outcome.output_tokens}
                }});
            }
            Some(StreamEvent::Error(err)) => err,
            Some(StreamEvent::ToolCalls(_)) => {
                ApiError::internal("unexpected tool call in text response")
            }
            _ => ApiError::internal("generation stream closed before completion"),
        };
        json!({"type":"response.done","response":{"id":id,"status":"failed",
            "status_details":{"type":"failed","error":error_body(err)},"output":[]}})
    }
}

fn error_body(err: ApiError) -> Value {
    json!({"type":err.error_type,"code":err.code,"message":err.message})
}

async fn send(
    socket: &mut WebSocket,
    state: &ServeState,
    mut payload: Value,
) -> Result<(), axum::Error> {
    payload["event_id"] = state.store.next_prefixed_id("event_").into();
    socket.send(Frame::Text(payload.to_string().into())).await
}

async fn run(mut socket: WebSocket, state: ServeState, model: String) {
    let mut session = Session {
        id: state.store.next_prefixed_id("sess_"),
        model,
        instructions: None,
        max_output_tokens: None,
        pcm: Vec::new(),
        media: Arc::default(),
        messages: Vec::new(),
        active: None,
    };
    if send(&mut socket, &state, session.info("session.created"))
        .await
        .is_err()
    {
        return;
    }
    loop {
        let event = tokio::select! {
            frame = socket.recv() => {
                let result = match frame {
                    Some(Ok(Frame::Text(text))) => serde_json::from_str(&text)
                        .map_err(|e| ApiError::invalid_request("invalid_event", e.to_string()))
                        .and_then(|cmd| session.command(&state, cmd)),
                    Some(Ok(Frame::Binary(bytes))) => session.append(&bytes).map(|()| None),
                    Some(Ok(Frame::Ping(_) | Frame::Pong(_))) => continue,
                    _ => return,
                };
                result.unwrap_or_else(|err| Some(json!({"type":"error","error":error_body(err)})))
            }
            output = async {
                let (_, stream) = session.active.as_mut().expect("active response");
                stream.next_event().await
            }, if session.active.is_some() => {
                let (id, _) = session.active.as_ref().expect("active response");
                match output {
                    Some(StreamEvent::ReasoningDelta(_)) => None,
                    Some(StreamEvent::TextDelta(delta)) => Some(json!({
                        "type":"response.output_text.delta","response_id":id,"item_id":format!("msg_{id}"),
                        "output_index":0,"content_index":0,"delta":delta
                    })),
                    terminal => {
                        if let Some(StreamEvent::Done(outcome)) = &terminal {
                            let done = json!({
                                "type":"response.output_text.done","response_id":id,"item_id":format!("msg_{id}"),
                                "output_index":0,"content_index":0,"text":outcome.text
                            });
                            if send(&mut socket, &state, done).await.is_err() {
                                return;
                            }
                        }
                        Some(session.finish(terminal))
                    }
                }
            }
        };
        if let Some(payload) = event
            && send(&mut socket, &state, payload).await.is_err()
        {
            return;
        }
    }
}

fn pcm_wav(pcm: &[u8]) -> Vec<u8> {
    let mut wav = Vec::with_capacity(44 + pcm.len());
    let size = pcm.len() as u32;
    let rate = SAMPLE_RATE as u32;
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + size).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&rate.to_le_bytes());
    wav.extend_from_slice(&(rate * 2).to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&size.to_le_bytes());
    wav.extend_from_slice(pcm);
    wav
}
