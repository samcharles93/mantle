//! Incremental streaming parser for model-emitted JSON and XML tool calls.
//!
//! Detects open tool-call frames mid-stream (`<tool_call>{...}`,
//! `<tool_call><function=...>`, and `[TOOL_CALLS]...` JSON/args blocks), emits
//! [`ToolStreamChunk::Start`] once the function name is known, streams
//! [`ToolStreamChunk::ArgsDelta`] as argument tokens arrive, and emits
//! [`ToolStreamChunk::Done`] when the call closes. Non-streamed formats (Gemma,
//! Inkling, LFM2.5) and incomplete frames fall back to `parse_tool_calls` at
//! end-of-turn.

const MAX_TOOL_NAME_BYTES: usize = 128;

/// Incremental events emitted by [`ToolStreamParser`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ToolStreamChunk {
    Start {
        index: usize,
        call_id: String,
        name: String,
    },
    ArgsDelta {
        index: usize,
        call_id: String,
        name: String,
        delta: String,
    },
    Done {
        index: usize,
        call_id: String,
        name: String,
        arguments: String,
    },
}

#[derive(Clone, Debug)]
struct ActiveArgs {
    index: usize,
    call_id: String,
    name: String,
    collected: String,
}

#[derive(Clone, Debug, Default)]
struct JsonObjState {
    name: Option<String>,
    pending_args: Option<String>,
    started: Option<ActiveArgs>,
    done_emitted: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum XmlParamMode {
    /// Value could still coerce to a JSON boolean, null, number, array, or
    /// object once `</parameter>` closes.
    Undecided,
    /// Committed to a JSON string value: the `"key":"` prefix has already been
    /// emitted and body bytes stream incrementally.
    StreamingString,
}

#[derive(Clone, Debug)]
enum State {
    SeekingMarker {
        at_line_start: bool,
        in_fence: Option<usize>,
    },
    XmlBodyStart,
    XmlFunctionOpen,
    XmlFunctionBody {
        active: ActiveArgs,
        param_count: usize,
    },
    XmlParamValue {
        active: ActiveArgs,
        param_count: usize,
        key: String,
        leading_nl_pending: bool,
        mode: XmlParamMode,
    },
    XmlAfterFunction,
    MistralStart,
    MistralIdent,
    MistralAfterArgs {
        name: String,
    },
    JsonObject {
        obj: JsonObjState,
        in_array: bool,
        mistral_args_mode: bool,
    },
    StreamingJsonArgs {
        obj: JsonObjState,
        in_array: bool,
        mistral_args_mode: bool,
        brace_depth: usize,
        in_string: bool,
        escape: bool,
    },
    StreamingStringArgs {
        obj: JsonObjState,
        in_array: bool,
        escape: bool,
        unicode_buf: String,
        in_unicode: bool,
    },
    AfterJsonObject {
        in_array: bool,
    },
    JsonArrayNext,
}

/// Incremental parser for streamed tool-call JSON arguments.
pub(crate) struct ToolStreamParser {
    buf: String,
    pos: usize,
    state: State,
    next_call_idx: usize,
    completed_count: usize,
}

impl Default for ToolStreamParser {
    fn default() -> Self {
        Self::new()
    }
}

impl ToolStreamParser {
    pub(crate) fn new() -> Self {
        Self {
            buf: String::new(),
            pos: 0,
            state: State::SeekingMarker {
                at_line_start: true,
                in_fence: None,
            },
            next_call_idx: 0,
            completed_count: 0,
        }
    }

    /// Number of tool calls that have already emitted [`ToolStreamChunk::Done`].
    pub(crate) fn completed_count(&self) -> usize {
        self.completed_count
    }

    /// Returns any currently open (started but not yet done) tool call so the
    /// caller can close it cleanly at end-of-turn.
    pub(crate) fn take_open(&mut self) -> Option<(usize, String, String, String)> {
        let open = match &mut self.state {
            State::JsonObject { obj, .. }
            | State::StreamingJsonArgs { obj, .. }
            | State::StreamingStringArgs { obj, .. } => obj.started.take(),
            State::XmlFunctionBody { .. } | State::XmlParamValue { .. } => {
                let prev = std::mem::replace(
                    &mut self.state,
                    State::SeekingMarker {
                        at_line_start: false,
                        in_fence: None,
                    },
                );
                match prev {
                    State::XmlFunctionBody { active, .. } | State::XmlParamValue { active, .. } => {
                        Some(active)
                    }
                    _ => None,
                }
            }
            _ => None,
        }?;
        self.completed_count += 1;
        Some((open.index, open.call_id, open.name, open.collected))
    }

    /// Feeds a content chunk and returns any incremental tool-call events.
    pub(crate) fn push(&mut self, chunk: &str) -> Vec<ToolStreamChunk> {
        let mut out = Vec::new();
        if chunk.is_empty() {
            return out;
        }
        self.buf.push_str(chunk);

        loop {
            let prev_pos = self.pos;
            let prev_disc = std::mem::discriminant(&self.state);
            let progressed = self.step(&mut out);
            if !progressed
                && self.pos == prev_pos
                && std::mem::discriminant(&self.state) == prev_disc
            {
                break;
            }
        }

        // Compact consumed prefix periodically so long streams stay O(1) memory.
        if self.pos > 4096 {
            self.buf.drain(..self.pos);
            self.pos = 0;
        }

        out
    }

    fn alloc_call(&mut self, name: String) -> ActiveArgs {
        let index = self.next_call_idx;
        self.next_call_idx += 1;
        let call_id = format!("call_{}", index + 1);
        ActiveArgs {
            index,
            call_id,
            name,
            collected: String::new(),
        }
    }

    fn skip_ws(&mut self) {
        while let Some(ch) = self.buf[self.pos..].chars().next() {
            if ch.is_whitespace() {
                self.pos += ch.len_utf8();
            } else {
                break;
            }
        }
    }

    fn step(&mut self, out: &mut Vec<ToolStreamChunk>) -> bool {
        match &self.state {
            State::SeekingMarker { .. } => self.step_seeking_marker(),
            State::XmlBodyStart => self.step_xml_body_start(),
            State::XmlFunctionOpen => self.step_xml_function_open(out),
            State::XmlFunctionBody { .. } => self.step_xml_function_body(out),
            State::XmlParamValue { .. } => self.step_xml_param_value(out),
            State::XmlAfterFunction => self.step_xml_after_function(),
            State::MistralStart => self.step_mistral_start(),
            State::MistralIdent => self.step_mistral_ident(),
            State::MistralAfterArgs { .. } => self.step_mistral_after_args(out),
            State::JsonObject { .. } => self.step_json_object(out),
            State::StreamingJsonArgs { .. } => self.step_streaming_json_args(out),
            State::StreamingStringArgs { .. } => self.step_streaming_string_args(out),
            State::AfterJsonObject { .. } => self.step_after_json_object(),
            State::JsonArrayNext => self.step_json_array_next(),
        }
    }

    fn step_seeking_marker(&mut self) -> bool {
        let State::SeekingMarker {
            mut at_line_start,
            mut in_fence,
        } = self.state
        else {
            return false;
        };

        let mut progressed = false;
        while let Some(nl) = self.buf[self.pos..].find('\n') {
            let line_end = self.pos + nl + 1;
            let line = &self.buf[self.pos..line_end];
            if let Some(fence_len) = in_fence {
                if at_line_start && check_fence_line(line, Some(fence_len)).is_some() {
                    in_fence = None;
                }
                self.pos = line_end;
                at_line_start = true;
                progressed = true;
                continue;
            }
            if at_line_start && let Some(fence_len) = check_fence_line(line, None) {
                in_fence = Some(fence_len);
                self.pos = line_end;
                at_line_start = true;
                progressed = true;
                continue;
            }
            if let Some((rel, marker)) = find_stream_marker(line) {
                self.pos += rel + marker.len();
                self.state = match marker {
                    "<tool_call>" => State::XmlBodyStart,
                    "[TOOL_CALLS]" => State::MistralStart,
                    _ => unreachable!(),
                };
                return true;
            }
            self.pos = line_end;
            at_line_start = true;
            progressed = true;
        }

        let rest = &self.buf[self.pos..];
        if !rest.is_empty() {
            if in_fence.is_some() {
                if !(at_line_start && could_be_fence_line(rest)) {
                    self.pos = self.buf.len();
                    at_line_start = false;
                    progressed = true;
                }
            } else if !(at_line_start && could_be_fence_line(rest)) {
                if let Some((rel, marker)) = find_stream_marker(rest) {
                    self.pos += rel + marker.len();
                    self.state = match marker {
                        "<tool_call>" => State::XmlBodyStart,
                        "[TOOL_CALLS]" => State::MistralStart,
                        _ => unreachable!(),
                    };
                    return true;
                }
                let hold = trailing_marker_prefix_len(rest);
                let advance = rest.len().saturating_sub(hold);
                if advance > 0 {
                    let mut new_pos = self.pos + advance;
                    while !self.buf.is_char_boundary(new_pos) {
                        new_pos -= 1;
                    }
                    if new_pos > self.pos {
                        self.pos = new_pos;
                        at_line_start = false;
                        progressed = true;
                    }
                }
            }
        }

        self.state = State::SeekingMarker {
            at_line_start,
            in_fence,
        };
        progressed
    }

    fn step_xml_body_start(&mut self) -> bool {
        self.skip_ws();
        let rest = &self.buf[self.pos..];
        if rest.is_empty() {
            return false;
        }
        // Optional markdown code fence inside <tool_call>
        if rest.starts_with("```") {
            if let Some(nl) = rest.find('\n') {
                self.pos += nl + 1;
                return true;
            }
            return false;
        }
        if rest == "`" || rest == "``" {
            return false;
        }
        if rest.starts_with('{') {
            self.pos += 1;
            self.state = State::JsonObject {
                obj: JsonObjState::default(),
                in_array: false,
                mistral_args_mode: false,
            };
            return true;
        }
        if rest.starts_with('[') {
            self.pos += 1;
            self.state = State::JsonArrayNext;
            return true;
        }
        if let Some(after_tag) = rest.strip_prefix("<function") {
            let after_ws = after_tag.trim_start();
            if after_ws.is_empty() {
                return false;
            }
            if after_ws.starts_with('=') {
                self.state = State::XmlFunctionOpen;
                return true;
            }
            self.state = State::SeekingMarker {
                at_line_start: false,
                in_fence: None,
            };
            return true;
        }
        if "<function".starts_with(rest) {
            return false;
        }
        self.state = State::SeekingMarker {
            at_line_start: false,
            in_fence: None,
        };
        true
    }

    fn emit_delta(active: &mut ActiveArgs, delta: String, out: &mut Vec<ToolStreamChunk>) {
        if delta.is_empty() {
            return;
        }
        active.collected.push_str(&delta);
        out.push(ToolStreamChunk::ArgsDelta {
            index: active.index,
            call_id: active.call_id.clone(),
            name: active.name.clone(),
            delta,
        });
    }

    fn finish_xml_function(&mut self, mut active: ActiveArgs, out: &mut Vec<ToolStreamChunk>) {
        Self::emit_delta(&mut active, "}".to_string(), out);
        self.completed_count += 1;
        out.push(ToolStreamChunk::Done {
            index: active.index,
            call_id: active.call_id,
            name: active.name,
            arguments: active.collected,
        });
    }

    fn step_xml_function_open(&mut self, out: &mut Vec<ToolStreamChunk>) -> bool {
        let rest = &self.buf[self.pos..];
        match parse_xml_tag_head(rest, "function") {
            XmlTagHead::Complete { name, consumed } => {
                self.pos += consumed;
                let mut active = self.alloc_call(name);
                out.push(ToolStreamChunk::Start {
                    index: active.index,
                    call_id: active.call_id.clone(),
                    name: active.name.clone(),
                });
                Self::emit_delta(&mut active, "{".to_string(), out);
                self.state = State::XmlFunctionBody {
                    active,
                    param_count: 0,
                };
                true
            }
            XmlTagHead::Incomplete => false,
            XmlTagHead::Invalid => {
                self.state = State::SeekingMarker {
                    at_line_start: false,
                    in_fence: None,
                };
                true
            }
        }
    }

    fn step_xml_function_body(&mut self, out: &mut Vec<ToolStreamChunk>) -> bool {
        let State::XmlFunctionBody {
            mut active,
            param_count,
        } = std::mem::replace(
            &mut self.state,
            State::SeekingMarker {
                at_line_start: false,
                in_fence: None,
            },
        )
        else {
            return false;
        };

        self.skip_ws();
        let rest = &self.buf[self.pos..];
        if rest.is_empty() {
            self.state = State::XmlFunctionBody {
                active,
                param_count,
            };
            return false;
        }
        if rest.starts_with("</function>") {
            self.pos += "</function>".len();
            self.finish_xml_function(active, out);
            self.state = State::XmlAfterFunction;
            return true;
        }
        if rest.starts_with("</tool_call>") {
            self.pos += "</tool_call>".len();
            self.finish_xml_function(active, out);
            self.state = State::SeekingMarker {
                at_line_start: false,
                in_fence: None,
            };
            return true;
        }
        if rest.starts_with("<tool_call>") {
            self.finish_xml_function(active, out);
            self.state = State::SeekingMarker {
                at_line_start: false,
                in_fence: None,
            };
            return true;
        }
        match parse_xml_tag_head(rest, "parameter") {
            XmlTagHead::Complete { name, consumed } => {
                self.pos += consumed;
                let mode = if is_always_string_xml_param(&name) {
                    let prefix = format_xml_string_param_open(&name, param_count);
                    Self::emit_delta(&mut active, prefix, out);
                    XmlParamMode::StreamingString
                } else {
                    XmlParamMode::Undecided
                };
                self.state = State::XmlParamValue {
                    active,
                    param_count,
                    key: name,
                    leading_nl_pending: true,
                    mode,
                };
                return true;
            }
            XmlTagHead::Incomplete => {
                self.state = State::XmlFunctionBody {
                    active,
                    param_count,
                };
                return false;
            }
            XmlTagHead::Invalid => {}
        }
        if is_xml_body_closer_prefix(rest) {
            self.state = State::XmlFunctionBody {
                active,
                param_count,
            };
            return false;
        }
        // Skip stray text between parameters up to the next '<'.
        if rest.starts_with('<') {
            self.pos += 1;
        } else if let Some(next_lt) = rest.find('<') {
            self.pos += next_lt;
        } else {
            self.pos = self.buf.len();
        }
        self.state = State::XmlFunctionBody {
            active,
            param_count,
        };
        true
    }

    fn step_xml_param_value(&mut self, out: &mut Vec<ToolStreamChunk>) -> bool {
        let State::XmlParamValue {
            mut active,
            param_count,
            key,
            mut leading_nl_pending,
            mut mode,
        } = std::mem::replace(
            &mut self.state,
            State::SeekingMarker {
                at_line_start: false,
                in_fence: None,
            },
        )
        else {
            return false;
        };

        if leading_nl_pending {
            let rest = &self.buf[self.pos..];
            if rest.is_empty() || rest == "\r" {
                self.state = State::XmlParamValue {
                    active,
                    param_count,
                    key,
                    leading_nl_pending,
                    mode,
                };
                return false;
            }
            if rest.starts_with("\r\n") {
                self.pos += 2;
            } else if rest.starts_with('\n') {
                self.pos += 1;
            }
            leading_nl_pending = false;
        }

        let rest = &self.buf[self.pos..];
        if rest.is_empty() {
            self.state = State::XmlParamValue {
                active,
                param_count,
                key,
                leading_nl_pending,
                mode,
            };
            return false;
        }

        match scan_xml_param_close(rest) {
            ParamCloseScan::ClosedAt(pos) => {
                let stripped = strip_one_trailing_newline(&rest[..pos]);
                match mode {
                    XmlParamMode::Undecided => {
                        let json_val = xml_param_value_to_json(stripped);
                        let sep = if param_count > 0 { "," } else { "" };
                        let quoted_key =
                            serde_json::to_string(&key).unwrap_or_else(|_| "\"\"".to_string());
                        let delta = format!("{sep}{quoted_key}:{json_val}");
                        Self::emit_delta(&mut active, delta, out);
                    }
                    XmlParamMode::StreamingString => {
                        let mut delta = json_string_inner(stripped);
                        delta.push('"');
                        Self::emit_delta(&mut active, delta, out);
                    }
                }
                self.pos += pos + "</parameter>".len();
                self.state = State::XmlFunctionBody {
                    active,
                    param_count: param_count + 1,
                };
                true
            }
            ParamCloseScan::NeedMore { safe_end } => match mode {
                XmlParamMode::Undecided => {
                    let candidate = &rest[..safe_end];
                    if could_still_be_typed_xml_param(candidate) {
                        self.state = State::XmlParamValue {
                            active,
                            param_count,
                            key,
                            leading_nl_pending,
                            mode,
                        };
                        false
                    } else {
                        let prefix = format_xml_string_param_open(&key, param_count);
                        Self::emit_delta(&mut active, prefix, out);
                        mode = XmlParamMode::StreamingString;
                        self.state = State::XmlParamValue {
                            active,
                            param_count,
                            key,
                            leading_nl_pending,
                            mode,
                        };
                        true
                    }
                }
                XmlParamMode::StreamingString => {
                    let safe = &rest[..safe_end];
                    let emit_end = safe_end - trailing_nl_holdback(safe);
                    if emit_end > 0 {
                        let delta = json_string_inner(&safe[..emit_end]);
                        Self::emit_delta(&mut active, delta, out);
                        self.pos += emit_end;
                    }
                    self.state = State::XmlParamValue {
                        active,
                        param_count,
                        key,
                        leading_nl_pending,
                        mode,
                    };
                    emit_end > 0
                }
            },
        }
    }

    fn step_xml_after_function(&mut self) -> bool {
        self.skip_ws();
        let rest = &self.buf[self.pos..];
        if rest.is_empty() {
            return false;
        }
        if rest.starts_with("</tool_call>") {
            self.pos += "</tool_call>".len();
            self.state = State::SeekingMarker {
                at_line_start: false,
                in_fence: None,
            };
            return true;
        }
        if let Some(after_tag) = rest.strip_prefix("<function") {
            let after_ws = after_tag.trim_start();
            if after_ws.is_empty() {
                return false;
            }
            if after_ws.starts_with('=') {
                self.state = State::XmlFunctionOpen;
                return true;
            }
        }
        if "</tool_call>".starts_with(rest) || "<function".starts_with(rest) {
            return false;
        }
        self.state = State::SeekingMarker {
            at_line_start: false,
            in_fence: None,
        };
        true
    }

    fn step_mistral_start(&mut self) -> bool {
        self.skip_ws();
        let rest = &self.buf[self.pos..];
        if rest.is_empty() {
            return false;
        }
        if rest.starts_with('[') {
            self.pos += 1;
            self.state = State::JsonArrayNext;
            return true;
        }
        if rest.starts_with('{') {
            self.pos += 1;
            self.state = State::JsonObject {
                obj: JsonObjState::default(),
                in_array: false,
                mistral_args_mode: false,
            };
            return true;
        }
        self.state = State::MistralIdent;
        true
    }

    fn step_mistral_ident(&mut self) -> bool {
        let rest = &self.buf[self.pos..];
        if let Some(args_rel) = rest.find("[ARGS]") {
            let name = rest[..args_rel].trim().to_string();
            let valid_ident = !name.is_empty()
                && name
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'));
            if !valid_ident || name.len() > MAX_TOOL_NAME_BYTES {
                self.state = State::SeekingMarker {
                    at_line_start: false,
                    in_fence: None,
                };
                return true;
            }
            self.pos += args_rel + "[ARGS]".len();
            self.state = State::MistralAfterArgs { name };
            return true;
        }
        if rest.len() > MAX_TOOL_NAME_BYTES + "[ARGS]".len() {
            self.state = State::SeekingMarker {
                at_line_start: false,
                in_fence: None,
            };
            return true;
        }
        false
    }

    fn step_mistral_after_args(&mut self, out: &mut Vec<ToolStreamChunk>) -> bool {
        self.skip_ws();
        let rest = &self.buf[self.pos..];
        if rest.is_empty() {
            return false;
        }
        let State::MistralAfterArgs { name } = &self.state else {
            return false;
        };
        let name = name.clone();
        if rest.starts_with('{') {
            let active = self.alloc_call(name);
            out.push(ToolStreamChunk::Start {
                index: active.index,
                call_id: active.call_id.clone(),
                name: active.name.clone(),
            });
            let mut obj = JsonObjState {
                name: Some(active.name.clone()),
                pending_args: None,
                started: Some(active),
                done_emitted: false,
            };
            // Include the opening `{` in the streamed arguments delta.
            if let Some(started) = obj.started.as_mut() {
                started.collected.push('{');
                out.push(ToolStreamChunk::ArgsDelta {
                    index: started.index,
                    call_id: started.call_id.clone(),
                    name: started.name.clone(),
                    delta: "{".to_string(),
                });
            }
            self.pos += 1;
            self.state = State::StreamingJsonArgs {
                obj,
                in_array: false,
                mistral_args_mode: true,
                brace_depth: 1,
                in_string: false,
                escape: false,
            };
            return true;
        }
        self.state = State::SeekingMarker {
            at_line_start: false,
            in_fence: None,
        };
        true
    }

    fn step_json_object(&mut self, out: &mut Vec<ToolStreamChunk>) -> bool {
        let State::JsonObject {
            obj,
            in_array,
            mistral_args_mode,
        } = &self.state
        else {
            return false;
        };
        let mut obj = obj.clone();
        let in_array = *in_array;
        let mistral_args_mode = *mistral_args_mode;

        loop {
            self.skip_ws();
            let rest = &self.buf[self.pos..];
            if rest.is_empty() {
                self.state = State::JsonObject {
                    obj,
                    in_array,
                    mistral_args_mode,
                };
                return false;
            }
            if rest.starts_with(',') {
                self.pos += 1;
                continue;
            }
            if rest.starts_with('}') {
                self.pos += 1;
                self.finish_json_object(&mut obj, out);
                self.state = State::AfterJsonObject { in_array };
                return true;
            }
            if !rest.starts_with('"') {
                // Unexpected token inside JSON object; fall back cleanly.
                self.state = State::SeekingMarker {
                    at_line_start: false,
                    in_fence: None,
                };
                return true;
            }

            let Some((key, key_end)) = parse_json_string(&self.buf[self.pos..]) else {
                self.state = State::JsonObject {
                    obj,
                    in_array,
                    mistral_args_mode,
                };
                return false;
            };

            let after_key = skip_ws_slice(&self.buf[self.pos + key_end..]);
            let colon_pos = self.pos + key_end + after_key;
            if colon_pos >= self.buf.len() {
                self.state = State::JsonObject {
                    obj,
                    in_array,
                    mistral_args_mode,
                };
                return false;
            }
            if !self.buf[colon_pos..].starts_with(':') {
                self.state = State::SeekingMarker {
                    at_line_start: false,
                    in_fence: None,
                };
                return true;
            }
            let val_ws = skip_ws_slice(&self.buf[colon_pos + 1..]);
            let val_pos = colon_pos + 1 + val_ws;
            if val_pos >= self.buf.len() {
                self.state = State::JsonObject {
                    obj,
                    in_array,
                    mistral_args_mode,
                };
                return false;
            }

            if key == "name" {
                if !self.buf[val_pos..].starts_with('"') {
                    self.state = State::SeekingMarker {
                        at_line_start: false,
                        in_fence: None,
                    };
                    return true;
                }
                let Some((name_val, val_len)) = parse_json_string(&self.buf[val_pos..]) else {
                    self.state = State::JsonObject {
                        obj,
                        in_array,
                        mistral_args_mode,
                    };
                    return false;
                };
                self.pos = val_pos + val_len;
                obj.name = Some(name_val);
                continue;
            }

            if (key == "arguments" || key == "args") && !obj.done_emitted {
                let val_rest = &self.buf[val_pos..];
                if val_rest.starts_with('{') {
                    if let Some(name) = obj.name.clone() {
                        let mut active = self.alloc_call(name);
                        out.push(ToolStreamChunk::Start {
                            index: active.index,
                            call_id: active.call_id.clone(),
                            name: active.name.clone(),
                        });
                        active.collected.push('{');
                        out.push(ToolStreamChunk::ArgsDelta {
                            index: active.index,
                            call_id: active.call_id.clone(),
                            name: active.name.clone(),
                            delta: "{".to_string(),
                        });
                        obj.started = Some(active);
                        self.pos = val_pos + 1;
                        self.state = State::StreamingJsonArgs {
                            obj,
                            in_array,
                            mistral_args_mode,
                            brace_depth: 1,
                            in_string: false,
                            escape: false,
                        };
                        return true;
                    }
                    // Name hasn't appeared yet: buffer complete `{...}` value.
                    let Some(val_len) = complete_json_value_len(val_rest) else {
                        self.state = State::JsonObject {
                            obj,
                            in_array,
                            mistral_args_mode,
                        };
                        return false;
                    };
                    obj.pending_args = Some(val_rest[..val_len].to_string());
                    self.pos = val_pos + val_len;
                    continue;
                }
                if val_rest.starts_with('"') {
                    if let Some(name) = obj.name.clone() {
                        let active = self.alloc_call(name);
                        out.push(ToolStreamChunk::Start {
                            index: active.index,
                            call_id: active.call_id.clone(),
                            name: active.name.clone(),
                        });
                        obj.started = Some(active);
                        self.pos = val_pos + 1;
                        self.state = State::StreamingStringArgs {
                            obj,
                            in_array,
                            escape: false,
                            unicode_buf: String::new(),
                            in_unicode: false,
                        };
                        return true;
                    }
                    let Some((s_val, val_len)) = parse_json_string(val_rest) else {
                        self.state = State::JsonObject {
                            obj,
                            in_array,
                            mistral_args_mode,
                        };
                        return false;
                    };
                    obj.pending_args = Some(s_val);
                    self.pos = val_pos + val_len;
                    continue;
                }
            }

            let Some(val_len) = complete_json_value_len(&self.buf[val_pos..]) else {
                self.state = State::JsonObject {
                    obj,
                    in_array,
                    mistral_args_mode,
                };
                return false;
            };
            self.pos = val_pos + val_len;
        }
    }

    fn finish_json_object(&mut self, obj: &mut JsonObjState, out: &mut Vec<ToolStreamChunk>) {
        if obj.done_emitted {
            return;
        }
        if let Some(active) = obj.started.take() {
            self.completed_count += 1;
            out.push(ToolStreamChunk::Done {
                index: active.index,
                call_id: active.call_id,
                name: active.name,
                arguments: active.collected,
            });
            obj.done_emitted = true;
            return;
        }
        if let Some(name) = obj.name.take() {
            let args = obj.pending_args.take().unwrap_or_else(|| "{}".to_string());
            let active = self.alloc_call(name);
            self.completed_count += 1;
            out.push(ToolStreamChunk::Start {
                index: active.index,
                call_id: active.call_id.clone(),
                name: active.name.clone(),
            });
            if !args.is_empty() {
                out.push(ToolStreamChunk::ArgsDelta {
                    index: active.index,
                    call_id: active.call_id.clone(),
                    name: active.name.clone(),
                    delta: args.clone(),
                });
            }
            out.push(ToolStreamChunk::Done {
                index: active.index,
                call_id: active.call_id,
                name: active.name,
                arguments: args,
            });
            obj.done_emitted = true;
        }
    }

    fn step_streaming_json_args(&mut self, out: &mut Vec<ToolStreamChunk>) -> bool {
        let State::StreamingJsonArgs {
            mut obj,
            in_array,
            mistral_args_mode,
            mut brace_depth,
            mut in_string,
            mut escape,
        } = std::mem::replace(
            &mut self.state,
            State::SeekingMarker {
                at_line_start: false,
                in_fence: None,
            },
        )
        else {
            return false;
        };

        let rest = &self.buf[self.pos..];
        if rest.is_empty() {
            self.state = State::StreamingJsonArgs {
                obj,
                in_array,
                mistral_args_mode,
                brace_depth,
                in_string,
                escape,
            };
            return false;
        }

        let mut close_rel = None;
        for (idx, b) in rest.bytes().enumerate() {
            if in_string {
                if escape {
                    escape = false;
                } else if b == b'\\' {
                    escape = true;
                } else if b == b'"' {
                    in_string = false;
                }
            } else {
                match b {
                    b'"' => in_string = true,
                    b'{' => brace_depth += 1,
                    b'}' => {
                        brace_depth -= 1;
                        if brace_depth == 0 {
                            close_rel = Some(idx);
                            break;
                        }
                    }
                    _ => {}
                }
            }
        }

        if let Some(end_rel) = close_rel {
            let delta = &rest[..=end_rel];
            if let Some(active) = obj.started.as_mut() {
                if !delta.is_empty() {
                    active.collected.push_str(delta);
                    out.push(ToolStreamChunk::ArgsDelta {
                        index: active.index,
                        call_id: active.call_id.clone(),
                        name: active.name.clone(),
                        delta: delta.to_string(),
                    });
                }
                let finished = obj.started.take().unwrap();
                self.completed_count += 1;
                out.push(ToolStreamChunk::Done {
                    index: finished.index,
                    call_id: finished.call_id,
                    name: finished.name,
                    arguments: finished.collected,
                });
                obj.done_emitted = true;
            }
            self.pos += end_rel + 1;
            self.state = if mistral_args_mode {
                State::SeekingMarker {
                    at_line_start: false,
                    in_fence: None,
                }
            } else {
                State::JsonObject {
                    obj,
                    in_array,
                    mistral_args_mode: false,
                }
            };
            return true;
        }

        if let Some(active) = obj.started.as_mut() {
            active.collected.push_str(rest);
            out.push(ToolStreamChunk::ArgsDelta {
                index: active.index,
                call_id: active.call_id.clone(),
                name: active.name.clone(),
                delta: rest.to_string(),
            });
        }
        self.pos = self.buf.len();
        self.state = State::StreamingJsonArgs {
            obj,
            in_array,
            mistral_args_mode,
            brace_depth,
            in_string,
            escape,
        };
        true
    }

    fn step_streaming_string_args(&mut self, out: &mut Vec<ToolStreamChunk>) -> bool {
        let State::StreamingStringArgs {
            mut obj,
            in_array,
            mut escape,
            mut unicode_buf,
            mut in_unicode,
        } = std::mem::replace(
            &mut self.state,
            State::SeekingMarker {
                at_line_start: false,
                in_fence: None,
            },
        )
        else {
            return false;
        };

        let rest = &self.buf[self.pos..];
        if rest.is_empty() {
            self.state = State::StreamingStringArgs {
                obj,
                in_array,
                escape,
                unicode_buf,
                in_unicode,
            };
            return false;
        }

        let mut decoded = String::new();
        let mut consumed = 0usize;
        let mut closed = false;

        for (idx, ch) in rest.char_indices() {
            let next_idx = idx + ch.len_utf8();
            if in_unicode {
                if ch.is_ascii_hexdigit() {
                    unicode_buf.push(ch);
                    consumed = next_idx;
                    if unicode_buf.len() == 4 {
                        if let Ok(code) = u32::from_str_radix(&unicode_buf, 16)
                            && let Some(uc) = char::from_u32(code)
                        {
                            decoded.push(uc);
                        }
                        unicode_buf.clear();
                        in_unicode = false;
                    }
                    continue;
                }
                unicode_buf.clear();
                in_unicode = false;
            }
            if escape {
                escape = false;
                consumed = next_idx;
                match ch {
                    '"' => decoded.push('"'),
                    '\\' => decoded.push('\\'),
                    '/' => decoded.push('/'),
                    'b' => decoded.push('\u{0008}'),
                    'f' => decoded.push('\u{000C}'),
                    'n' => decoded.push('\n'),
                    'r' => decoded.push('\r'),
                    't' => decoded.push('\t'),
                    'u' => {
                        in_unicode = true;
                        unicode_buf.clear();
                    }
                    other => decoded.push(other),
                }
                continue;
            }
            if ch == '\\' {
                escape = true;
                consumed = next_idx;
                continue;
            }
            if ch == '"' {
                consumed = next_idx;
                closed = true;
                break;
            }
            decoded.push(ch);
            consumed = next_idx;
        }

        if let Some(active) = obj.started.as_mut()
            && !decoded.is_empty()
        {
            active.collected.push_str(&decoded);
            out.push(ToolStreamChunk::ArgsDelta {
                index: active.index,
                call_id: active.call_id.clone(),
                name: active.name.clone(),
                delta: decoded,
            });
        }
        self.pos += consumed;

        if closed {
            if let Some(finished) = obj.started.take() {
                self.completed_count += 1;
                out.push(ToolStreamChunk::Done {
                    index: finished.index,
                    call_id: finished.call_id,
                    name: finished.name,
                    arguments: finished.collected,
                });
                obj.done_emitted = true;
            }
            self.state = State::JsonObject {
                obj,
                in_array,
                mistral_args_mode: false,
            };
            return true;
        }

        self.state = State::StreamingStringArgs {
            obj,
            in_array,
            escape,
            unicode_buf,
            in_unicode,
        };
        consumed > 0
    }

    fn step_after_json_object(&mut self) -> bool {
        let State::AfterJsonObject { in_array } = self.state else {
            return false;
        };
        self.skip_ws();
        let rest = &self.buf[self.pos..];
        if rest.is_empty() {
            return false;
        }
        if in_array {
            self.state = State::JsonArrayNext;
            return true;
        }
        if rest.starts_with('{') {
            self.pos += 1;
            self.state = State::JsonObject {
                obj: JsonObjState::default(),
                in_array: false,
                mistral_args_mode: false,
            };
            return true;
        }
        if rest.starts_with("```") {
            self.pos += 3;
            return true;
        }
        if rest.starts_with("</tool_call>") {
            self.pos += "</tool_call>".len();
            self.state = State::SeekingMarker {
                at_line_start: false,
                in_fence: None,
            };
            return true;
        }
        if "`</tool_call>".contains(&rest[..1]) && rest.len() < "</tool_call>".len() {
            return false;
        }
        self.state = State::SeekingMarker {
            at_line_start: false,
            in_fence: None,
        };
        true
    }

    fn step_json_array_next(&mut self) -> bool {
        self.skip_ws();
        let rest = &self.buf[self.pos..];
        if rest.is_empty() {
            return false;
        }
        if rest.starts_with(',') {
            self.pos += 1;
            return true;
        }
        if rest.starts_with('{') {
            self.pos += 1;
            self.state = State::JsonObject {
                obj: JsonObjState::default(),
                in_array: true,
                mistral_args_mode: false,
            };
            return true;
        }
        if rest.starts_with(']') {
            self.pos += 1;
            self.state = State::AfterJsonObject { in_array: false };
            return true;
        }
        self.state = State::SeekingMarker {
            at_line_start: false,
            in_fence: None,
        };
        true
    }
}

fn find_stream_marker(s: &str) -> Option<(usize, &'static str)> {
    let mut best: Option<(usize, &'static str)> = None;
    for marker in ["<tool_call>", "[TOOL_CALLS]"] {
        if let Some(pos) = s.find(marker)
            && best.is_none_or(|(b_pos, _)| pos < b_pos)
        {
            best = Some((pos, marker));
        }
    }
    best
}

fn trailing_tag_prefix_len(s: &str, tag: &str) -> usize {
    let max = tag.len().saturating_sub(1).min(s.len());
    for len in (1..=max).rev() {
        if s.is_char_boundary(s.len() - len) && tag.starts_with(&s[s.len() - len..]) {
            return len;
        }
    }
    0
}

fn trailing_marker_prefix_len(s: &str) -> usize {
    let mut best = 0usize;
    for marker in ["<tool_call>", "[TOOL_CALLS]"] {
        best = best.max(trailing_tag_prefix_len(s, marker));
    }
    best
}

enum XmlTagHead {
    Complete { name: String, consumed: usize },
    Incomplete,
    Invalid,
}

fn parse_xml_tag_head(s: &str, tag: &str) -> XmlTagHead {
    let Some(after_lt) = s.strip_prefix('<') else {
        return XmlTagHead::Invalid;
    };
    let Some(after_tag) = after_lt.strip_prefix(tag) else {
        return if tag.starts_with(after_lt) {
            XmlTagHead::Incomplete
        } else {
            XmlTagHead::Invalid
        };
    };
    let after_ws = after_tag.trim_start();
    if after_ws.is_empty() {
        return XmlTagHead::Incomplete;
    }
    let Some(after_eq) = after_ws.strip_prefix('=') else {
        return XmlTagHead::Invalid;
    };
    let Some(gt) = after_eq.find('>') else {
        return if after_eq.len() > MAX_TOOL_NAME_BYTES + 16 {
            XmlTagHead::Invalid
        } else {
            XmlTagHead::Incomplete
        };
    };
    let raw_name = after_eq[..gt].trim();
    let unquoted = raw_name
        .strip_prefix('"')
        .and_then(|v| v.strip_suffix('"'))
        .or_else(|| {
            raw_name
                .strip_prefix('\'')
                .and_then(|v| v.strip_suffix('\''))
        })
        .unwrap_or(raw_name)
        .trim();
    if unquoted.is_empty() || unquoted.len() > MAX_TOOL_NAME_BYTES {
        return XmlTagHead::Invalid;
    }
    let consumed = s.len() - after_eq[gt + 1..].len();
    XmlTagHead::Complete {
        name: unquoted.to_string(),
        consumed,
    }
}

fn is_xml_body_closer_prefix(s: &str) -> bool {
    ["</function>", "</tool_call>", "<tool_call>"]
        .iter()
        .any(|tag| tag.starts_with(s))
}

enum PostParamTag {
    Closer,
    Incomplete,
    NotTag,
}

fn classify_post_param_tag(after: &str) -> PostParamTag {
    if after.starts_with("</function>")
        || after.starts_with("</tool_call>")
        || after.starts_with("<tool_call>")
    {
        return PostParamTag::Closer;
    }
    match parse_xml_tag_head(after, "parameter") {
        XmlTagHead::Complete { .. } => PostParamTag::Closer,
        XmlTagHead::Incomplete => PostParamTag::Incomplete,
        XmlTagHead::Invalid => {
            if is_xml_body_closer_prefix(after) {
                PostParamTag::Incomplete
            } else {
                PostParamTag::NotTag
            }
        }
    }
}

enum ParamCloseScan {
    ClosedAt(usize),
    NeedMore { safe_end: usize },
}

fn scan_xml_param_close(rest: &str) -> ParamCloseScan {
    const CLOSE: &str = "</parameter>";
    let mut search_from = 0usize;
    while let Some(rel) = rest[search_from..].find(CLOSE) {
        let pos = search_from + rel;
        let after = rest[pos + CLOSE.len()..].trim_start();
        if after.is_empty() {
            return ParamCloseScan::NeedMore { safe_end: pos };
        }
        match classify_post_param_tag(after) {
            PostParamTag::Closer => return ParamCloseScan::ClosedAt(pos),
            PostParamTag::Incomplete => return ParamCloseScan::NeedMore { safe_end: pos },
            PostParamTag::NotTag => search_from = pos + CLOSE.len(),
        }
    }
    let hold = trailing_tag_prefix_len(rest, CLOSE);
    ParamCloseScan::NeedMore {
        safe_end: rest.len() - hold,
    }
}

fn is_always_string_xml_param(key: &str) -> bool {
    matches!(
        key,
        "path" | "pattern" | "glob" | "content" | "old_text" | "new_text" | "command"
    )
}

fn format_xml_string_param_open(key: &str, param_count: usize) -> String {
    let sep = if param_count > 0 { "," } else { "" };
    let quoted_key = serde_json::to_string(key).unwrap_or_else(|_| "\"\"".to_string());
    format!("{sep}{quoted_key}:\"")
}

fn json_string_inner(s: &str) -> String {
    let quoted = serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_string());
    quoted[1..quoted.len() - 1].to_string()
}

fn trailing_nl_holdback(s: &str) -> usize {
    if s.ends_with("\r\n") {
        2
    } else if s.ends_with('\n') || s.ends_with('\r') {
        1
    } else {
        0
    }
}

fn strip_one_trailing_newline(s: &str) -> &str {
    s.strip_suffix("\r\n")
        .or_else(|| s.strip_suffix('\n'))
        .unwrap_or(s)
}

fn is_json_number_chars(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_digit() || matches!(b, b'-' | b'+' | b'.' | b'e' | b'E'))
}

fn could_still_be_typed_xml_param(candidate: &str) -> bool {
    let trimmed_start = candidate.trim_start();
    if trimmed_start.is_empty() {
        return true;
    }
    if trimmed_start.starts_with('{') || trimmed_start.starts_with('[') {
        return true;
    }
    let core = trimmed_start.trim_end();
    let has_trailing_ws = core.len() != trimmed_start.len();
    if has_trailing_ws {
        return matches!(core, "true" | "True" | "false" | "False" | "null" | "None")
            || (is_json_number_chars(core) && core.parse::<f64>().is_ok_and(f64::is_finite));
    }
    ["true", "True", "false", "False", "null", "None"]
        .iter()
        .any(|kw| kw.starts_with(core))
        || is_json_number_chars(core)
}

fn xml_param_value_to_json(text: &str) -> String {
    let trimmed = text.trim();
    match trimmed {
        "true" | "True" => return "true".to_string(),
        "false" | "False" => return "false".to_string(),
        "null" | "None" => return "null".to_string(),
        _ => {}
    }
    if is_json_number_chars(trimmed)
        && let Ok(n) = trimmed.parse::<f64>()
        && n.is_finite()
        && let Ok(formatted) =
            mantle_app::template::json_string(&mantle_app::template::Value::Number(n))
    {
        return formatted;
    }
    if ((trimmed.starts_with('{') && trimmed.ends_with('}'))
        || (trimmed.starts_with('[') && trimmed.ends_with(']')))
        && let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed)
        && let Ok(formatted) = serde_json::to_string(&val)
    {
        return formatted;
    }
    serde_json::to_string(text).unwrap_or_else(|_| "\"\"".to_string())
}

/// Checks a line for a backtick fence: when `closing_min` is `None`, matches
/// an opening fence (`>= 3` ticks, no backticks in info string); when `Some(n)`,
/// matches a closing fence (`>= n` ticks, trailing whitespace only).
fn check_fence_line(line: &str, closing_min: Option<usize>) -> Option<usize> {
    let trimmed = line.trim_start_matches([' ', '\t']);
    let ticks = trimmed.bytes().take_while(|&b| b == b'`').count();
    let tail = &trimmed[ticks..];
    match closing_min {
        None => {
            let info = tail.trim_end_matches(['\r', '\n']);
            (ticks >= 3 && !info.contains('`')).then_some(ticks)
        }
        Some(min) => (ticks >= min && tail.trim().is_empty()).then_some(ticks),
    }
}

fn could_be_fence_line(s: &str) -> bool {
    let trimmed = s.trim_start_matches([' ', '\t']);
    trimmed.is_empty() || trimmed.bytes().all(|b| b == b'`')
}

fn skip_ws_slice(s: &str) -> usize {
    let mut pos = 0usize;
    while let Some(ch) = s[pos..].chars().next() {
        if ch.is_whitespace() {
            pos += ch.len_utf8();
        } else {
            break;
        }
    }
    pos
}

/// Parses a complete JSON string starting at `s[0] == '"'`, returning the
/// unescaped string and its byte length in `s`.
fn parse_json_string(s: &str) -> Option<(String, usize)> {
    if !s.starts_with('"') {
        return None;
    }
    let mut escape = false;
    let mut end = None;
    for (idx, b) in s[1..].bytes().enumerate() {
        if escape {
            escape = false;
        } else if b == b'\\' {
            escape = true;
        } else if b == b'"' {
            end = Some(1 + idx + 1);
            break;
        }
    }
    let end = end?;
    let val: String = serde_json::from_str(&s[..end]).ok()?;
    Some((val, end))
}

/// Returns the byte length of one complete JSON value at the start of `s`, or
/// `None` if the value is not yet complete.
fn complete_json_value_len(s: &str) -> Option<usize> {
    let first = *s.as_bytes().first()?;
    match first {
        b'"' => parse_json_string(s).map(|(_, len)| len),
        b'{' | b'[' => {
            let mut depth = 0usize;
            let mut in_string = false;
            let mut escape = false;
            for (idx, b) in s.bytes().enumerate() {
                if in_string {
                    if escape {
                        escape = false;
                    } else if b == b'\\' {
                        escape = true;
                    } else if b == b'"' {
                        in_string = false;
                    }
                } else {
                    match b {
                        b'"' => in_string = true,
                        b'{' | b'[' => depth += 1,
                        b'}' | b']' => {
                            depth -= 1;
                            if depth == 0 {
                                return Some(idx + 1);
                            }
                        }
                        _ => {}
                    }
                }
            }
            None
        }
        _ => {
            let mut len = 0usize;
            for (idx, b) in s.bytes().enumerate() {
                if b.is_ascii_whitespace() || matches!(b, b',' | b'}' | b']') {
                    len = idx;
                    break;
                }
            }
            if len == 0 { None } else { Some(len) }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streams_qwen_json_arguments_incrementally_across_token_chunks() {
        let mut parser = ToolStreamParser::new();
        let chunks = [
            "Sure, let me check. <tool_",
            "call>\n{\"name\": \"get_",
            "weather\", \"arguments\": {",
            "\"city\": ",
            "\"Sydney\", ",
            "\"unit\": \"celsius\"",
            "}}\n</tool_call>",
        ];
        let mut events = Vec::new();
        for c in chunks {
            events.extend(parser.push(c));
        }
        assert_eq!(parser.completed_count(), 1);
        assert!(matches!(
            &events[0],
            ToolStreamChunk::Start { index: 0, call_id, name }
                if call_id == "call_1" && name == "get_weather"
        ));
        let deltas: Vec<&str> = events
            .iter()
            .filter_map(|e| match e {
                ToolStreamChunk::ArgsDelta { delta, .. } => Some(delta.as_str()),
                _ => None,
            })
            .collect();
        assert!(
            deltas.len() >= 4,
            "expected multiple incremental arg deltas, got {deltas:?}"
        );
        let joined: String = deltas.concat();
        assert_eq!(joined, "{\"city\": \"Sydney\", \"unit\": \"celsius\"}");
        assert!(matches!(
            events.last().unwrap(),
            ToolStreamChunk::Done { index: 0, call_id, name, arguments }
                if call_id == "call_1" && name == "get_weather" && arguments == &joined
        ));
    }

    #[test]
    fn streams_mistral_tool_calls_with_args_tag() {
        let mut parser = ToolStreamParser::new();
        let chunks = [
            "[TOOL_CALLS]search",
            "[ARGS]{\"query\": \"rust",
            "\", \"limit\": 5}",
        ];
        let mut events = Vec::new();
        for c in chunks {
            events.extend(parser.push(c));
        }
        assert_eq!(parser.completed_count(), 1);
        let deltas: String = events
            .iter()
            .filter_map(|e| match e {
                ToolStreamChunk::ArgsDelta { delta, .. } => Some(delta.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(deltas, "{\"query\": \"rust\", \"limit\": 5}");
    }

    #[test]
    fn streams_stringified_json_arguments_with_escapes() {
        let mut parser = ToolStreamParser::new();
        let chunks = [
            "<tool_call>{\"name\": \"run\", \"arguments\": \"{\\\"cmd\\\": \\\"ls",
            " -la\\\"}\"}</tool_call>",
        ];
        let mut events = Vec::new();
        for c in chunks {
            events.extend(parser.push(c));
        }
        assert_eq!(parser.completed_count(), 1);
        let deltas: String = events
            .iter()
            .filter_map(|e| match e {
                ToolStreamChunk::ArgsDelta { delta, .. } => Some(delta.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(deltas, "{\"cmd\": \"ls -la\"}");
    }

    #[test]
    fn ignores_tool_call_markers_inside_fenced_code_blocks() {
        let mut parser = ToolStreamParser::new();
        let events = parser.push(
            "```json\n<tool_call>{\"name\": \"fake\", \"arguments\": {\"x\": 1}}</tool_call>\n```\n",
        );
        assert!(events.is_empty());
        assert_eq!(parser.completed_count(), 0);
    }

    #[test]
    fn streams_qwen35_xml_tool_call_incrementally_in_tiny_chunks() {
        let raw = concat!(
            "<tool_call>",
            "<function=write>",
            "<parameter=path>app.js</parameter>",
            "<parameter=content>console.log(\"hi\");\n</parameter>",
            "</function>",
            "</tool_call>",
        );
        let mut parser = ToolStreamParser::new();
        let mut events = Vec::new();
        let mut start_seen_before_close = false;
        let mut delta_count_before_close = 0usize;

        let close_offset = raw.find("</tool_call>").unwrap();
        let mut offset = 0usize;
        while offset < raw.len() {
            let end = (offset + 3).min(raw.len());
            let chunk = &raw[offset..end];
            let emitted = parser.push(chunk);
            if end <= close_offset {
                for ev in &emitted {
                    match ev {
                        ToolStreamChunk::Start { .. } => start_seen_before_close = true,
                        ToolStreamChunk::ArgsDelta { .. } => delta_count_before_close += 1,
                        ToolStreamChunk::Done { .. } => {}
                    }
                }
            }
            events.extend(emitted);
            offset = end;
        }

        assert_eq!(parser.completed_count(), 1);
        assert!(
            start_seen_before_close,
            "ToolCallStart must arrive before </tool_call>"
        );
        assert!(
            delta_count_before_close >= 4,
            "expected incremental ArgsDelta chunks before </tool_call>, got {delta_count_before_close}"
        );
        assert!(matches!(
            &events[0],
            ToolStreamChunk::Start { index: 0, call_id, name }
                if call_id == "call_1" && name == "write"
        ));
        let joined: String = events
            .iter()
            .filter_map(|e| match e {
                ToolStreamChunk::ArgsDelta { delta, .. } => Some(delta.as_str()),
                _ => None,
            })
            .collect();
        let streamed_val: serde_json::Value =
            serde_json::from_str(&joined).expect("concatenated deltas must be valid JSON");

        let mut next_id = 1usize;
        let parsed = mantle_app::tools::parse::parse_tool_calls(raw, &mut next_id);
        assert_eq!(parsed.calls.len(), 1);
        let parsed_json = super::super::wire::tool_call_arguments_json(
            parsed.calls[0].function.arguments.as_ref(),
        );
        let parsed_val: serde_json::Value =
            serde_json::from_str(&parsed_json).expect("parsed args json");
        assert_eq!(streamed_val, parsed_val);
        assert_eq!(
            streamed_val,
            serde_json::json!({
                "path": "app.js",
                "content": "console.log(\"hi\");"
            })
        );
        assert!(matches!(
            events.last().unwrap(),
            ToolStreamChunk::Done { index: 0, call_id, name, arguments }
                if call_id == "call_1" && name == "write" && arguments == &joined
        ));
    }

    #[test]
    fn streams_qwen35_xml_typed_multiple_and_spaced_params() {
        let raw = concat!(
            "<tool_call>\n",
            "<function = search>\n",
            "<parameter = query>\nhello world\n</parameter>\n",
            "<parameter=limit>25</parameter>\n",
            "<parameter=recursive>true</parameter>\n",
            "<parameter=filter>{\"ext\": \"rs\"}</parameter>\n",
            "<parameter=note>true story</parameter>\n",
            "</function>\n",
            "<function=grep>",
            "<parameter=pattern>end </parameter> tag</parameter>",
            "</function>\n",
            "</tool_call>",
        );
        let mut parser = ToolStreamParser::new();
        let mut events = Vec::new();
        for chunk in raw.as_bytes().chunks(3) {
            events.extend(parser.push(std::str::from_utf8(chunk).unwrap()));
        }
        assert_eq!(parser.completed_count(), 2);

        let mut next_id = 1usize;
        let parsed = mantle_app::tools::parse::parse_tool_calls(raw, &mut next_id);
        assert_eq!(parsed.calls.len(), 2);

        for (idx, expected) in parsed.calls.iter().enumerate() {
            let joined: String = events
                .iter()
                .filter_map(|e| match e {
                    ToolStreamChunk::ArgsDelta { index, delta, .. } if *index == idx => {
                        Some(delta.as_str())
                    }
                    _ => None,
                })
                .collect();
            let streamed_val: serde_json::Value =
                serde_json::from_str(&joined).expect("valid streamed json");
            let expected_json =
                super::super::wire::tool_call_arguments_json(expected.function.arguments.as_ref());
            let expected_val: serde_json::Value =
                serde_json::from_str(&expected_json).expect("valid parsed json");
            assert_eq!(streamed_val, expected_val, "mismatch at call {idx}");
            assert!(events.iter().any(|e| matches!(
                e,
                ToolStreamChunk::Done { index, name, arguments, .. }
                    if *index == idx && name == &expected.function.name && arguments == &joined
            )));
        }
    }

    #[test]
    fn handles_arguments_before_name_in_json_object() {
        let mut parser = ToolStreamParser::new();
        let events = parser
            .push("<tool_call>{\"arguments\": {\"path\": \"src\"}, \"name\": \"ls\"}</tool_call>");
        assert_eq!(parser.completed_count(), 1);
        assert!(matches!(
            &events[0],
            ToolStreamChunk::Start { name, .. } if name == "ls"
        ));
        assert!(matches!(
            &events[2],
            ToolStreamChunk::Done { name, arguments, .. }
                if name == "ls" && arguments == "{\"path\": \"src\"}"
        ));
    }
}
