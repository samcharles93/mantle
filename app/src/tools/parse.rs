//! Multi-format parser for model-emitted tool calls and a streaming filter that
//! keeps raw tool-call markup off stdout.
//!
//! Supported formats match Mantle's built-in and embedded chat templates:
//! - `<tool_call>{...}</tool_call>` (Qwen3, Hermes)
//! - `<tool_call><function=name><parameter=k>v</parameter></function></tool_call>` (Qwen3.5, Granite 4.2, LFM3)
//! - `<|tool_call>call:name{...}<tool_call|>` (Gemma 4)
//! - `<start_function_call>call:name{...}<end_function_call>` (Gemma 3, FunctionGemma)
//! - `<|content_invoke_tool_json|>{"name":...,"args":...}<|end_message|>` (Inkling)
//! - `[TOOL_CALLS]name[ARGS]{...}` and `[TOOL_CALLS][{...}]` (Mistral 3 / Mistral)
//! - `<|tool_call_start|>[name(k="v")]<|tool_call_end|>` (LFM2.5)

use std::collections::BTreeMap;

use crate::template::{ToolCall, ToolCallFunction, Value};

/// Opening markers that start a tool-call block in model output.
pub const TOOL_OPEN_MARKERS: &[&str] = &[
    "<tool_call>",
    "<|tool_call>",
    "<start_function_call>",
    "<|content_invoke_tool_json|>",
    "[TOOL_CALLS]",
    "<|tool_call_start|>",
];

/// Result of parsing an assistant reply for tool calls.
#[derive(Clone, Debug, PartialEq)]
pub struct ParsedResponse {
    /// Assistant prose outside any tool-call blocks (trimmed).
    pub text: String,
    /// Structured tool calls extracted in order of appearance.
    pub calls: Vec<ToolCall>,
}

/// Parses tool calls from `raw`, assigning sequential call IDs starting at
/// `next_id` (updated in place so IDs stay unique across a conversation).
pub fn parse_tool_calls(raw: &str, next_id: &mut usize) -> ParsedResponse {
    let mut calls = Vec::new();
    let mut prose = String::new();
    let mut pos = 0usize;

    while pos < raw.len() {
        let Some((marker_start, marker)) = find_next_marker(raw, pos) else {
            prose.push_str(&raw[pos..]);
            break;
        };

        let mut leading = &raw[pos..marker_start];
        // Inkling writes `<|message_model|>NAME` right before
        // `<|content_invoke_tool_json|>`. Strip that header so `prose` does not
        // retain the bare tool name.
        if marker == "<|content_invoke_tool_json|>"
            && let Some(idx) = leading.rfind("<|message_model|>")
        {
            leading = &leading[..idx];
        }

        let after_marker = marker_start + marker.len();
        let parsed = match marker {
            "<tool_call>" => parse_xml_tool_call(raw, after_marker),
            "<|tool_call>" => parse_gemma_block(raw, after_marker, "<tool_call|>"),
            "<start_function_call>" => parse_gemma_block(raw, after_marker, "<end_function_call>"),
            "<|content_invoke_tool_json|>" => parse_inkling_block(raw, after_marker),
            "[TOOL_CALLS]" => parse_mistral_block(raw, after_marker),
            "<|tool_call_start|>" => parse_lfm_block(raw, after_marker),
            _ => None,
        };

        if let Some((mut found, end)) = parsed {
            prose.push_str(leading);
            for call in found.drain(..) {
                let id = format!("call_{}", *next_id);
                *next_id += 1;
                calls.push(ToolCall {
                    id,
                    call_type: "function".to_string(),
                    function: call,
                });
            }
            pos = end;
        } else {
            // Leave unrecognized or incomplete text untouched in prose.
            prose.push_str(&raw[pos..after_marker]);
            pos = after_marker;
        }
    }

    ParsedResponse {
        text: prose.trim().to_string(),
        calls,
    }
}

fn find_next_marker(s: &str, from: usize) -> Option<(usize, &'static str)> {
    let slice = &s[from..];
    let mut best: Option<(usize, &'static str)> = None;
    for &marker in TOOL_OPEN_MARKERS {
        if let Some(rel) = slice.find(marker) {
            let abs = from + rel;
            if best.is_none_or(|(best_pos, _)| abs < best_pos) {
                best = Some((abs, marker));
            }
        }
    }
    best
}

/// Parses the inside of `<tool_call>...</tool_call>`, supporting both JSON
/// (`{"name":..., "arguments":...}`) and XML `<function=NAME><parameter=K>V</parameter></function>`.
fn parse_xml_tool_call(raw: &str, start: usize) -> Option<(Vec<ToolCallFunction>, usize)> {
    let rest = &raw[start..];
    let (body, end) = match rest.find("</tool_call>") {
        Some(rel) => (&rest[..rel], start + rel + "</tool_call>".len()),
        None => (rest, raw.len()),
    };
    let trimmed = body.trim();
    if trimmed.starts_with("<function=") {
        let func = parse_xml_function_block(trimmed)?;
        return Some((vec![func], end));
    }
    if trimmed.starts_with('{') {
        let func = parse_json_call_object(trimmed)?;
        return Some((vec![func], end));
    }
    None
}

fn parse_xml_function_block(body: &str) -> Option<ToolCallFunction> {
    let after_prefix = body.strip_prefix("<function=")?;
    let name_end = after_prefix.find('>')?;
    let name = after_prefix[..name_end].trim().to_string();
    if name.is_empty() {
        return None;
    }
    let inner = &after_prefix[name_end + 1..];
    let params_slice = match inner.rfind("</function>") {
        Some(end) => &inner[..end],
        None => inner,
    };

    let mut args = BTreeMap::new();
    let mut cursor = params_slice;
    while let Some(p_start) = cursor.find("<parameter=") {
        let after = &cursor[p_start + "<parameter=".len()..];
        let Some(key_end) = after.find('>') else {
            break;
        };
        let key = after[..key_end].trim().to_string();
        let val_start = &after[key_end + 1..];
        let Some(val_end) = val_start.find("</parameter>") else {
            break;
        };
        let raw_val = &val_start[..val_end];
        let stripped = strip_one_surrounding_newline(raw_val);
        if !key.is_empty() {
            args.insert(key.clone(), coerce_xml_param(&key, stripped));
        }
        cursor = &val_start[val_end + "</parameter>".len()..];
    }

    Some(ToolCallFunction {
        name,
        arguments: Some(Value::Object(args)),
    })
}

fn strip_one_surrounding_newline(s: &str) -> &str {
    let s = s
        .strip_prefix("\r\n")
        .or_else(|| s.strip_prefix('\n'))
        .unwrap_or(s);
    s.strip_suffix("\r\n")
        .or_else(|| s.strip_suffix('\n'))
        .unwrap_or(s)
}

/// Coerces XML parameter text into typed `Value`s for non-string parameters
/// while keeping path/pattern/glob strings literal.
fn coerce_xml_param(key: &str, text: &str) -> Value {
    if matches!(key, "path" | "pattern" | "glob") {
        return Value::String(text.to_string());
    }
    let trimmed = text.trim();
    if trimmed == "true" {
        return Value::Bool(true);
    }
    if trimmed == "false" {
        return Value::Bool(false);
    }
    if trimmed == "null" {
        return Value::Null;
    }
    if !trimmed.is_empty()
        && let Ok(n) = trimmed.parse::<f64>()
        && n.is_finite()
        && trimmed
            .bytes()
            .all(|b| b.is_ascii_digit() || matches!(b, b'-' | b'+' | b'.' | b'e' | b'E'))
    {
        return Value::Number(n);
    }
    if ((trimmed.starts_with('{') && trimmed.ends_with('}'))
        || (trimmed.starts_with('[') && trimmed.ends_with(']')))
        && let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed)
    {
        return Value::from(val);
    }
    Value::String(text.to_string())
}

fn parse_json_call_object(text: &str) -> Option<ToolCallFunction> {
    let val: serde_json::Value = serde_json::from_str(text).ok()?;
    json_value_to_call(&val)
}

fn json_value_to_call(val: &serde_json::Value) -> Option<ToolCallFunction> {
    let obj = val.as_object()?;
    let target = obj
        .get("function")
        .and_then(|v| v.as_object())
        .unwrap_or(obj);
    let name = target.get("name")?.as_str()?.trim().to_string();
    if name.is_empty() {
        return None;
    }
    let raw_args = target
        .get("arguments")
        .or_else(|| target.get("args"))
        .or_else(|| target.get("parameters"));
    let args = normalize_json_args(raw_args);
    Some(ToolCallFunction {
        name,
        arguments: Some(args),
    })
}

/// Ensures arguments are always a `Value::Object`, parsing JSON-stringified
/// argument objects as required by templates like Inkling.
fn normalize_json_args(raw: Option<&serde_json::Value>) -> Value {
    match raw {
        None | Some(serde_json::Value::Null) => Value::Object(BTreeMap::new()),
        Some(serde_json::Value::Object(_)) => Value::from(raw.unwrap().clone()),
        Some(serde_json::Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                Value::Object(BTreeMap::new())
            } else if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(trimmed)
                && parsed.is_object()
            {
                Value::from(parsed)
            } else {
                Value::Object(BTreeMap::new())
            }
        }
        Some(_) => Value::Object(BTreeMap::new()),
    }
}

/// Parses Inkling `<|content_invoke_tool_json|>{"name":...,"args":...}<|end_message|>`.
fn parse_inkling_block(raw: &str, start: usize) -> Option<(Vec<ToolCallFunction>, usize)> {
    let rest = &raw[start..];
    let (json_slice, consumed) = extract_balanced_json(rest, b'{', b'}')?;
    let func = parse_json_call_object(json_slice)?;
    let mut end = start + consumed;
    if let Some(after) = raw.get(end..) {
        let ws = after.len() - after.trim_start().len();
        if after[ws..].starts_with("<|end_message|>") {
            end += ws + "<|end_message|>".len();
        }
    }
    Some((vec![func], end))
}

/// Parses Mistral `[TOOL_CALLS]name[ARGS]{...}` or `[TOOL_CALLS][{"name":...}]`.
fn parse_mistral_block(raw: &str, start: usize) -> Option<(Vec<ToolCallFunction>, usize)> {
    let rest = &raw[start..];
    let leading_ws = rest.len() - rest.trim_start().len();
    let trimmed = &rest[leading_ws..];

    if trimmed.starts_with('[') {
        let (arr_str, consumed) = extract_balanced_json(trimmed, b'[', b']')?;
        let arr: serde_json::Value = serde_json::from_str(arr_str).ok()?;
        let items = arr.as_array()?;
        let calls: Vec<ToolCallFunction> = items.iter().filter_map(json_value_to_call).collect();
        if calls.is_empty() {
            return None;
        }
        return Some((calls, start + leading_ws + consumed));
    }

    let args_tag = trimmed.find("[ARGS]")?;
    let name = trimmed[..args_tag].trim().to_string();
    if name.is_empty() {
        return None;
    }
    let after_args = &trimmed[args_tag + "[ARGS]".len()..];
    let args_ws = after_args.len() - after_args.trim_start().len();
    let (json_str, consumed) = extract_balanced_json(&after_args[args_ws..], b'{', b'}')?;
    let val: serde_json::Value = serde_json::from_str(json_str).ok()?;
    let args = normalize_json_args(Some(&val));
    let end = start + leading_ws + args_tag + "[ARGS]".len() + args_ws + consumed;
    Some((
        vec![ToolCallFunction {
            name,
            arguments: Some(args),
        }],
        end,
    ))
}

/// Extracts one balanced JSON object or array starting at the beginning of `s`.
fn extract_balanced_json(s: &str, open: u8, close: u8) -> Option<(&str, usize)> {
    let bytes = s.as_bytes();
    if *bytes.first()? != open {
        return None;
    }
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escape = false;
    for (i, &b) in bytes.iter().enumerate() {
        if in_string {
            if escape {
                escape = false;
            } else if b == b'\\' {
                escape = true;
            } else if b == b'"' {
                in_string = false;
            }
            continue;
        }
        if b == b'"' {
            in_string = true;
        } else if b == open {
            depth += 1;
        } else if b == close {
            depth -= 1;
            if depth == 0 {
                return Some((&s[..=i], i + 1));
            }
        }
    }
    None
}

/// Parses Gemma 3 (`<start_function_call>...<end_function_call>`) and Gemma 4
/// (`<|tool_call>...<tool_call|>`).
fn parse_gemma_block(
    raw: &str,
    start: usize,
    close_tag: &str,
) -> Option<(Vec<ToolCallFunction>, usize)> {
    let rest = &raw[start..];
    let close_rel = rest.find(close_tag)?;
    let body = rest[..close_rel].trim();
    let func = parse_gemma_call(body)?;
    Some((vec![func], start + close_rel + close_tag.len()))
}

fn parse_gemma_call(body: &str) -> Option<ToolCallFunction> {
    let body = body.strip_prefix("call:").unwrap_or(body).trim();
    let brace = body.find('{')?;
    let name = body[..brace].trim().to_string();
    if name.is_empty() {
        return None;
    }
    let mut args_slice = body[brace..].trim();
    if args_slice.starts_with("{{") && args_slice.ends_with("}}") {
        args_slice = &args_slice[1..args_slice.len() - 1];
    }
    let mut parser = GemmaParser::new(args_slice);
    let args = match parser.parse_object()? {
        Value::Object(map) => Value::Object(map),
        _ => Value::Object(BTreeMap::new()),
    };
    Some(ToolCallFunction {
        name,
        arguments: Some(args),
    })
}

/// Minimal recursive-descent parser for Gemma's function-call argument grammar
/// (`{k:<|"|>str<|"|>, n:123}` and `{k:<escape>str<escape>}`).
struct GemmaParser<'a> {
    src: &'a str,
    pos: usize,
}

impl<'a> GemmaParser<'a> {
    fn new(src: &'a str) -> Self {
        Self { src, pos: 0 }
    }

    fn rest(&self) -> &'a str {
        &self.src[self.pos..]
    }

    fn skip_ws(&mut self) {
        while let Some(ch) = self.rest().chars().next() {
            if ch.is_whitespace() {
                self.pos += ch.len_utf8();
            } else {
                break;
            }
        }
    }

    fn eat(&mut self, prefix: &str) -> bool {
        if self.rest().starts_with(prefix) {
            self.pos += prefix.len();
            true
        } else {
            false
        }
    }

    fn parse_object(&mut self) -> Option<Value> {
        self.skip_ws();
        if !self.eat("{") {
            return None;
        }
        let mut map = BTreeMap::new();
        loop {
            self.skip_ws();
            if self.eat("}") {
                return Some(Value::Object(map));
            }
            let key = self.parse_key()?;
            self.skip_ws();
            if !self.eat(":") {
                return None;
            }
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_ws();
            if self.eat(",") {
                continue;
            }
            if self.eat("}") {
                return Some(Value::Object(map));
            }
            return None;
        }
    }

    fn parse_key(&mut self) -> Option<String> {
        self.skip_ws();
        if self.rest().starts_with("<|\"|>") {
            return self.parse_delimited_string("<|\"|>");
        }
        if self.rest().starts_with("<escape>") {
            return self.parse_delimited_string("<escape>");
        }
        if self.rest().starts_with('"') {
            return self.parse_json_string();
        }
        let start = self.pos;
        while let Some(ch) = self.rest().chars().next() {
            if ch.is_alphanumeric() || ch == '_' || ch == '-' {
                self.pos += ch.len_utf8();
            } else {
                break;
            }
        }
        if self.pos > start {
            Some(self.src[start..self.pos].to_string())
        } else {
            None
        }
    }

    fn parse_value(&mut self) -> Option<Value> {
        self.skip_ws();
        let rest = self.rest();
        if rest.starts_with("<|\"|>") {
            return self.parse_delimited_string("<|\"|>").map(Value::String);
        }
        if rest.starts_with("<escape>") {
            return self.parse_delimited_string("<escape>").map(Value::String);
        }
        if rest.starts_with('"') {
            return self.parse_json_string().map(Value::String);
        }
        if rest.starts_with('{') {
            return self.parse_object();
        }
        if rest.starts_with('[') {
            return self.parse_array();
        }
        let start = self.pos;
        while let Some(ch) = self.rest().chars().next() {
            if matches!(ch, ',' | '}' | ']') || ch.is_whitespace() {
                break;
            }
            self.pos += ch.len_utf8();
        }
        let token = &self.src[start..self.pos];
        if token.is_empty() {
            return None;
        }
        Some(match token {
            "true" | "True" => Value::Bool(true),
            "false" | "False" => Value::Bool(false),
            "null" | "None" => Value::Null,
            _ => match token.parse::<f64>() {
                Ok(n) if n.is_finite() => Value::Number(n),
                _ => Value::String(token.to_string()),
            },
        })
    }

    fn parse_array(&mut self) -> Option<Value> {
        self.skip_ws();
        if !self.eat("[") {
            return None;
        }
        let mut items = Vec::new();
        loop {
            self.skip_ws();
            if self.eat("]") {
                return Some(Value::Array(items));
            }
            items.push(self.parse_value()?);
            self.skip_ws();
            if self.eat(",") {
                continue;
            }
            if self.eat("]") {
                return Some(Value::Array(items));
            }
            return None;
        }
    }

    fn parse_delimited_string(&mut self, delim: &str) -> Option<String> {
        if !self.eat(delim) {
            return None;
        }
        let end = self.rest().find(delim)?;
        let text = self.rest()[..end].to_string();
        self.pos += end + delim.len();
        Some(text)
    }

    fn parse_json_string(&mut self) -> Option<String> {
        let bytes = self.rest().as_bytes();
        if *bytes.first()? != b'"' {
            return None;
        }
        let mut escape = false;
        for (i, &b) in bytes.iter().enumerate().skip(1) {
            if escape {
                escape = false;
            } else if b == b'\\' {
                escape = true;
            } else if b == b'"' {
                let raw = &self.rest()[..=i];
                let decoded: String = serde_json::from_str(raw).ok()?;
                self.pos += i + 1;
                return Some(decoded);
            }
        }
        None
    }
}

/// Parses LFM2.5 `<|tool_call_start|>[name(k="v", ...)]<|tool_call_end|>`.
fn parse_lfm_block(raw: &str, start: usize) -> Option<(Vec<ToolCallFunction>, usize)> {
    let rest = &raw[start..];
    let close_rel = rest.find("<|tool_call_end|>")?;
    let mut body = rest[..close_rel].trim();
    if let Some(inner) = body.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
        body = inner.trim();
    }
    let mut parser = PythonCallParser { src: body, pos: 0 };
    let calls = parser.parse_calls()?;
    if calls.is_empty() {
        return None;
    }
    Some((calls, start + close_rel + "<|tool_call_end|>".len()))
}

struct PythonCallParser<'a> {
    src: &'a str,
    pos: usize,
}

impl<'a> PythonCallParser<'a> {
    fn rest(&self) -> &'a str {
        &self.src[self.pos..]
    }

    fn skip_ws(&mut self) {
        while let Some(ch) = self.rest().chars().next() {
            if ch.is_whitespace() {
                self.pos += ch.len_utf8();
            } else {
                break;
            }
        }
    }

    fn parse_calls(&mut self) -> Option<Vec<ToolCallFunction>> {
        let mut calls = Vec::new();
        loop {
            self.skip_ws();
            if self.rest().is_empty() {
                break;
            }
            calls.push(self.parse_one_call()?);
            self.skip_ws();
            if self.rest().starts_with(',') {
                self.pos += 1;
            } else {
                break;
            }
        }
        Some(calls)
    }

    fn parse_one_call(&mut self) -> Option<ToolCallFunction> {
        let name = self.parse_ident()?;
        self.skip_ws();
        if !self.rest().starts_with('(') {
            return None;
        }
        self.pos += 1;
        let mut args = BTreeMap::new();
        loop {
            self.skip_ws();
            if self.rest().starts_with(')') {
                self.pos += 1;
                break;
            }
            let key = self.parse_ident()?;
            self.skip_ws();
            if !self.rest().starts_with('=') {
                return None;
            }
            self.pos += 1;
            let val = self.parse_value()?;
            args.insert(key, val);
            self.skip_ws();
            if self.rest().starts_with(',') {
                self.pos += 1;
            } else if self.rest().starts_with(')') {
                self.pos += 1;
                break;
            } else {
                return None;
            }
        }
        Some(ToolCallFunction {
            name,
            arguments: Some(Value::Object(args)),
        })
    }

    fn parse_ident(&mut self) -> Option<String> {
        self.skip_ws();
        let start = self.pos;
        while let Some(ch) = self.rest().chars().next() {
            if ch.is_alphanumeric() || ch == '_' || ch == '-' {
                self.pos += ch.len_utf8();
            } else {
                break;
            }
        }
        if self.pos > start {
            Some(self.src[start..self.pos].to_string())
        } else {
            None
        }
    }

    fn parse_value(&mut self) -> Option<Value> {
        self.skip_ws();
        let first = self.rest().chars().next()?;
        if first == '"' || first == '\'' {
            return self.parse_quoted(first).map(Value::String);
        }
        let start = self.pos;
        while let Some(ch) = self.rest().chars().next() {
            if matches!(ch, ',' | ')') || ch.is_whitespace() {
                break;
            }
            self.pos += ch.len_utf8();
        }
        let token = &self.src[start..self.pos];
        if token.is_empty() {
            return None;
        }
        Some(match token {
            "True" | "true" => Value::Bool(true),
            "False" | "false" => Value::Bool(false),
            "None" | "null" => Value::Null,
            _ => match token.parse::<f64>() {
                Ok(n) if n.is_finite() => Value::Number(n),
                _ => Value::String(token.to_string()),
            },
        })
    }

    fn parse_quoted(&mut self, quote: char) -> Option<String> {
        self.pos += quote.len_utf8();
        let mut out = String::new();
        let mut escape = false;
        while let Some(ch) = self.rest().chars().next() {
            self.pos += ch.len_utf8();
            if escape {
                match ch {
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    other => out.push(other),
                }
                escape = false;
            } else if ch == '\\' {
                escape = true;
            } else if ch == quote {
                return Some(out);
            } else {
                out.push(ch);
            }
        }
        None
    }
}

/// Streaming filter that passes normal assistant prose straight through while
/// suppressing raw tool-call markup from stdout.
#[derive(Default)]
pub struct ToolStreamFilter {
    pending: String,
    suppressed: bool,
}

impl ToolStreamFilter {
    pub fn new() -> Self {
        Self::default()
    }

    /// True once a tool-call opening marker has been seen in the stream.
    pub fn suppressed(&self) -> bool {
        self.suppressed
    }

    /// Feeds the next streamed text chunk and returns the portion safe to print.
    pub fn push(&mut self, chunk: &str) -> String {
        if self.suppressed || chunk.is_empty() {
            return String::new();
        }
        self.pending.push_str(chunk);
        if let Some((idx, _)) = find_next_marker(&self.pending, 0) {
            let safe = self.pending[..idx].to_string();
            self.pending.clear();
            self.suppressed = true;
            return safe;
        }
        let hold = trailing_marker_prefix_len(&self.pending);
        let emit_len = self.pending.len() - hold;
        if emit_len == 0 {
            return String::new();
        }
        let safe = self.pending[..emit_len].to_string();
        self.pending.drain(..emit_len);
        safe
    }

    /// Flushes any held-back tail at end of turn when no tool call started.
    pub fn flush(&mut self) -> String {
        if self.suppressed {
            self.pending.clear();
            return String::new();
        }
        std::mem::take(&mut self.pending)
    }
}

/// Length in bytes of the longest suffix of `s` that is a proper prefix of any
/// marker in [`TOOL_OPEN_MARKERS`].
fn trailing_marker_prefix_len(s: &str) -> usize {
    let mut best = 0usize;
    for &marker in TOOL_OPEN_MARKERS {
        let max_check = (marker.len() - 1).min(s.len());
        for len in (1..=max_check).rev() {
            if len <= best {
                break;
            }
            if s.is_char_boundary(s.len() - len) && marker.starts_with(&s[s.len() - len..]) {
                best = len;
                break;
            }
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_qwen3_json_tool_calls() {
        let raw = "Let me check.\n<tool_call>\n{\"name\": \"read\", \"arguments\": {\"path\": \"Cargo.toml\", \"limit\": 20}}\n</tool_call>";
        let mut next = 1;
        let parsed = parse_tool_calls(raw, &mut next);
        assert_eq!(parsed.text, "Let me check.");
        assert_eq!(parsed.calls.len(), 1);
        assert_eq!(parsed.calls[0].id, "call_1");
        assert_eq!(parsed.calls[0].function.name, "read");
        let args = parsed.calls[0].function.arguments.as_ref().unwrap();
        assert_eq!(args.get("path").and_then(Value::as_str), Some("Cargo.toml"));
        assert_eq!(args.get("limit"), Some(&Value::Number(20.0)));
    }

    #[test]
    fn parses_granite_and_qwen35_xml_parameter_calls() {
        let raw = "<tool_call>\n<function=grep>\n<parameter=pattern>\nfn main\n</parameter>\n<parameter=ignore_case>\ntrue\n</parameter>\n<parameter=limit>\n15\n</parameter>\n</function>\n</tool_call>";
        let mut next = 1;
        let parsed = parse_tool_calls(raw, &mut next);
        assert_eq!(parsed.text, "");
        assert_eq!(parsed.calls.len(), 1);
        assert_eq!(parsed.calls[0].function.name, "grep");
        let args = parsed.calls[0].function.arguments.as_ref().unwrap();
        assert_eq!(args.get("pattern").and_then(Value::as_str), Some("fn main"));
        assert_eq!(args.get("ignore_case"), Some(&Value::Bool(true)));
        assert_eq!(args.get("limit"), Some(&Value::Number(15.0)));
    }

    #[test]
    fn parses_gemma4_and_gemma3_tool_calls() {
        let g4 = "<|tool_call>call:read{limit:50,path:<|\"|>app/src/main.rs<|\"|>}<tool_call|>";
        let mut next = 1;
        let parsed = parse_tool_calls(g4, &mut next);
        assert_eq!(parsed.calls.len(), 1);
        assert_eq!(parsed.calls[0].function.name, "read");
        let args = parsed.calls[0].function.arguments.as_ref().unwrap();
        assert_eq!(
            args.get("path").and_then(Value::as_str),
            Some("app/src/main.rs")
        );
        assert_eq!(args.get("limit"), Some(&Value::Number(50.0)));

        let g3 = "<start_function_call>call:ls{path:<escape>src<escape>}<end_function_call>";
        let parsed3 = parse_tool_calls(g3, &mut next);
        assert_eq!(parsed3.calls.len(), 1);
        assert_eq!(parsed3.calls[0].id, "call_2");
        assert_eq!(parsed3.calls[0].function.name, "ls");
        assert_eq!(
            parsed3.calls[0]
                .function
                .arguments
                .as_ref()
                .unwrap()
                .get("path")
                .and_then(Value::as_str),
            Some("src")
        );
    }

    #[test]
    fn parses_inkling_tool_call_and_strips_model_header() {
        let raw = "<|message_model|>read<|content_invoke_tool_json|>{\"name\":\"read\",\"args\":{\"path\":\"README.md\"}}<|end_message|>";
        let mut next = 1;
        let parsed = parse_tool_calls(raw, &mut next);
        assert_eq!(parsed.text, "");
        assert_eq!(parsed.calls.len(), 1);
        assert_eq!(parsed.calls[0].function.name, "read");
        assert_eq!(
            parsed.calls[0]
                .function
                .arguments
                .as_ref()
                .unwrap()
                .get("path")
                .and_then(Value::as_str),
            Some("README.md")
        );
    }

    #[test]
    fn parses_mistral_single_and_array_calls() {
        let m3 =
            "[TOOL_CALLS]ls[ARGS]{\"path\":\"app\"}[TOOL_CALLS]read[ARGS]{\"path\":\"Cargo.toml\"}";
        let mut next = 1;
        let parsed = parse_tool_calls(m3, &mut next);
        assert_eq!(parsed.calls.len(), 2);
        assert_eq!(parsed.calls[0].function.name, "ls");
        assert_eq!(parsed.calls[1].function.name, "read");

        let legacy =
            "[TOOL_CALLS][{\"name\":\"find\",\"arguments\":\"{\\\"pattern\\\":\\\"*.rs\\\"}\"}]";
        let parsed2 = parse_tool_calls(legacy, &mut next);
        assert_eq!(parsed2.calls.len(), 1);
        assert_eq!(parsed2.calls[0].function.name, "find");
        assert_eq!(
            parsed2.calls[0]
                .function
                .arguments
                .as_ref()
                .unwrap()
                .get("pattern")
                .and_then(Value::as_str),
            Some("*.rs")
        );
    }

    #[test]
    fn parses_lfm_pythonic_calls() {
        let raw = "<|tool_call_start|>[read(path=\"Cargo.toml\", offset=1), ls(path='src')]<|tool_call_end|>";
        let mut next = 1;
        let parsed = parse_tool_calls(raw, &mut next);
        assert_eq!(parsed.calls.len(), 2);
        assert_eq!(parsed.calls[0].function.name, "read");
        assert_eq!(parsed.calls[1].function.name, "ls");
    }

    #[test]
    fn stream_filter_emits_prose_and_hides_tool_markup() {
        let mut filter = ToolStreamFilter::new();
        let mut shown = String::new();
        for chunk in [
            "Checking ",
            "now.\n<tool",
            "_call>\n{",
            "\"name\":\"ls\"}</tool_call>",
        ] {
            shown.push_str(&filter.push(chunk));
        }
        shown.push_str(&filter.flush());
        assert_eq!(shown, "Checking now.\n");
        assert!(filter.suppressed());

        let mut plain = ToolStreamFilter::new();
        let mut out = String::new();
        for chunk in ["a < ", "b and ", "[not a call]"] {
            out.push_str(&plain.push(chunk));
        }
        out.push_str(&plain.flush());
        assert_eq!(out, "a < b and [not a call]");
        assert!(!plain.suppressed());
    }
}
