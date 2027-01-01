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

use std::borrow::Cow;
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
    "<atem:function_calls>",
];

const INKLING_MODEL_HEADER: &str = "<|message_model|>";
const INKLING_INVOKE_MARKER: &str = "<|content_invoke_tool_json|>";
const ATEM_OPEN_MARKER: &str = "<atem:function_calls>";
const INKLING_MAX_NAME_BYTES: usize = 64;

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
        let Some((marker_start, marker)) = find_next_marker_outside_fences(raw, pos) else {
            prose.push_str(&raw[pos..]);
            break;
        };

        let mut leading = &raw[pos..marker_start];
        // Inkling writes `<|message_model|>NAME` right before
        // `<|content_invoke_tool_json|>`. Strip that header so `prose` does not
        // retain the bare tool name.
        if marker == INKLING_INVOKE_MARKER
            && let Some(idx) = leading.rfind(INKLING_MODEL_HEADER)
        {
            let between = &leading[idx + INKLING_MODEL_HEADER.len()..];
            if is_inkling_tool_header_name(between) {
                leading = &leading[..idx];
            }
        }
        if marker == ATEM_OPEN_MARKER {
            leading = strip_glimmer_tool_header(leading);
        }

        let after_marker = marker_start + marker.len();
        let parsed = match marker {
            "<tool_call>" => parse_xml_tool_call(raw, after_marker),
            "<|tool_call>" => parse_gemma_block(raw, after_marker, "<tool_call|>"),
            "<start_function_call>" => parse_gemma_block(raw, after_marker, "<end_function_call>"),
            INKLING_INVOKE_MARKER => parse_inkling_block(raw, after_marker),
            "[TOOL_CALLS]" => parse_mistral_block(raw, after_marker),
            "<|tool_call_start|>" => parse_lfm_block(raw, after_marker),
            ATEM_OPEN_MARKER => parse_atem_block(raw, after_marker),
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

/// Finds the earliest opening marker at or after `from`, skipping lines inside
/// Markdown triple-backtick fenced code blocks so examples in prose are never
/// executed as tool calls.
fn find_next_marker_outside_fences(raw: &str, from: usize) -> Option<(usize, &'static str)> {
    let mut line_start = from;
    let mut at_line_start = from == 0 || raw.as_bytes()[from - 1] == b'\n';
    let mut in_fence: Option<usize> = None;

    while line_start < raw.len() {
        let line_end = raw[line_start..]
            .find('\n')
            .map_or(raw.len(), |rel| line_start + rel + 1);
        let line = &raw[line_start..line_end];

        if let Some(fence_len) = in_fence {
            if at_line_start && is_closing_fence(line, fence_len) {
                in_fence = None;
            }
        } else if at_line_start && let Some(fence_len) = opening_fence_len(line) {
            in_fence = Some(fence_len);
        } else if let Some((rel, marker)) = find_next_marker(line, 0) {
            return Some((line_start + rel, marker));
        }

        line_start = line_end;
        at_line_start = true;
    }

    None
}

fn opening_fence_len(line: &str) -> Option<usize> {
    let trimmed = line.trim_start_matches([' ', '\t']);
    let ticks = trimmed.bytes().take_while(|&b| b == b'`').count();
    if ticks < 3 {
        return None;
    }
    let info = trimmed[ticks..].trim_end_matches(['\r', '\n']);
    // CommonMark forbids backticks in an opening backtick fence info string,
    // which also prevents single-line ```inline``` spans from opening a fence.
    (!info.contains('`')).then_some(ticks)
}

fn is_closing_fence(line: &str, min_ticks: usize) -> bool {
    let trimmed = line.trim_start_matches([' ', '\t']);
    let ticks = trimmed.bytes().take_while(|&b| b == b'`').count();
    ticks >= min_ticks
        && trimmed[ticks..]
            .trim_end_matches(['\r', '\n', ' ', '\t'])
            .is_empty()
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

fn skip_ws_from(s: &str, mut pos: usize) -> usize {
    while let Some(ch) = s[pos..].chars().next() {
        if ch.is_whitespace() {
            pos += ch.len_utf8();
        } else {
            break;
        }
    }
    pos
}

fn is_valid_tool_ident(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
}

fn is_inkling_name_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-')
}

fn is_inkling_tool_header_name(s: &str) -> bool {
    s.len() <= INKLING_MAX_NAME_BYTES && s.bytes().all(is_inkling_name_byte)
}

fn unescape_atem_attr(raw: &str) -> String {
    if !raw.contains('&') {
        return raw.to_string();
    }
    raw.replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

/// Strips a trailing `<|start|>assistant to=NAME<|message|>` or
/// ` to=NAME<|message|>` header immediately preceding `<atem:function_calls>`.
fn strip_glimmer_tool_header(leading: &str) -> &str {
    const MSG: &str = "<|message|>";
    let trimmed = leading.trim_end_matches([' ', '\t', '\r', '\n']);
    let Some(before_msg) = trimmed.strip_suffix(MSG) else {
        return leading;
    };
    for prefix in ["<|start|>assistant to=", " to=", "to="] {
        if let Some(idx) = before_msg.rfind(prefix) {
            let name = &before_msg[idx + prefix.len()..];
            if !name.is_empty() && is_inkling_tool_header_name(name) {
                return &before_msg[..idx];
            }
        }
    }
    leading
}

fn parse_atem_named_open<'a>(s: &'a str, tag: &str) -> Option<(String, &'a str)> {
    let rest = s.strip_prefix('<')?.strip_prefix(tag)?;
    if !rest.starts_with(char::is_whitespace) {
        return None;
    }
    let rest = rest.trim_start().strip_prefix("name")?.trim_start();
    let rest = rest.strip_prefix('=')?.trim_start();
    let quote = rest.as_bytes().first().copied()?;
    if quote != b'"' && quote != b'\'' {
        return None;
    }
    let inner = &rest[1..];
    let q_end = inner.find(quote as char)?;
    let name = unescape_atem_attr(inner[..q_end].trim());
    if name.is_empty() {
        return None;
    }
    let after_quote = inner[q_end + 1..].trim_start();
    let after_gt = after_quote.strip_prefix('>')?;
    Some((name, after_gt))
}

fn find_atem_param_close(val_slice: &str) -> Option<usize> {
    const CLOSE: &str = "</atem:parameter>";
    let mut search = 0usize;
    let mut first = None;
    while let Some(rel) = val_slice[search..].find(CLOSE) {
        let pos = search + rel;
        if first.is_none() {
            first = Some(pos);
        }
        let after = val_slice[pos + CLOSE.len()..].trim_start();
        if after.is_empty()
            || parse_atem_named_open(after, "atem:parameter").is_some()
            || after.starts_with("</atem:invoke>")
            || after.starts_with("</atem:function_calls>")
        {
            return Some(pos);
        }
        search = pos + CLOSE.len();
    }
    first
}

/// Parses Muse Glimmer `<atem:function_calls><atem:invoke name="...">...` blocks.
fn parse_atem_block(raw: &str, start: usize) -> Option<(Vec<ToolCallFunction>, usize)> {
    let mut calls = Vec::new();
    let mut cursor = start;
    loop {
        let probe = skip_ws_from(raw, cursor);
        let rest = &raw[probe..];
        if rest.starts_with("</atem:function_calls>") {
            cursor = probe + "</atem:function_calls>".len();
            break;
        }
        let Some((name, after_open)) = parse_atem_named_open(rest, "atem:invoke") else {
            break;
        };
        let mut pos = raw.len() - after_open.len();
        let mut args = BTreeMap::new();
        loop {
            let p = skip_ws_from(raw, pos);
            let inner = &raw[p..];
            if inner.is_empty() {
                pos = p;
                break;
            }
            if let Some(after_inv) = inner.strip_prefix("</atem:invoke>") {
                pos = raw.len() - after_inv.len();
                break;
            }
            if inner.starts_with("</atem:function_calls>") {
                pos = p;
                break;
            }
            let Some((key, after_param)) = parse_atem_named_open(inner, "atem:parameter") else {
                break;
            };
            let val_start = raw.len() - after_param.len();
            let val_slice = &raw[val_start..];
            let Some(val_end) = find_atem_param_close(val_slice) else {
                break;
            };
            let val_str = &val_slice[..val_end];
            args.insert(key.clone(), coerce_xml_param(&key, val_str));
            pos = val_start + val_end + "</atem:parameter>".len();
        }
        calls.push(ToolCallFunction {
            name,
            arguments: Some(Value::Object(args)),
        });
        cursor = pos;
    }
    if calls.is_empty() {
        return None;
    }
    let tail = skip_ws_from(raw, cursor);
    if raw[tail..].starts_with("</atem:function_calls>") {
        cursor = tail + "</atem:function_calls>".len();
    }
    Some((calls, cursor))
}

/// Parses the inside of `<tool_call>...</tool_call>`, supporting both JSON
/// (objects, arrays, consecutive objects, optional markdown fences, trailing
/// commas) and one or more XML `<function=NAME>...</function>` blocks.
fn parse_xml_tool_call(raw: &str, start: usize) -> Option<(Vec<ToolCallFunction>, usize)> {
    let after_ws = skip_ws_from(raw, start);
    if parse_xml_open_tag(&raw[after_ws..], "function").is_some() {
        return parse_xml_function_calls(raw, after_ws);
    }
    parse_xml_json_calls(raw, after_ws)
}

fn parse_xml_function_calls(raw: &str, start: usize) -> Option<(Vec<ToolCallFunction>, usize)> {
    let mut calls = Vec::new();
    let mut cursor = start;

    loop {
        let probe = skip_ws_from(raw, cursor);
        if raw[probe..].starts_with("</tool_call>") {
            cursor = probe + "</tool_call>".len();
            break;
        }
        let Some((name, after_open)) = parse_xml_open_tag(&raw[probe..], "function") else {
            break;
        };
        let inner_start = raw.len() - after_open.len();
        let (args, next_cursor) = parse_xml_function_body(raw, inner_start);
        calls.push(ToolCallFunction {
            name,
            arguments: Some(Value::Object(args)),
        });
        cursor = next_cursor;
    }

    if calls.is_empty() {
        None
    } else {
        Some((calls, cursor))
    }
}

/// Parses `<parameter=...>` entries sequentially inside a `<function=...>`
/// body, checking for `</function>` / `</tool_call>` / `<tool_call>` only
/// between parameters (or to bound an unclosed final parameter) so literal
/// markup inside a parameter value never truncates the call.
fn parse_xml_function_body(raw: &str, inner_start: usize) -> (BTreeMap<String, Value>, usize) {
    let mut args = BTreeMap::new();
    let mut pos = inner_start;

    loop {
        let probe = skip_ws_from(raw, pos);
        let rest = &raw[probe..];
        if rest.is_empty() {
            pos = probe;
            break;
        }
        if rest.starts_with("</function>") {
            pos = probe + "</function>".len();
            break;
        }
        if rest.starts_with("</tool_call>") || rest.starts_with("<tool_call>") {
            pos = probe;
            break;
        }
        if let Some((key, after_open)) = parse_xml_open_tag(rest, "parameter") {
            let val_start_offset = raw.len() - after_open.len();
            let val_slice = &raw[val_start_offset..];
            if let Some(val_end) = find_param_close(val_slice) {
                let stripped = strip_one_surrounding_newline(&val_slice[..val_end]);
                args.insert(key.clone(), coerce_xml_param(&key, stripped));
                pos = val_start_offset + val_end + "</parameter>".len();
                continue;
            }
            // Unclosed final parameter: stop at the earliest block terminator.
            let (end_rel, after_end) = find_function_block_end(val_slice, val_start_offset);
            let stripped = strip_one_surrounding_newline(&val_slice[..end_rel]);
            args.insert(key.clone(), coerce_xml_param(&key, stripped));
            pos = after_end;
            break;
        }
        let (block_end, after_block) = find_function_block_end(rest, probe);
        if let Some((param_rel, _, _)) = find_xml_open_tag(&rest[..block_end], "parameter") {
            pos = probe + param_rel;
            continue;
        }
        pos = after_block;
        break;
    }

    (args, pos)
}

fn find_function_block_end(inner: &str, inner_start: usize) -> (usize, usize) {
    let fn_close = inner.find("</function>");
    let tc_close = inner.find("</tool_call>");
    let next_tc = inner.find("<tool_call>");

    let mut best_end = inner.len();
    let mut next_cursor = inner_start + inner.len();

    if let Some(pos) = fn_close {
        best_end = pos;
        next_cursor = inner_start + pos + "</function>".len();
    }
    if let Some(pos) = tc_close
        && pos < best_end
    {
        best_end = pos;
        next_cursor = inner_start + pos;
    }
    if let Some(pos) = next_tc
        && pos < best_end
    {
        best_end = pos;
        next_cursor = inner_start + pos;
    }
    (best_end, next_cursor)
}

/// True when `prefix` contains a block closer followed by another
/// `<parameter=...>` tag, indicating that a later `</parameter>` belongs to a
/// subsequent function block rather than closing the current parameter.
fn crossed_into_next_block(prefix: &str) -> bool {
    for closer in ["</function>", "</tool_call>"] {
        if let Some(idx) = prefix.find(closer) {
            let after = &prefix[idx + closer.len()..];
            if find_xml_open_tag(after, "parameter").is_some() {
                return true;
            }
        }
    }
    false
}

/// Finds the closing `</parameter>` tag, preferring one followed by optional
/// whitespace and another `<parameter=...>`, `</function>`, `</tool_call>`,
/// `<tool_call>`, or end-of-slice so literal `</parameter>` inside a search
/// pattern does not truncate the value.
fn find_param_close(val_start: &str) -> Option<usize> {
    const CLOSE: &str = "</parameter>";
    let mut search_from = 0usize;
    let mut first_match = None;
    while let Some(rel) = val_start[search_from..].find(CLOSE) {
        let pos = search_from + rel;
        if crossed_into_next_block(&val_start[..pos]) {
            break;
        }
        if first_match.is_none() {
            first_match = Some(pos);
        }
        let after = val_start[pos + CLOSE.len()..].trim_start();
        if after.is_empty()
            || parse_xml_open_tag(after, "parameter").is_some()
            || after.starts_with("</function>")
            || after.starts_with("</tool_call>")
            || after.starts_with("<tool_call>")
        {
            return Some(pos);
        }
        search_from = pos + CLOSE.len();
    }
    first_match
}

fn parse_xml_open_tag<'a>(s: &'a str, tag: &str) -> Option<(String, &'a str)> {
    let rest = s.strip_prefix('<')?.strip_prefix(tag)?;
    let rest = rest.trim_start();
    let rest = rest.strip_prefix('=')?;
    let gt = rest.find('>')?;
    let raw_name = rest[..gt].trim();
    let name = raw_name
        .strip_prefix('"')
        .and_then(|v| v.strip_suffix('"'))
        .or_else(|| {
            raw_name
                .strip_prefix('\'')
                .and_then(|v| v.strip_suffix('\''))
        })
        .unwrap_or(raw_name)
        .trim();
    if name.is_empty() {
        return None;
    }
    Some((name.to_string(), &rest[gt + 1..]))
}

fn find_xml_open_tag(s: &str, tag: &str) -> Option<(usize, String, usize)> {
    let needle = format!("<{tag}");
    let mut search = 0usize;
    while let Some(rel) = s[search..].find(&needle) {
        let abs = search + rel;
        if let Some((name, after)) = parse_xml_open_tag(&s[abs..], tag) {
            let after_offset = s.len() - after.len();
            return Some((abs, name, after_offset));
        }
        search = abs + needle.len();
    }
    None
}

fn parse_xml_json_calls(raw: &str, start: usize) -> Option<(Vec<ToolCallFunction>, usize)> {
    let mut p = start;
    let mut had_fence = false;
    if raw[p..].starts_with("```") {
        let after_ticks = &raw[p + 3..];
        let lang_len = after_ticks
            .bytes()
            .take_while(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
            .count();
        let after_lang = &after_ticks[lang_len..];
        let fence_ws = after_lang.len() - after_lang.trim_start().len();
        if fence_ws > 0 || after_lang.starts_with('{') || after_lang.starts_with('[') {
            p += 3 + lang_len + fence_ws;
            had_fence = true;
        }
    }

    let mut calls = Vec::new();
    let mut end_pos = p;
    loop {
        let mut probe = skip_ws_from(raw, end_pos);
        if !calls.is_empty() && raw[probe..].starts_with(',') {
            probe = skip_ws_from(raw, probe + 1);
        }
        let slice = &raw[probe..];
        if slice.starts_with('[') {
            let Some((arr_str, consumed)) = extract_balanced_json(slice, b'[', b']') else {
                break;
            };
            let Some(val) = parse_json_value(arr_str) else {
                break;
            };
            let Some(items) = val.as_array() else {
                break;
            };
            let found: Vec<ToolCallFunction> =
                items.iter().filter_map(json_value_to_call).collect();
            if found.is_empty() {
                break;
            }
            calls.extend(found);
            end_pos = probe + consumed;
        } else if slice.starts_with('{') {
            let Some((obj_str, consumed)) = extract_balanced_json(slice, b'{', b'}') else {
                break;
            };
            let Some(func) = parse_json_call_object(obj_str) else {
                break;
            };
            calls.push(func);
            end_pos = probe + consumed;
        } else {
            break;
        }
    }

    if calls.is_empty() {
        return None;
    }

    if had_fence {
        let after_ws = skip_ws_from(raw, end_pos);
        if raw[after_ws..].starts_with("```") {
            end_pos = after_ws + 3;
        }
    }
    let after_ws = skip_ws_from(raw, end_pos);
    if raw[after_ws..].starts_with("</tool_call>") {
        end_pos = after_ws + "</tool_call>".len();
    }

    Some((calls, end_pos))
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
    if matches!(
        key,
        "path" | "pattern" | "glob" | "content" | "old_text" | "new_text" | "command"
    ) {
        return Value::String(text.to_string());
    }
    let trimmed = text.trim();
    if matches!(trimmed, "true" | "True") {
        return Value::Bool(true);
    }
    if matches!(trimmed, "false" | "False") {
        return Value::Bool(false);
    }
    if matches!(trimmed, "null" | "None") {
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
        && let Some(val) = parse_json_value(trimmed)
    {
        return Value::from(val);
    }
    Value::String(text.to_string())
}

/// Removes trailing commas before `}` or `]` outside quoted strings so models
/// emitting relaxed JSON still parse cleanly.
fn strip_trailing_json_commas(s: &str) -> Cow<'_, str> {
    if !s.contains(',') {
        return Cow::Borrowed(s);
    }
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut in_string = false;
    let mut escape = false;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if in_string {
            if escape {
                escape = false;
            } else if b == b'\\' {
                escape = true;
            } else if b == b'"' {
                in_string = false;
            }
            let ch = s[i..].chars().next().expect("valid utf-8");
            out.push(ch);
            i += ch.len_utf8();
            continue;
        }
        if b == b'"' {
            in_string = true;
            out.push('"');
            i += 1;
            continue;
        }
        if b == b',' {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < bytes.len() && matches!(bytes[j], b'}' | b']') {
                i += 1;
                continue;
            }
        }
        let ch = s[i..].chars().next().expect("valid utf-8");
        out.push(ch);
        i += ch.len_utf8();
    }
    Cow::Owned(out)
}

fn parse_json_value(text: &str) -> Option<serde_json::Value> {
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(text) {
        return Some(val);
    }
    let cleaned = strip_trailing_json_commas(text);
    serde_json::from_str::<serde_json::Value>(&cleaned).ok()
}

fn parse_json_call_object(text: &str) -> Option<ToolCallFunction> {
    let val = parse_json_value(text)?;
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
            } else if let Some(parsed) = parse_json_value(trimmed)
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
    let after_ws = skip_ws_from(raw, start);
    let (json_slice, consumed) = extract_balanced_json(&raw[after_ws..], b'{', b'}')?;
    let func = parse_json_call_object(json_slice)?;
    let mut end = after_ws + consumed;
    if let Some(after) = raw.get(end..) {
        let ws = after.len() - after.trim_start().len();
        if after[ws..].starts_with("<|end_message|>") {
            end += ws + "<|end_message|>".len();
        }
    }
    Some((vec![func], end))
}

/// Parses Mistral `[TOOL_CALLS]name[ARGS]{...}`, `[TOOL_CALLS][{"name":...}]`,
/// and single-object `[TOOL_CALLS]{"name":...}`.
fn parse_mistral_block(raw: &str, start: usize) -> Option<(Vec<ToolCallFunction>, usize)> {
    let after_ws = skip_ws_from(raw, start);
    let trimmed = &raw[after_ws..];

    if trimmed.starts_with('[') {
        let (arr_str, consumed) = extract_balanced_json(trimmed, b'[', b']')?;
        let arr = parse_json_value(arr_str)?;
        let items = arr.as_array()?;
        let calls: Vec<ToolCallFunction> = items.iter().filter_map(json_value_to_call).collect();
        if calls.is_empty() {
            return None;
        }
        return Some((calls, after_ws + consumed));
    }

    if trimmed.starts_with('{') {
        let (obj_str, consumed) = extract_balanced_json(trimmed, b'{', b'}')?;
        let func = parse_json_call_object(obj_str)?;
        return Some((vec![func], after_ws + consumed));
    }

    let args_tag = trimmed.find("[ARGS]")?;
    let name_slice = trimmed[..args_tag].trim_end_matches([' ', '\t']);
    if !is_valid_tool_ident(name_slice) {
        return None;
    }
    let name = name_slice.to_string();
    let args_start = skip_ws_from(raw, after_ws + args_tag + "[ARGS]".len());
    let args_src = &raw[args_start..];

    let (args, consumed) = if args_src.starts_with('{') {
        let (json_str, consumed) = extract_balanced_json(args_src, b'{', b'}')?;
        let val = parse_json_value(json_str)?;
        (normalize_json_args(Some(&val)), consumed)
    } else if let Some(rest) = args_src.strip_prefix("null")
        && !rest
            .chars()
            .next()
            .is_some_and(|ch| ch.is_alphanumeric() || ch == '_')
    {
        (Value::Object(BTreeMap::new()), "null".len())
    } else if args_src.starts_with('"') {
        let (decoded, consumed) = extract_json_string(args_src)?;
        let inner = decoded.trim();
        let args = if inner.is_empty() {
            Value::Object(BTreeMap::new())
        } else {
            let parsed = parse_json_value(inner)?;
            if !parsed.is_object() {
                return None;
            }
            Value::from(parsed)
        };
        (args, consumed)
    } else {
        return None;
    };

    Some((
        vec![ToolCallFunction {
            name,
            arguments: Some(args),
        }],
        args_start + consumed,
    ))
}

fn extract_json_string(s: &str) -> Option<(String, usize)> {
    let bytes = s.as_bytes();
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
            let raw = &s[..=i];
            let decoded: String = serde_json::from_str(raw).ok()?;
            return Some((decoded, i + 1));
        }
    }
    None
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

/// Shared cursor helpers for recursive-descent argument parsers.
trait Cursor {
    fn src(&self) -> &str;
    fn pos(&mut self) -> &mut usize;

    fn rest(&self) -> &str;

    fn skip_ws(&mut self) {
        let cur = *self.pos();
        let next = skip_ws_from(self.src(), cur);
        *self.pos() = next;
    }

    fn eat(&mut self, prefix: &str) -> bool {
        if self.rest().starts_with(prefix) {
            *self.pos() += prefix.len();
            true
        } else {
            false
        }
    }

    fn parse_ident(&mut self, allow_dot: bool) -> Option<String> {
        self.skip_ws();
        let start = *self.pos();
        while let Some(ch) = self.rest().chars().next() {
            if ch.is_alphanumeric() || ch == '_' || ch == '-' || (allow_dot && ch == '.') {
                *self.pos() += ch.len_utf8();
            } else {
                break;
            }
        }
        let end = *self.pos();
        (end > start).then(|| self.src()[start..end].to_string())
    }
}

fn parse_quoted_string(src: &str, pos: &mut usize, quote: char) -> Option<String> {
    if !src[*pos..].starts_with(quote) {
        return None;
    }
    *pos += quote.len_utf8();
    let mut out = String::new();
    let mut escape = false;
    while let Some(ch) = src[*pos..].chars().next() {
        *pos += ch.len_utf8();
        if escape {
            match ch {
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                '\\' => out.push('\\'),
                '"' => out.push('"'),
                '\'' => out.push('\''),
                other => {
                    out.push('\\');
                    out.push(other);
                }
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

fn parse_scalar_token(token: &str) -> Value {
    match token {
        "true" | "True" => Value::Bool(true),
        "false" | "False" => Value::Bool(false),
        "null" | "None" => Value::Null,
        _ => match token.parse::<f64>() {
            Ok(n) if n.is_finite() => Value::Number(n),
            _ => Value::String(token.to_string()),
        },
    }
}

fn parse_bracketed_list<P: Cursor>(
    p: &mut P,
    mut parse_val: impl FnMut(&mut P) -> Option<Value>,
) -> Option<Value> {
    p.skip_ws();
    if !p.eat("[") {
        return None;
    }
    let mut items = Vec::new();
    loop {
        p.skip_ws();
        if p.eat("]") {
            return Some(Value::Array(items));
        }
        items.push(parse_val(p)?);
        p.skip_ws();
        if p.eat(",") {
            continue;
        }
        if p.eat("]") {
            return Some(Value::Array(items));
        }
        return None;
    }
}

fn parse_braced_map<P: Cursor>(
    p: &mut P,
    mut parse_key: impl FnMut(&mut P) -> Option<String>,
    mut parse_val: impl FnMut(&mut P) -> Option<Value>,
) -> Option<Value> {
    p.skip_ws();
    if !p.eat("{") {
        return None;
    }
    let mut map = BTreeMap::new();
    loop {
        p.skip_ws();
        if p.eat("}") {
            return Some(Value::Object(map));
        }
        let key = parse_key(p)?;
        p.skip_ws();
        if !p.eat(":") {
            return None;
        }
        let val = parse_val(p)?;
        map.insert(key, val);
        p.skip_ws();
        if p.eat(",") {
            continue;
        }
        if p.eat("}") {
            return Some(Value::Object(map));
        }
        return None;
    }
}

/// Parses Gemma 3 (`<start_function_call>...<end_function_call>`) and Gemma 4
/// (`<|tool_call>...<tool_call|>`), parsing directly from `start` so strings
/// containing the close tag and unclosed blocks at EOF both work.
fn parse_gemma_block(
    raw: &str,
    start: usize,
    close_tag: &str,
) -> Option<(Vec<ToolCallFunction>, usize)> {
    let mut parser = GemmaParser::new(&raw[start..]);
    let mut calls = Vec::new();
    loop {
        let saved = parser.pos;
        parser.skip_ws();
        if parser.rest().is_empty() {
            return (!calls.is_empty()).then_some((calls, start + saved));
        }
        if parser.eat(close_tag) {
            return (!calls.is_empty()).then_some((calls, start + parser.pos));
        }
        match parser.parse_call() {
            Some(call) => calls.push(call),
            None => return (!calls.is_empty()).then_some((calls, start + saved)),
        }
    }
}

/// Minimal recursive-descent parser for Gemma's function-call argument grammar
/// (`{k:<|"|>str<|"|>, n:123}` and `{k:<escape>str<escape>}`).
struct GemmaParser<'a> {
    src: &'a str,
    pos: usize,
}

impl<'a> Cursor for GemmaParser<'a> {
    fn src(&self) -> &str {
        self.src
    }

    fn pos(&mut self) -> &mut usize {
        &mut self.pos
    }

    fn rest(&self) -> &str {
        &self.src[self.pos..]
    }
}

impl<'a> GemmaParser<'a> {
    fn new(src: &'a str) -> Self {
        Self { src, pos: 0 }
    }

    fn parse_call(&mut self) -> Option<ToolCallFunction> {
        self.skip_ws();
        let _ = self.eat("call:");
        let name = self.parse_ident(true)?;
        self.skip_ws();
        if !self.rest().starts_with('{') {
            return None;
        }
        let obj_start = self.pos;
        let args_val = if self.eat("{") {
            self.skip_ws();
            if self.rest().starts_with('{') {
                // Optional outer `{{ ... }}` wrapper with whitespace inside.
                let inner = self.parse_object()?;
                self.skip_ws();
                if !self.eat("}") {
                    return None;
                }
                inner
            } else {
                self.pos = obj_start;
                self.parse_object()?
            }
        } else {
            return None;
        };
        let args = match args_val {
            Value::Object(map) => Value::Object(map),
            _ => Value::Object(BTreeMap::new()),
        };
        Some(ToolCallFunction {
            name,
            arguments: Some(args),
        })
    }

    fn parse_object(&mut self) -> Option<Value> {
        parse_braced_map(self, Self::parse_key, Self::parse_value)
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
            return self.parse_double_quoted_string();
        }
        if self.rest().starts_with('\'') {
            return parse_quoted_string(self.src, &mut self.pos, '\'');
        }
        self.parse_ident(false)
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
            return self.parse_double_quoted_string().map(Value::String);
        }
        if rest.starts_with('\'') {
            return parse_quoted_string(self.src, &mut self.pos, '\'').map(Value::String);
        }
        if rest.starts_with('{') {
            return self.parse_object();
        }
        if rest.starts_with('[') {
            return parse_bracketed_list(self, Self::parse_value);
        }
        let start = self.pos;
        while let Some(ch) = self.rest().chars().next() {
            if matches!(ch, ',' | '}' | ']') || ch.is_whitespace() {
                break;
            }
            self.pos += ch.len_utf8();
        }
        let token = &self.src[start..self.pos];
        (!token.is_empty()).then(|| parse_scalar_token(token))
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

    fn parse_double_quoted_string(&mut self) -> Option<String> {
        if let Some((decoded, consumed)) = extract_json_string(self.rest()) {
            self.pos += consumed;
            return Some(decoded);
        }
        parse_quoted_string(self.src, &mut self.pos, '"')
    }
}

/// Parses LFM2.5 `<|tool_call_start|>[name(k="v", ...)]<|tool_call_end|>`
/// directly from `start` so `<|tool_call_end|>` inside a string or missing at
/// EOF both work cleanly.
fn parse_lfm_block(raw: &str, start: usize) -> Option<(Vec<ToolCallFunction>, usize)> {
    let mut parser = PythonCallParser {
        src: &raw[start..],
        pos: 0,
    };
    parser.skip_ws();
    let has_bracket = parser.eat("[");
    let calls = parser.parse_calls()?;
    if calls.is_empty() {
        return None;
    }
    let mut end_pos = parser.pos;
    parser.skip_ws();
    if has_bracket && parser.eat("]") {
        end_pos = parser.pos;
        parser.skip_ws();
    }
    if parser.eat("<|tool_call_end|>") {
        end_pos = parser.pos;
    }
    Some((calls, start + end_pos))
}

struct PythonCallParser<'a> {
    src: &'a str,
    pos: usize,
}

impl<'a> Cursor for PythonCallParser<'a> {
    fn src(&self) -> &str {
        self.src
    }

    fn pos(&mut self) -> &mut usize {
        &mut self.pos
    }

    fn rest(&self) -> &str {
        &self.src[self.pos..]
    }
}

impl<'a> PythonCallParser<'a> {
    fn parse_calls(&mut self) -> Option<Vec<ToolCallFunction>> {
        let mut calls = Vec::new();
        loop {
            let saved = self.pos;
            self.skip_ws();
            if self.rest().is_empty()
                || self.rest().starts_with(']')
                || self.rest().starts_with("<|tool_call_end|>")
            {
                self.pos = saved;
                break;
            }
            calls.push(self.parse_one_call()?);
            let after_call = self.pos;
            self.skip_ws();
            if self.eat(",") {
                continue;
            }
            self.pos = after_call;
            break;
        }
        Some(calls)
    }

    fn parse_one_call(&mut self) -> Option<ToolCallFunction> {
        let name = self.parse_ident(true)?;
        self.skip_ws();
        if !self.eat("(") {
            return None;
        }
        let mut args = BTreeMap::new();
        let mut positional_seen = false;
        loop {
            self.skip_ws();
            if self.eat(")") {
                break;
            }
            let arg_start = self.pos;
            let kwarg_key = if let Some(key) = self.parse_ident(false) {
                self.skip_ws();
                if self.eat("=") {
                    Some(key)
                } else {
                    self.pos = arg_start;
                    None
                }
            } else {
                self.pos = arg_start;
                None
            };

            let key = match kwarg_key {
                Some(k) => k,
                None if !positional_seen => {
                    positional_seen = true;
                    positional_arg_key(&name).to_string()
                }
                None => return None,
            };
            let val = self.parse_value()?;
            args.insert(key, val);
            self.skip_ws();
            if self.eat(",") {
                continue;
            }
            if self.eat(")") {
                break;
            }
            return None;
        }
        Some(ToolCallFunction {
            name,
            arguments: Some(Value::Object(args)),
        })
    }

    fn parse_dict_key(&mut self) -> Option<String> {
        self.skip_ws();
        let first = self.rest().chars().next()?;
        if first == '"' || first == '\'' {
            return parse_quoted_string(self.src, &mut self.pos, first);
        }
        self.parse_ident(false)
    }

    fn parse_value(&mut self) -> Option<Value> {
        self.skip_ws();
        let first = self.rest().chars().next()?;
        if first == '"' || first == '\'' {
            return parse_quoted_string(self.src, &mut self.pos, first).map(Value::String);
        }
        if first == '[' {
            return parse_bracketed_list(self, Self::parse_value);
        }
        if first == '{' {
            return parse_braced_map(self, Self::parse_dict_key, Self::parse_value);
        }
        let start = self.pos;
        while let Some(ch) = self.rest().chars().next() {
            if matches!(ch, ',' | ')' | ']' | '}' | ':') || ch.is_whitespace() {
                break;
            }
            self.pos += ch.len_utf8();
        }
        let token = &self.src[start..self.pos];
        (!token.is_empty()).then(|| parse_scalar_token(token))
    }
}

fn positional_arg_key(tool_name: &str) -> &'static str {
    match tool_name {
        "read" | "ls" => "path",
        "find" | "grep" => "pattern",
        _ => "value",
    }
}

/// Streaming filter that passes normal assistant prose straight through while
/// suppressing raw tool-call markup from stdout. Opening markers are held
/// briefly until valid tool-call syntax is confirmed, and suppression ends
/// cleanly once the matching closing sequence arrives so trailing prose or
/// subsequent tool calls stream normally. Suppressed text is buffered so
/// callers can still print it if post-turn parsing finds no actual tool calls.
/// Triple-backtick Markdown fenced code blocks at line starts are tracked so
/// tool-call examples inside fences stream through untouched.
pub struct ToolStreamFilter {
    pending: String,
    state: FilterState,
    had_suppression: bool,
    active_tool_name: Option<String>,
    suppressed_buf: String,
    /// True when the start of `self.pending` begins at a line start.
    at_line_start: bool,
    /// Active triple-backtick (or longer) fence tick count while inside a
    /// Markdown fenced code block.
    in_fence: Option<usize>,
}

enum FilterState {
    /// Normal prose streaming (possibly inside a Markdown fenced code block).
    Prose,
    /// Saw an opening marker outside a Markdown fence, holding text while
    /// peeking ahead to confirm valid tool-call syntax.
    PendingConfirm(PendingConfirm),
    /// Confirmed inside an active tool-call block; buffering into
    /// `suppressed_buf` until the matching closing sequence is seen.
    Suppressed(ActiveBlock),
}

struct PendingConfirm {
    marker: &'static str,
    /// Byte length of any stripped header (such as Inkling's
    /// `<|message_model|>NAME`) preceding `marker` inside `buf`.
    prefix_len: usize,
    buf: String,
}

struct ActiveBlock {
    /// Byte offset inside `suppressed_buf` where the tool-call payload
    /// immediately after the opening marker begins.
    payload_start: usize,
    /// Incremental scanner cursor inside `suppressed_buf`.
    scan_pos: usize,
    kind: BlockKind,
}

enum BlockKind {
    Xml {
        phase: XmlPhase,
    },
    Atem {
        phase: AtemPhase,
    },
    Delimited {
        close_tags: &'static [&'static str],
        delims: &'static [&'static str],
        allow_single_quote: bool,
        string_mode: DelimStringMode,
        name_style: DelimNameStyle,
    },
    Mistral {
        mode: MistralCloseMode,
        name_is_json: bool,
    },
}

enum XmlPhase {
    BetweenFunctions,
    InFunction,
    InParameter,
    AfterParamClose,
}

enum AtemPhase {
    Outer,
    InParam,
    AfterParamClose,
}

enum DelimStringMode {
    None,
    Quoted { quote: u8, escape: bool },
    Delimited(&'static str),
}

enum DelimNameStyle {
    Json,
    Gemma,
    Lfm,
}

enum MistralCloseMode {
    ArgsHeader,
    Balanced {
        open: u8,
        close: u8,
        started: bool,
        depth: usize,
        in_string: bool,
        escape: bool,
    },
    JsonString {
        started: bool,
        escape: bool,
    },
    Unbounded,
}

enum ConfirmDecision {
    NeedMore,
    Reject,
    Confirm {
        kind: BlockKind,
        initial_name: Option<String>,
        extra_scan_offset: usize,
    },
}

const GEMMA4_CLOSE_TAGS: &[&str] = &["<tool_call|>", "<|/tool_call>", "</tool_call>"];
const GEMMA3_CLOSE_TAGS: &[&str] = &["<end_function_call>"];
const GEMMA_STR_DELIMS: &[&str] = &["<|\"|>", "<escape>"];
const XML_TOOL_CLOSE_TAGS: &[&str] = &["</tool_call>"];
const INKLING_CLOSE_TAGS: &[&str] = &["<|end_message|>"];
const LFM_CLOSE_TAGS: &[&str] = &["<|tool_call_end|>"];

impl Default for ToolStreamFilter {
    fn default() -> Self {
        Self::new()
    }
}

impl ToolStreamFilter {
    pub fn new() -> Self {
        Self {
            pending: String::new(),
            state: FilterState::Prose,
            had_suppression: false,
            active_tool_name: None,
            suppressed_buf: String::new(),
            at_line_start: true,
            in_fence: None,
        }
    }

    /// True while actively inside a suppressed tool-call block.
    pub fn suppressed(&self) -> bool {
        matches!(self.state, FilterState::Suppressed(_))
    }

    /// True if any tool-call block was suppressed during this turn, even after
    /// un-suppressing on a closing tag.
    pub fn had_suppression(&self) -> bool {
        self.had_suppression
    }

    /// Current number of bytes buffered in the suppressed tool-call buffer.
    pub fn suppressed_bytes(&self) -> usize {
        self.suppressed_buf.len()
    }

    /// Best-effort peeked tool name from the active suppressed block, or
    /// `None` if not suppressed or the name has not been streamed yet.
    pub fn active_tool_name(&self) -> Option<&str> {
        if self.suppressed() {
            self.active_tool_name.as_deref()
        } else {
            None
        }
    }

    /// Takes and returns any text held back across suppressed tool-call blocks.
    pub fn take_suppressed(&mut self) -> String {
        if let FilterState::Suppressed(ref mut block) = self.state {
            block.payload_start = 0;
            block.scan_pos = 0;
        }
        std::mem::take(&mut self.suppressed_buf)
    }

    /// Discards any held-back suppressed text without returning it.
    pub fn clear_suppressed(&mut self) {
        if let FilterState::Suppressed(ref mut block) = self.state {
            block.payload_start = 0;
            block.scan_pos = 0;
        }
        self.suppressed_buf.clear();
    }

    /// Feeds the next streamed text chunk and returns the portion safe to print.
    pub fn push(&mut self, chunk: &str) -> String {
        if chunk.is_empty() {
            return String::new();
        }
        match &mut self.state {
            FilterState::Prose => self.pending.push_str(chunk),
            FilterState::PendingConfirm(pc) => pc.buf.push_str(chunk),
            FilterState::Suppressed(_) => self.suppressed_buf.push_str(chunk),
        }

        let mut out = String::new();
        loop {
            match &mut self.state {
                FilterState::Prose => {
                    if !self.process_prose(&mut out) {
                        break;
                    }
                }
                FilterState::PendingConfirm(_) => {
                    if !self.process_pending_confirm(&mut out) {
                        break;
                    }
                }
                FilterState::Suppressed(_) => {
                    if !self.process_suppressed() {
                        break;
                    }
                }
            }
        }
        out
    }

    /// Processes buffered prose in `self.pending`. Returns `true` if the state
    /// transitioned to `PendingConfirm` and the outer loop should continue.
    fn process_prose(&mut self, out: &mut String) -> bool {
        // Process every complete line first so fence open/close transitions
        // match `find_next_marker_outside_fences` exactly.
        while let Some(nl) = self.pending.find('\n') {
            let line_end = nl + 1;
            let line = &self.pending[..line_end];
            if let Some(fence_len) = self.in_fence {
                if self.at_line_start && is_closing_fence(line, fence_len) {
                    self.in_fence = None;
                }
                out.push_str(line);
                self.pending.drain(..line_end);
                self.at_line_start = true;
                continue;
            }
            if self.at_line_start
                && let Some(fence_len) = opening_fence_len(line)
            {
                self.in_fence = Some(fence_len);
                out.push_str(line);
                self.pending.drain(..line_end);
                self.at_line_start = true;
                continue;
            }
            if let Some((idx, marker)) = find_next_marker(line, 0) {
                self.begin_confirm(idx, marker, out);
                return true;
            }
            out.push_str(line);
            self.pending.drain(..line_end);
            self.at_line_start = true;
        }

        if self.pending.is_empty() {
            return false;
        }

        // Remaining partial line (contains no `\n`).
        if self.in_fence.is_some() {
            if self.at_line_start && could_be_closing_fence_line(&self.pending) {
                return false;
            }
            out.push_str(&self.pending);
            self.pending.clear();
            self.at_line_start = false;
            return false;
        }

        if self.at_line_start && could_be_opening_fence_line(&self.pending) {
            return false;
        }

        if let Some((idx, marker)) = find_next_marker(&self.pending, 0) {
            self.begin_confirm(idx, marker, out);
            return true;
        }

        let hold =
            trailing_marker_prefix_len(&self.pending).max(trailing_inkling_hold_len(&self.pending));
        let emit_len = self.pending.len() - hold;
        if emit_len > 0 {
            out.push_str(&self.pending[..emit_len]);
            self.pending.drain(..emit_len);
            self.at_line_start = false;
        }
        false
    }

    fn begin_confirm(&mut self, idx: usize, marker: &'static str, out: &mut String) {
        let mut emit_end = idx;
        if marker == INKLING_INVOKE_MARKER
            && let Some(header_idx) = self.pending[..idx].rfind(INKLING_MODEL_HEADER)
        {
            let between = &self.pending[header_idx + INKLING_MODEL_HEADER.len()..idx];
            if is_inkling_tool_header_name(between) {
                emit_end = header_idx;
            }
        }
        if emit_end > 0 {
            out.push_str(&self.pending[..emit_end]);
            self.at_line_start = self.pending[..emit_end].ends_with('\n');
        }
        let candidate = self.pending.split_off(emit_end);
        self.pending.clear();
        self.state = FilterState::PendingConfirm(PendingConfirm {
            marker,
            prefix_len: idx - emit_end,
            buf: candidate,
        });
    }

    /// Evaluates a candidate opening marker in `PendingConfirm`. Returns `true`
    /// if the state transitioned and the outer loop should continue.
    fn process_pending_confirm(&mut self, out: &mut String) -> bool {
        let decision = {
            let FilterState::PendingConfirm(ref pc) = self.state else {
                return false;
            };
            let after_marker = &pc.buf[pc.prefix_len + pc.marker.len()..];
            confirm_decision(pc.marker, after_marker)
        };

        match decision {
            ConfirmDecision::NeedMore => false,
            ConfirmDecision::Reject => {
                let FilterState::PendingConfirm(mut pc) =
                    std::mem::replace(&mut self.state, FilterState::Prose)
                else {
                    return false;
                };
                // Emit through the rejected opening marker so `Prose` never
                // re-matches the same marker, then feed any remainder back into
                // normal prose and fence processing.
                let release_end = pc.prefix_len + pc.marker.len();
                let remainder = pc.buf.split_off(release_end);
                out.push_str(&pc.buf);
                self.at_line_start = pc.buf.ends_with('\n');
                self.pending = remainder;
                true
            }
            ConfirmDecision::Confirm {
                kind,
                initial_name,
                extra_scan_offset,
            } => {
                let FilterState::PendingConfirm(pc) =
                    std::mem::replace(&mut self.state, FilterState::Prose)
                else {
                    return false;
                };
                let block_start = self.suppressed_buf.len();
                let mut tool_name = initial_name;
                if tool_name.is_none()
                    && pc.marker == INKLING_INVOKE_MARKER
                    && pc.prefix_len > INKLING_MODEL_HEADER.len()
                {
                    let header_name = &pc.buf[INKLING_MODEL_HEADER.len()..pc.prefix_len];
                    if !header_name.is_empty() {
                        tool_name = Some(header_name.to_string());
                    }
                }
                self.suppressed_buf.push_str(&pc.buf);
                let payload_start = block_start + pc.prefix_len + pc.marker.len();
                self.had_suppression = true;
                self.active_tool_name = tool_name;
                self.state = FilterState::Suppressed(ActiveBlock {
                    payload_start,
                    scan_pos: payload_start + extra_scan_offset,
                    kind,
                });
                true
            }
        }
    }

    /// Scans the active suppressed block for tool name extraction and its
    /// matching closing sequence. Returns `true` if the block closed and the
    /// outer loop should resume processing trailing prose.
    fn process_suppressed(&mut self) -> bool {
        let close_end = {
            let FilterState::Suppressed(ref mut block) = self.state else {
                return false;
            };
            scan_active_block(&self.suppressed_buf, block, &mut self.active_tool_name)
        };

        let Some(close_end) = close_end else {
            return false;
        };

        let trailing = self.suppressed_buf.split_off(close_end);
        self.state = FilterState::Prose;
        self.active_tool_name = None;
        self.at_line_start = self.suppressed_buf.ends_with('\n');
        self.pending = trailing;
        !self.pending.is_empty()
    }

    /// Flushes any held-back tail at end of turn when no confirmed tool call is
    /// active. Unconfirmed candidate markers held in lookahead are released as
    /// normal prose.
    pub fn flush(&mut self) -> String {
        match std::mem::replace(&mut self.state, FilterState::Prose) {
            FilterState::Prose => std::mem::take(&mut self.pending),
            FilterState::PendingConfirm(pc) => {
                self.pending.clear();
                pc.buf
            }
            FilterState::Suppressed(block) => {
                self.state = FilterState::Suppressed(block);
                self.pending.clear();
                String::new()
            }
        }
    }
}

fn confirm_decision(marker: &'static str, after_marker: &str) -> ConfirmDecision {
    let trimmed = after_marker.trim_start();
    if trimmed.is_empty() {
        return ConfirmDecision::NeedMore;
    }

    match marker {
        "<tool_call>" => confirm_tool_call(trimmed),
        "<|tool_call>" => confirm_gemma(trimmed, GEMMA4_CLOSE_TAGS),
        "<start_function_call>" => confirm_gemma(trimmed, GEMMA3_CLOSE_TAGS),
        INKLING_INVOKE_MARKER => {
            if trimmed.starts_with('{') {
                ConfirmDecision::Confirm {
                    kind: BlockKind::Delimited {
                        close_tags: INKLING_CLOSE_TAGS,
                        delims: &[],
                        allow_single_quote: false,
                        string_mode: DelimStringMode::None,
                        name_style: DelimNameStyle::Json,
                    },
                    initial_name: None,
                    extra_scan_offset: 0,
                }
            } else {
                ConfirmDecision::Reject
            }
        }
        "[TOOL_CALLS]" => confirm_mistral(after_marker, trimmed),
        "<|tool_call_start|>" => confirm_lfm(trimmed),
        ATEM_OPEN_MARKER => {
            if trimmed.starts_with("<atem:invoke") {
                ConfirmDecision::Confirm {
                    kind: BlockKind::Atem {
                        phase: AtemPhase::Outer,
                    },
                    initial_name: None,
                    extra_scan_offset: 0,
                }
            } else if "<atem:invoke".starts_with(trimmed) {
                ConfirmDecision::NeedMore
            } else {
                ConfirmDecision::Reject
            }
        }
        _ => ConfirmDecision::Reject,
    }
}

fn confirm_tool_call(trimmed: &str) -> ConfirmDecision {
    if trimmed.starts_with('{') || trimmed.starts_with('[') {
        return ConfirmDecision::Confirm {
            kind: BlockKind::Delimited {
                close_tags: XML_TOOL_CLOSE_TAGS,
                delims: &[],
                allow_single_quote: false,
                string_mode: DelimStringMode::None,
                name_style: DelimNameStyle::Json,
            },
            initial_name: None,
            extra_scan_offset: 0,
        };
    }
    if trimmed.starts_with('<') {
        if let Some(after_fn) = trimmed.strip_prefix("<function") {
            let after_ws = after_fn.trim_start_matches([' ', '\t']);
            if after_ws.is_empty() {
                return ConfirmDecision::NeedMore;
            }
            if after_ws.starts_with('=') {
                return ConfirmDecision::Confirm {
                    kind: BlockKind::Xml {
                        phase: XmlPhase::BetweenFunctions,
                    },
                    initial_name: None,
                    extra_scan_offset: 0,
                };
            }
            return ConfirmDecision::Reject;
        }
        if "<function".starts_with(trimmed) {
            return ConfirmDecision::NeedMore;
        }
        return ConfirmDecision::Reject;
    }
    if trimmed.starts_with('`') {
        if trimmed.len() < 3 && "```".starts_with(trimmed) {
            return ConfirmDecision::NeedMore;
        }
        let Some(after_ticks) = trimmed.strip_prefix("```") else {
            return ConfirmDecision::Reject;
        };
        let lang_len = after_ticks
            .bytes()
            .take_while(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
            .count();
        let after_lang = &after_ticks[lang_len..];
        if after_lang.is_empty() {
            return ConfirmDecision::NeedMore;
        }
        let after_ws = after_lang.trim_start();
        if after_ws.len() == after_lang.len()
            && !after_lang.starts_with('{')
            && !after_lang.starts_with('[')
        {
            return ConfirmDecision::Reject;
        }
        if after_ws.is_empty() {
            return ConfirmDecision::NeedMore;
        }
        if after_ws.starts_with('{') || after_ws.starts_with('[') {
            return ConfirmDecision::Confirm {
                kind: BlockKind::Delimited {
                    close_tags: XML_TOOL_CLOSE_TAGS,
                    delims: &[],
                    allow_single_quote: false,
                    string_mode: DelimStringMode::None,
                    name_style: DelimNameStyle::Json,
                },
                initial_name: None,
                extra_scan_offset: 0,
            };
        }
        return ConfirmDecision::Reject;
    }
    ConfirmDecision::Reject
}

fn confirm_gemma(trimmed: &str, close_tags: &'static [&'static str]) -> ConfirmDecision {
    let make_gemma = || ConfirmDecision::Confirm {
        kind: BlockKind::Delimited {
            close_tags,
            delims: GEMMA_STR_DELIMS,
            allow_single_quote: true,
            string_mode: DelimStringMode::None,
            name_style: DelimNameStyle::Gemma,
        },
        initial_name: None,
        extra_scan_offset: 0,
    };
    if trimmed.starts_with("call:") {
        return make_gemma();
    }
    if "call:".starts_with(trimmed) {
        return ConfirmDecision::NeedMore;
    }
    let ident_len = leading_tool_ident_len(trimmed);
    if ident_len == 0 || ident_len > INKLING_MAX_NAME_BYTES {
        return ConfirmDecision::Reject;
    }
    let rest = trimmed[ident_len..].trim_start_matches([' ', '\t']);
    if rest.is_empty() {
        ConfirmDecision::NeedMore
    } else if rest.starts_with('{') {
        make_gemma()
    } else {
        ConfirmDecision::Reject
    }
}

fn confirm_mistral(after_marker: &str, trimmed: &str) -> ConfirmDecision {
    if trimmed.starts_with('[') {
        return ConfirmDecision::Confirm {
            kind: BlockKind::Mistral {
                mode: MistralCloseMode::Balanced {
                    open: b'[',
                    close: b']',
                    started: false,
                    depth: 0,
                    in_string: false,
                    escape: false,
                },
                name_is_json: true,
            },
            initial_name: None,
            extra_scan_offset: 0,
        };
    }
    if trimmed.starts_with('{') {
        return ConfirmDecision::Confirm {
            kind: BlockKind::Mistral {
                mode: MistralCloseMode::Balanced {
                    open: b'{',
                    close: b'}',
                    started: false,
                    depth: 0,
                    in_string: false,
                    escape: false,
                },
                name_is_json: true,
            },
            initial_name: None,
            extra_scan_offset: 0,
        };
    }
    let ident_len = leading_tool_ident_len(trimmed);
    if ident_len == 0 || ident_len > INKLING_MAX_NAME_BYTES {
        return ConfirmDecision::Reject;
    }
    let after_ident = &trimmed[ident_len..];
    let rest = after_ident.trim_start_matches([' ', '\t']);
    if rest.is_empty() {
        return ConfirmDecision::NeedMore;
    }
    if rest.starts_with("[ARGS]") {
        let ws_len = after_marker.len() - trimmed.len();
        let gap_len = after_ident.len() - rest.len();
        return ConfirmDecision::Confirm {
            kind: BlockKind::Mistral {
                mode: MistralCloseMode::ArgsHeader,
                name_is_json: false,
            },
            initial_name: Some(trimmed[..ident_len].to_string()),
            extra_scan_offset: ws_len + ident_len + gap_len + "[ARGS]".len(),
        };
    }
    if "[ARGS]".starts_with(rest) {
        ConfirmDecision::NeedMore
    } else {
        ConfirmDecision::Reject
    }
}

fn confirm_lfm(trimmed: &str) -> ConfirmDecision {
    let make_lfm = || ConfirmDecision::Confirm {
        kind: BlockKind::Delimited {
            close_tags: LFM_CLOSE_TAGS,
            delims: &[],
            allow_single_quote: true,
            string_mode: DelimStringMode::None,
            name_style: DelimNameStyle::Lfm,
        },
        initial_name: None,
        extra_scan_offset: 0,
    };
    if trimmed.starts_with('[') {
        return make_lfm();
    }
    let ident_len = leading_tool_ident_len(trimmed);
    if ident_len == 0 || ident_len > INKLING_MAX_NAME_BYTES {
        return ConfirmDecision::Reject;
    }
    let rest = trimmed[ident_len..].trim_start_matches([' ', '\t']);
    if rest.is_empty() {
        ConfirmDecision::NeedMore
    } else if rest.starts_with('(') {
        make_lfm()
    } else {
        ConfirmDecision::Reject
    }
}

fn leading_tool_ident_len(s: &str) -> usize {
    s.bytes().take_while(|&b| is_inkling_name_byte(b)).count()
}

fn scan_active_block(
    buf: &str,
    block: &mut ActiveBlock,
    active_tool_name: &mut Option<String>,
) -> Option<usize> {
    let payload_start = block.payload_start.min(buf.len());
    match &mut block.kind {
        BlockKind::Xml { phase } => {
            scan_xml_block(buf, &mut block.scan_pos, phase, active_tool_name)
        }
        BlockKind::Atem { phase } => {
            scan_atem_block(buf, &mut block.scan_pos, phase, active_tool_name)
        }
        BlockKind::Delimited {
            close_tags,
            delims,
            allow_single_quote,
            string_mode,
            name_style,
        } => {
            if active_tool_name.is_none() {
                let payload = &buf[payload_start..];
                *active_tool_name = match name_style {
                    DelimNameStyle::Json => peek_json_tool_name(payload),
                    DelimNameStyle::Gemma => peek_prefixed_ident_before(payload, "call:", '{'),
                    DelimNameStyle::Lfm => peek_prefixed_ident_before(payload, "[", '('),
                };
            }
            scan_delimited_block(
                buf,
                &mut block.scan_pos,
                close_tags,
                delims,
                *allow_single_quote,
                string_mode,
            )
        }
        BlockKind::Mistral { mode, name_is_json } => {
            if *name_is_json && active_tool_name.is_none() {
                *active_tool_name = peek_json_tool_name(&buf[payload_start..]);
            }
            scan_mistral_block(buf, &mut block.scan_pos, mode)
        }
    }
}

fn scan_xml_block(
    buf: &str,
    scan_pos: &mut usize,
    phase: &mut XmlPhase,
    active_tool_name: &mut Option<String>,
) -> Option<usize> {
    loop {
        match phase {
            XmlPhase::BetweenFunctions => {
                let pos = skip_ws_from(buf, *scan_pos);
                if pos == buf.len() {
                    *scan_pos = pos;
                    return None;
                }
                let rest = &buf[pos..];
                if rest.starts_with("</tool_call>") {
                    return Some(pos + "</tool_call>".len());
                }
                if let Some((name, after_open)) = parse_xml_open_tag(rest, "function") {
                    let clean = name.split_whitespace().next().unwrap_or(&name);
                    if !clean.is_empty() {
                        *active_tool_name = Some(clean.to_string());
                    }
                    *scan_pos = buf.len() - after_open.len();
                    *phase = XmlPhase::InFunction;
                    continue;
                }
                if "</tool_call>".starts_with(rest) || is_incomplete_xml_open_tag(rest, "function")
                {
                    *scan_pos = pos;
                    return None;
                }
                *scan_pos = advance_past_stray_tag_text(buf, pos);
            }
            XmlPhase::InFunction => {
                let pos = skip_ws_from(buf, *scan_pos);
                if pos == buf.len() {
                    *scan_pos = pos;
                    return None;
                }
                let rest = &buf[pos..];
                if rest.starts_with("</function>") {
                    *scan_pos = pos + "</function>".len();
                    *phase = XmlPhase::BetweenFunctions;
                    continue;
                }
                if rest.starts_with("</tool_call>") {
                    return Some(pos + "</tool_call>".len());
                }
                if let Some((_, after_open)) = parse_xml_open_tag(rest, "parameter") {
                    *scan_pos = buf.len() - after_open.len();
                    *phase = XmlPhase::InParameter;
                    continue;
                }
                if "</function>".starts_with(rest)
                    || "</tool_call>".starts_with(rest)
                    || is_incomplete_xml_open_tag(rest, "parameter")
                {
                    *scan_pos = pos;
                    return None;
                }
                *scan_pos = advance_past_stray_tag_text(buf, pos);
            }
            XmlPhase::InParameter => {
                const CLOSE: &str = "</parameter>";
                if let Some(rel) = buf[*scan_pos..].find(CLOSE) {
                    *scan_pos += rel + CLOSE.len();
                    *phase = XmlPhase::AfterParamClose;
                    continue;
                }
                let hold = trailing_prefix_of(&buf[*scan_pos..], CLOSE);
                *scan_pos = buf.len() - hold;
                return None;
            }
            XmlPhase::AfterParamClose => {
                let pos = skip_ws_from(buf, *scan_pos);
                if pos == buf.len() {
                    *scan_pos = pos;
                    return None;
                }
                let rest = &buf[pos..];
                if rest.starts_with("</function>") {
                    *scan_pos = pos + "</function>".len();
                    *phase = XmlPhase::BetweenFunctions;
                    continue;
                }
                if rest.starts_with("</tool_call>") {
                    return Some(pos + "</tool_call>".len());
                }
                if let Some((_, after_open)) = parse_xml_open_tag(rest, "parameter") {
                    *scan_pos = buf.len() - after_open.len();
                    *phase = XmlPhase::InParameter;
                    continue;
                }
                if "</function>".starts_with(rest)
                    || "</tool_call>".starts_with(rest)
                    || is_incomplete_xml_open_tag(rest, "parameter")
                {
                    *scan_pos = pos;
                    return None;
                }
                // The `</parameter>` we just passed was literal text inside the
                // parameter value rather than its closing tag.
                *scan_pos = pos;
                *phase = XmlPhase::InParameter;
            }
        }
    }
}

fn scan_atem_block(
    buf: &str,
    scan_pos: &mut usize,
    phase: &mut AtemPhase,
    active_tool_name: &mut Option<String>,
) -> Option<usize> {
    loop {
        match phase {
            AtemPhase::Outer => {
                let pos = skip_ws_from(buf, *scan_pos);
                if pos == buf.len() {
                    *scan_pos = pos;
                    return None;
                }
                let rest = &buf[pos..];
                if rest.starts_with("</atem:function_calls>") {
                    return Some(pos + "</atem:function_calls>".len());
                }
                if rest.starts_with("</atem:invoke>") {
                    *scan_pos = pos + "</atem:invoke>".len();
                    continue;
                }
                if let Some((name, after_open)) = parse_atem_named_open(rest, "atem:invoke") {
                    *active_tool_name = Some(name);
                    *scan_pos = buf.len() - after_open.len();
                    continue;
                }
                if let Some((_, after_open)) = parse_atem_named_open(rest, "atem:parameter") {
                    *scan_pos = buf.len() - after_open.len();
                    *phase = AtemPhase::InParam;
                    continue;
                }
                if "</atem:function_calls>".starts_with(rest)
                    || "</atem:invoke>".starts_with(rest)
                    || is_incomplete_atem_open_tag(rest, "atem:invoke")
                    || is_incomplete_atem_open_tag(rest, "atem:parameter")
                {
                    *scan_pos = pos;
                    return None;
                }
                *scan_pos = advance_past_stray_tag_text(buf, pos);
            }
            AtemPhase::InParam => {
                const CLOSE: &str = "</atem:parameter>";
                if let Some(rel) = buf[*scan_pos..].find(CLOSE) {
                    *scan_pos += rel + CLOSE.len();
                    *phase = AtemPhase::AfterParamClose;
                    continue;
                }
                let hold = trailing_prefix_of(&buf[*scan_pos..], CLOSE);
                *scan_pos = buf.len() - hold;
                return None;
            }
            AtemPhase::AfterParamClose => {
                let pos = skip_ws_from(buf, *scan_pos);
                if pos == buf.len() {
                    *scan_pos = pos;
                    return None;
                }
                let rest = &buf[pos..];
                if rest.starts_with("</atem:function_calls>") {
                    return Some(pos + "</atem:function_calls>".len());
                }
                if rest.starts_with("</atem:invoke>") {
                    *scan_pos = pos + "</atem:invoke>".len();
                    *phase = AtemPhase::Outer;
                    continue;
                }
                if let Some((_, after_open)) = parse_atem_named_open(rest, "atem:parameter") {
                    *scan_pos = buf.len() - after_open.len();
                    *phase = AtemPhase::InParam;
                    continue;
                }
                if "</atem:function_calls>".starts_with(rest)
                    || "</atem:invoke>".starts_with(rest)
                    || is_incomplete_atem_open_tag(rest, "atem:parameter")
                {
                    *scan_pos = pos;
                    return None;
                }
                *scan_pos = pos;
                *phase = AtemPhase::InParam;
            }
        }
    }
}

fn scan_delimited_block(
    buf: &str,
    scan_pos: &mut usize,
    close_tags: &'static [&'static str],
    delims: &'static [&'static str],
    allow_single_quote: bool,
    string_mode: &mut DelimStringMode,
) -> Option<usize> {
    let bytes = buf.as_bytes();
    let mut pos = *scan_pos;
    while pos < bytes.len() {
        match string_mode {
            DelimStringMode::Quoted { quote, escape } => {
                let b = bytes[pos];
                if *escape {
                    *escape = false;
                } else if b == b'\\' {
                    *escape = true;
                } else if b == *quote {
                    *string_mode = DelimStringMode::None;
                }
                pos += 1;
            }
            DelimStringMode::Delimited(delim) => {
                if let Some(rel) = buf[pos..].find(*delim) {
                    pos += rel + delim.len();
                    *string_mode = DelimStringMode::None;
                } else {
                    let hold = trailing_prefix_of(&buf[pos..], delim);
                    *scan_pos = buf.len() - hold;
                    return None;
                }
            }
            DelimStringMode::None => {
                let b = bytes[pos];
                if b == b'"' || (allow_single_quote && b == b'\'') {
                    *string_mode = DelimStringMode::Quoted {
                        quote: b,
                        escape: false,
                    };
                    pos += 1;
                    continue;
                }
                if b == b'<' {
                    let rest = &buf[pos..];
                    for &tag in close_tags {
                        if rest.starts_with(tag) {
                            return Some(pos + tag.len());
                        }
                    }
                    let mut entered_delim = false;
                    for &delim in delims {
                        if rest.starts_with(delim) {
                            pos += delim.len();
                            *string_mode = DelimStringMode::Delimited(delim);
                            entered_delim = true;
                            break;
                        }
                    }
                    if entered_delim {
                        continue;
                    }
                    if close_tags.iter().any(|tag| tag.starts_with(rest))
                        || delims.iter().any(|delim| delim.starts_with(rest))
                    {
                        *scan_pos = pos;
                        return None;
                    }
                }
                pos += 1;
            }
        }
    }
    *scan_pos = pos;
    None
}

fn scan_mistral_block(
    buf: &str,
    scan_pos: &mut usize,
    mode: &mut MistralCloseMode,
) -> Option<usize> {
    loop {
        match mode {
            MistralCloseMode::ArgsHeader => {
                let pos = skip_ws_from(buf, *scan_pos);
                if pos == buf.len() {
                    *scan_pos = pos;
                    return None;
                }
                let rest = &buf[pos..];
                if rest.starts_with('{') {
                    *scan_pos = pos;
                    *mode = MistralCloseMode::Balanced {
                        open: b'{',
                        close: b'}',
                        started: false,
                        depth: 0,
                        in_string: false,
                        escape: false,
                    };
                    continue;
                }
                if rest.starts_with('"') {
                    *scan_pos = pos;
                    *mode = MistralCloseMode::JsonString {
                        started: false,
                        escape: false,
                    };
                    continue;
                }
                if rest.starts_with("null") {
                    return Some(pos + "null".len());
                }
                if "null".starts_with(rest) {
                    *scan_pos = pos;
                    return None;
                }
                *scan_pos = buf.len();
                *mode = MistralCloseMode::Unbounded;
                return None;
            }
            MistralCloseMode::Balanced {
                open,
                close,
                started,
                depth,
                in_string,
                escape,
            } => {
                let bytes = buf.as_bytes();
                let mut pos = *scan_pos;
                while pos < bytes.len() {
                    let b = bytes[pos];
                    if *in_string {
                        if *escape {
                            *escape = false;
                        } else if b == b'\\' {
                            *escape = true;
                        } else if b == b'"' {
                            *in_string = false;
                        }
                    } else if b == b'"' {
                        *in_string = true;
                    } else if b == *open {
                        *started = true;
                        *depth += 1;
                    } else if b == *close {
                        *depth = depth.saturating_sub(1);
                        if *started && *depth == 0 {
                            return Some(pos + 1);
                        }
                    }
                    pos += 1;
                }
                *scan_pos = pos;
                return None;
            }
            MistralCloseMode::JsonString { started, escape } => {
                let bytes = buf.as_bytes();
                let mut pos = *scan_pos;
                while pos < bytes.len() {
                    let b = bytes[pos];
                    if !*started {
                        if b == b'"' {
                            *started = true;
                        }
                    } else if *escape {
                        *escape = false;
                    } else if b == b'\\' {
                        *escape = true;
                    } else if b == b'"' {
                        return Some(pos + 1);
                    }
                    pos += 1;
                }
                *scan_pos = pos;
                return None;
            }
            MistralCloseMode::Unbounded => {
                *scan_pos = buf.len();
                return None;
            }
        }
    }
}

fn is_incomplete_xml_open_tag(rest: &str, tag: &str) -> bool {
    let Some(after_lt) = rest.strip_prefix('<') else {
        return false;
    };
    if after_lt.is_empty() || tag.starts_with(after_lt) {
        return true;
    }
    let Some(after_tag) = after_lt.strip_prefix(tag) else {
        return false;
    };
    let trimmed = after_tag.trim_start_matches([' ', '\t']);
    if trimmed.is_empty() {
        return true;
    }
    let Some(after_eq) = trimmed.strip_prefix('=') else {
        return false;
    };
    !after_eq.contains('>') && after_eq.len() < 128 && !after_eq.contains('\n')
}

fn is_incomplete_atem_open_tag(rest: &str, tag: &str) -> bool {
    let Some(after_lt) = rest.strip_prefix('<') else {
        return false;
    };
    if after_lt.is_empty() || tag.starts_with(after_lt) {
        return true;
    }
    let Some(after_tag) = after_lt.strip_prefix(tag) else {
        return false;
    };
    (after_tag.is_empty() || after_tag.starts_with(char::is_whitespace))
        && !after_tag.contains('>')
        && after_tag.len() < 128
}

fn advance_past_stray_tag_text(buf: &str, pos: usize) -> usize {
    let rest = &buf[pos..];
    let step = rest.chars().next().map_or(1, char::len_utf8);
    let next_lt = rest[step..].find('<').map_or(rest.len(), |r| step + r);
    pos + next_lt
}

fn peek_json_tool_name(s: &str) -> Option<String> {
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] != b'"' {
            i += 1;
            continue;
        }
        let (key, consumed) = extract_json_string(&s[i..])?;
        i += consumed;
        if key != "name" {
            continue;
        }
        let after_key = skip_ws_from(s, i);
        if !s[after_key..].starts_with(':') {
            continue;
        }
        let val_start = skip_ws_from(s, after_key + 1);
        if !s[val_start..].starts_with('"') {
            continue;
        }
        let (val, _) = extract_json_string(&s[val_start..])?;
        let trimmed = val.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }
    None
}

fn peek_prefixed_ident_before(s: &str, optional_prefix: &str, open: char) -> Option<String> {
    let trimmed = s.trim_start();
    let rest = trimmed
        .strip_prefix(optional_prefix)
        .unwrap_or(trimmed)
        .trim_start();
    let name_len = leading_tool_ident_len(rest);
    if name_len == 0 {
        return None;
    }
    rest[name_len..]
        .trim_start()
        .starts_with(open)
        .then(|| rest[..name_len].to_string())
}

fn could_be_opening_fence_line(partial_line: &str) -> bool {
    let trimmed = partial_line.trim_start_matches([' ', '\t']);
    if trimmed.is_empty() {
        return true;
    }
    let ticks = trimmed.bytes().take_while(|&b| b == b'`').count();
    if ticks == 0 {
        return false;
    }
    if ticks < 3 {
        return ticks == trimmed.len();
    }
    !trimmed[ticks..].contains('`')
}

fn could_be_closing_fence_line(partial_line: &str) -> bool {
    let trimmed = partial_line.trim_start_matches([' ', '\t']);
    let ticks = trimmed.bytes().take_while(|&b| b == b'`').count();
    trimmed[ticks..]
        .bytes()
        .all(|b| matches!(b, b' ' | b'\t' | b'\r'))
}

/// Length in bytes of the longest suffix of `s` that is a proper prefix of
/// `needle`.
fn trailing_prefix_of(s: &str, needle: &str) -> usize {
    let max_check = needle.len().saturating_sub(1).min(s.len());
    for len in (1..=max_check).rev() {
        if s.is_char_boundary(s.len() - len) && needle.starts_with(&s[s.len() - len..]) {
            return len;
        }
    }
    0
}

/// Length in bytes of the longest suffix of `s` that is a proper prefix of any
/// marker in [`TOOL_OPEN_MARKERS`].
fn trailing_marker_prefix_len(s: &str) -> usize {
    let mut best = 0usize;
    for &marker in TOOL_OPEN_MARKERS {
        let len = trailing_prefix_of(s, marker);
        if len > best {
            best = len;
        }
    }
    best
}

/// Holds back Inkling's `<|message_model|>NAME` prefix (up to 64 identifier
/// bytes, optionally followed by a proper prefix of
/// `<|content_invoke_tool_json|>`) so `NAME` never leaks to stdout if an invoke
/// marker follows, while releasing immediately on `<|content_text|>`,
/// whitespace/newlines, or names longer than 64 bytes.
fn trailing_inkling_hold_len(s: &str) -> usize {
    let mut best = trailing_prefix_of(s, INKLING_MODEL_HEADER);
    if let Some(header_idx) = s.rfind(INKLING_MODEL_HEADER) {
        let after = &s[header_idx + INKLING_MODEL_HEADER.len()..];
        let name_len = after
            .bytes()
            .take_while(|&b| is_inkling_name_byte(b))
            .count();
        if name_len <= INKLING_MAX_NAME_BYTES {
            let tail = &after[name_len..];
            if tail.is_empty()
                || (tail.len() < INKLING_INVOKE_MARKER.len()
                    && INKLING_INVOKE_MARKER.starts_with(tail))
            {
                best = best.max(s.len() - header_idx);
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
    fn ignores_tool_markers_inside_fenced_code_blocks() {
        let raw = concat!(
            "Example call:\n",
            "```xml\n",
            "<tool_call>\n",
            "{\"name\": \"read\", \"arguments\": {\"path\": \"ignored.rs\"}}\n",
            "</tool_call>\n",
            "```\n",
            "And in Python:\n",
            "```\n",
            "<|tool_call_start|>[ls(path=\"ignored\")]<|tool_call_end|>\n",
            "```\n",
            "Now for real:\n",
            "<tool_call>{\"name\": \"ls\", \"arguments\": {\"path\": \"src\"}}</tool_call>"
        );
        let mut next = 1;
        let parsed = parse_tool_calls(raw, &mut next);
        assert_eq!(parsed.calls.len(), 1);
        assert_eq!(parsed.calls[0].function.name, "ls");
        assert!(parsed.text.contains("ignored.rs"));
        assert!(parsed.text.contains("<|tool_call_start|>"));
    }

    #[test]
    fn parses_multiple_xml_functions_and_quoted_spaced_tags() {
        let raw = concat!(
            "<tool_call>\n",
            "<function = \"ls\">\n<parameter = \"path\">src</parameter>\n</function>\n",
            "<function='read'>\n<parameter='path'>Cargo.toml</parameter>\n",
            "<parameter=flag>True</parameter>\n<parameter=off>False</parameter>\n",
            "<parameter=empty>None</parameter>\n</function>\n",
            "</tool_call>"
        );
        let mut next = 1;
        let parsed = parse_tool_calls(raw, &mut next);
        assert_eq!(parsed.text, "");
        assert_eq!(parsed.calls.len(), 2);
        assert_eq!(parsed.calls[0].function.name, "ls");
        assert_eq!(parsed.calls[1].function.name, "read");
        let args = parsed.calls[1].function.arguments.as_ref().unwrap();
        assert_eq!(args.get("path").and_then(Value::as_str), Some("Cargo.toml"));
        assert_eq!(args.get("flag"), Some(&Value::Bool(true)));
        assert_eq!(args.get("off"), Some(&Value::Bool(false)));
        assert_eq!(args.get("empty"), Some(&Value::Null));
    }

    #[test]
    fn handles_unclosed_tool_call_without_swallowing_subsequent_call_or_prose() {
        let raw_xml = "<tool_call><function=ls><parameter=path>src</parameter></function>\nNext:\n<tool_call><function=read><parameter=path>a.rs</function>";
        let mut next = 1;
        let parsed = parse_tool_calls(raw_xml, &mut next);
        assert_eq!(parsed.calls.len(), 2);
        assert_eq!(parsed.calls[0].function.name, "ls");
        assert_eq!(parsed.calls[1].function.name, "read");
        assert_eq!(
            parsed.calls[1]
                .function
                .arguments
                .as_ref()
                .unwrap()
                .get("path")
                .and_then(Value::as_str),
            Some("a.rs")
        );
        assert_eq!(parsed.text, "Next:");

        let raw_json =
            "<tool_call>{\"name\":\"ls\",\"arguments\":{\"path\":\"src\"}}\nTrailing prose.";
        let parsed_json = parse_tool_calls(raw_json, &mut next);
        assert_eq!(parsed_json.calls.len(), 1);
        assert_eq!(parsed_json.calls[0].function.name, "ls");
        assert_eq!(parsed_json.text, "Trailing prose.");
    }

    #[test]
    fn parses_json_array_fences_consecutive_objects_and_trailing_commas() {
        let fenced_array = concat!(
            "<tool_call>\n```json\n",
            "[{\"name\": \"ls\", \"arguments\": {\"path\": \"src\",},}, ",
            "{\"name\": \"read\", \"arguments\": {\"path\": \"Cargo.toml\",}}]\n",
            "```\n</tool_call>"
        );
        let mut next = 1;
        let parsed = parse_tool_calls(fenced_array, &mut next);
        assert_eq!(parsed.calls.len(), 2);
        assert_eq!(parsed.calls[0].function.name, "ls");
        assert_eq!(parsed.calls[1].function.name, "read");

        let consecutive = concat!(
            "<tool_call>\n",
            "{\"name\": \"ls\", \"arguments\": {\"path\": \"app\",}}\n",
            "{\"name\": \"grep\", \"arguments\": {\"pattern\": \"a, }\",}}\n",
            "</tool_call>"
        );
        let parsed2 = parse_tool_calls(consecutive, &mut next);
        assert_eq!(parsed2.calls.len(), 2);
        assert_eq!(parsed2.calls[0].function.name, "ls");
        assert_eq!(parsed2.calls[1].function.name, "grep");
        assert_eq!(
            parsed2.calls[1]
                .function
                .arguments
                .as_ref()
                .unwrap()
                .get("pattern")
                .and_then(Value::as_str),
            Some("a, }")
        );
    }

    #[test]
    fn xml_parameter_preserves_literal_close_tag_in_grep_pattern() {
        let raw = concat!(
            "<tool_call><function=grep>",
            "<parameter=pattern>find </parameter> literal</parameter>",
            "<parameter=path>src</parameter>",
            "</function></tool_call>"
        );
        let mut next = 1;
        let parsed = parse_tool_calls(raw, &mut next);
        assert_eq!(parsed.calls.len(), 1);
        let args = parsed.calls[0].function.arguments.as_ref().unwrap();
        assert_eq!(
            args.get("pattern").and_then(Value::as_str),
            Some("find </parameter> literal")
        );
        assert_eq!(args.get("path").and_then(Value::as_str), Some("src"));
    }

    #[test]
    fn xml_parameter_preserves_literal_tool_call_and_function_tags() {
        for literal in ["<tool_call>", "</tool_call>", "</function>"] {
            let raw = format!(
                "<tool_call><function=grep><parameter=pattern>{literal}</parameter><parameter=path>src</parameter></function></tool_call>"
            );
            let mut next = 1;
            let parsed = parse_tool_calls(&raw, &mut next);
            assert_eq!(parsed.calls.len(), 1, "failed for literal {literal}");
            assert_eq!(parsed.calls[0].function.name, "grep");
            let args = parsed.calls[0].function.arguments.as_ref().unwrap();
            assert_eq!(
                args.get("pattern").and_then(Value::as_str),
                Some(literal),
                "pattern truncated for literal {literal}"
            );
            assert_eq!(
                args.get("path").and_then(Value::as_str),
                Some("src"),
                "path dropped for literal {literal}"
            );
        }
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
    fn gemma_handles_embedded_close_tag_double_braces_single_quotes_and_unclosed_eos() {
        let embedded = "<|tool_call>call:grep{{ pattern: <|\"|><tool_call|><|\"|>, path: 'src' }} call:ls{ { path: 'app' } }<tool_call|>";
        let mut next = 1;
        let parsed = parse_tool_calls(embedded, &mut next);
        assert_eq!(parsed.calls.len(), 2);
        assert_eq!(parsed.calls[0].function.name, "grep");
        let args0 = parsed.calls[0].function.arguments.as_ref().unwrap();
        assert_eq!(
            args0.get("pattern").and_then(Value::as_str),
            Some("<tool_call|>")
        );
        assert_eq!(args0.get("path").and_then(Value::as_str), Some("src"));
        assert_eq!(parsed.calls[1].function.name, "ls");
        assert_eq!(
            parsed.calls[1]
                .function
                .arguments
                .as_ref()
                .unwrap()
                .get("path")
                .and_then(Value::as_str),
            Some("app")
        );

        let unclosed = "<|tool_call>call:read{path:'Cargo.toml'}";
        let parsed_unclosed = parse_tool_calls(unclosed, &mut next);
        assert_eq!(parsed_unclosed.calls.len(), 1);
        assert_eq!(parsed_unclosed.calls[0].function.name, "read");
    }

    #[test]
    fn parses_inkling_tool_call_and_strips_model_header() {
        let raw = "<|message_model|>read<|content_invoke_tool_json|>\n  {\"name\":\"read\",\"args\":{\"path\":\"README.md\"}}<|end_message|>";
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
    fn mistral_rejects_prose_names_and_handles_null_string_and_single_object() {
        let prose_then_call =
            "The tag [TOOL_CALLS] is used before [ARGS] in Mistral.\n[TOOL_CALLS]ls[ARGS]null";
        let mut next = 1;
        let parsed = parse_tool_calls(prose_then_call, &mut next);
        assert_eq!(parsed.calls.len(), 1);
        assert_eq!(parsed.calls[0].function.name, "ls");
        assert_eq!(
            parsed.calls[0].function.arguments,
            Some(Value::Object(BTreeMap::new()))
        );
        assert!(parsed.text.contains("[TOOL_CALLS] is used before [ARGS]"));

        let stringified = "[TOOL_CALLS]read[ARGS]\"{\\\"path\\\":\\\"Cargo.toml\\\"}\"";
        let parsed_str = parse_tool_calls(stringified, &mut next);
        assert_eq!(parsed_str.calls.len(), 1);
        assert_eq!(
            parsed_str.calls[0]
                .function
                .arguments
                .as_ref()
                .unwrap()
                .get("path")
                .and_then(Value::as_str),
            Some("Cargo.toml")
        );

        let single_obj = "[TOOL_CALLS]{\"name\":\"ls\",\"arguments\":{\"path\":\"src\"}}";
        let parsed_obj = parse_tool_calls(single_obj, &mut next);
        assert_eq!(parsed_obj.calls.len(), 1);
        assert_eq!(parsed_obj.calls[0].function.name, "ls");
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
    fn lfm_handles_nested_collections_regex_escapes_positional_and_embedded_end_tag() {
        let raw = concat!(
            "<|tool_call_start|>[",
            "grep(pattern=\"\\d+\\s+\\w+\\.rs\", extra=[1, {'a': True}], marker=\"<|tool_call_end|>\"), ",
            "read(\"Cargo.toml\")",
            "]<|tool_call_end|>"
        );
        let mut next = 1;
        let parsed = parse_tool_calls(raw, &mut next);
        assert_eq!(parsed.calls.len(), 2);
        let g = parsed.calls[0].function.arguments.as_ref().unwrap();
        assert_eq!(
            g.get("pattern").and_then(Value::as_str),
            Some(r"\d+\s+\w+\.rs")
        );
        assert_eq!(
            g.get("marker").and_then(Value::as_str),
            Some("<|tool_call_end|>")
        );
        assert!(matches!(g.get("extra"), Some(Value::Array(items)) if items.len() == 2));

        assert_eq!(parsed.calls[1].function.name, "read");
        assert_eq!(
            parsed.calls[1]
                .function
                .arguments
                .as_ref()
                .unwrap()
                .get("path")
                .and_then(Value::as_str),
            Some("Cargo.toml")
        );

        let eof_only = "<|tool_call_start|>find(\"*.rs\"), custom(\"hello\")";
        let parsed_eof = parse_tool_calls(eof_only, &mut next);
        assert_eq!(parsed_eof.calls.len(), 2);
        assert_eq!(
            parsed_eof.calls[0]
                .function
                .arguments
                .as_ref()
                .unwrap()
                .get("pattern")
                .and_then(Value::as_str),
            Some("*.rs")
        );
        assert_eq!(
            parsed_eof.calls[1]
                .function
                .arguments
                .as_ref()
                .unwrap()
                .get("value")
                .and_then(Value::as_str),
            Some("hello")
        );
    }

    #[test]
    fn stream_filter_emits_prose_and_hides_tool_markup() {
        let mut filter = ToolStreamFilter::new();
        let mut shown = String::new();
        shown.push_str(&filter.push("Checking "));
        shown.push_str(&filter.push("now.\n<tool"));
        assert!(!filter.suppressed());
        shown.push_str(&filter.push("_call>\n{"));
        assert!(filter.suppressed());
        assert!(filter.had_suppression());
        assert_eq!(filter.active_tool_name(), None);
        shown.push_str(&filter.push("\"name\":\"ls\"}"));
        assert!(filter.suppressed());
        assert_eq!(filter.active_tool_name(), Some("ls"));
        shown.push_str(&filter.push("</tool_call>"));
        shown.push_str(&filter.flush());
        assert_eq!(shown, "Checking now.\n");
        assert!(!filter.suppressed());
        assert!(filter.had_suppression());
        assert_eq!(filter.active_tool_name(), None);
        assert_eq!(
            filter.suppressed_bytes(),
            "<tool_call>\n{\"name\":\"ls\"}</tool_call>".len()
        );
        assert_eq!(
            filter.take_suppressed(),
            "<tool_call>\n{\"name\":\"ls\"}</tool_call>"
        );
        assert_eq!(filter.suppressed_bytes(), 0);
        assert_eq!(filter.take_suppressed(), "");

        let mut plain = ToolStreamFilter::new();
        let mut out = String::new();
        for chunk in ["a < ", "b and ", "[not a call]"] {
            out.push_str(&plain.push(chunk));
        }
        out.push_str(&plain.flush());
        assert_eq!(out, "a < b and [not a call]");
        assert!(!plain.suppressed());
        assert!(!plain.had_suppression());
    }

    #[test]
    fn stream_filter_holds_inkling_tool_name_and_releases_non_tool_text() {
        let mut invoke = ToolStreamFilter::new();
        let mut shown = String::new();
        for chunk in [
            "Checking.",
            "<|message_",
            "model|>",
            "read",
            "<|content_invoke_",
            "tool_json|>{\"name\":\"read\"}",
        ] {
            shown.push_str(&invoke.push(chunk));
        }
        assert!(invoke.suppressed());
        assert_eq!(invoke.active_tool_name(), Some("read"));
        shown.push_str(&invoke.push("<|end_message|>"));
        shown.push_str(&invoke.flush());
        assert_eq!(shown, "Checking.");
        assert!(!invoke.suppressed());
        assert!(invoke.had_suppression());
        assert!(
            invoke
                .take_suppressed()
                .starts_with("<|message_model|>read<|content_invoke_tool_json|>")
        );

        let mut cleared = ToolStreamFilter::new();
        assert_eq!(cleared.push("ok<tool_call>{}"), "ok");
        assert!(cleared.suppressed());
        assert!(cleared.had_suppression());
        cleared.clear_suppressed();
        assert!(cleared.had_suppression());
        assert_eq!(cleared.suppressed_bytes(), 0);
        assert_eq!(cleared.take_suppressed(), "");

        let mut normal = ToolStreamFilter::new();
        let mut out = String::new();
        for chunk in ["<|message_model|>", "<|content_", "text|>Hello"] {
            out.push_str(&normal.push(chunk));
        }
        assert_eq!(out, "<|message_model|><|content_text|>Hello");
        assert!(!normal.suppressed());
        assert!(!normal.had_suppression());

        let mut spaced = ToolStreamFilter::new();
        assert_eq!(spaced.push("<|message_model|>read"), "");
        assert_eq!(spaced.push(" more"), "<|message_model|>read more");

        let mut long_name = ToolStreamFilter::new();
        let sixty_four = "a".repeat(64);
        assert_eq!(
            long_name.push(&format!("<|message_model|>{sixty_four}")),
            ""
        );
        assert_eq!(
            long_name.push("b"),
            format!("<|message_model|>{sixty_four}b")
        );
    }

    #[test]
    fn stream_filter_emits_fenced_tool_example_and_suppresses_following_real_call() {
        let example_prefix = concat!(
            "Here is an example:\n",
            "```xml\n",
            "<tool_call>\n",
            "{\"name\": \"read\", \"arguments\": {\"path\": \"example.rs\"}}\n",
            "</tool_call>\n",
            "```\n",
            "Now calling the real tool:\n"
        );
        let real_call = "<tool_call>{\"name\":\"ls\",\"arguments\":{\"path\":\"src\"}}</tool_call>";
        let full = format!("{example_prefix}{real_call}");

        // Test several chunking granularities, including 1-byte and split-fence boundaries.
        for chunk_size in [1usize, 2, 3, 5, 11, 29] {
            let mut filter = ToolStreamFilter::new();
            let mut shown = String::new();
            let mut saw_suppressed = false;
            let bytes = full.as_bytes();
            let mut i = 0;
            while i < bytes.len() {
                let end = (i + chunk_size).min(bytes.len());
                shown.push_str(&filter.push(&full[i..end]));
                if filter.suppressed() {
                    saw_suppressed = true;
                }
                i = end;
            }
            shown.push_str(&filter.flush());
            assert_eq!(
                shown, example_prefix,
                "fenced example truncated for chunk_size={chunk_size}"
            );
            assert!(
                saw_suppressed || chunk_size >= real_call.len(),
                "expected active suppression mid-stream for chunk_size={chunk_size}"
            );
            assert!(!filter.suppressed());
            assert!(filter.had_suppression());
            assert_eq!(filter.take_suppressed(), real_call);
        }
    }

    #[test]
    fn stream_filter_qwen35_xml_streams_tool_name_and_unsuppresses_for_trailing_prose() {
        let call = concat!(
            "<tool_call>\n",
            "<function=write>\n",
            "<parameter=path>a.js</parameter>\n",
            "<parameter=content>console.log('hi');</parameter>\n",
            "</function>\n",
            "</tool_call>"
        );
        let full = format!("Before.\n{call}\nDone writing a.js!");

        for chunk_size in [1usize, 2, 3, 5, 7, 13, 37] {
            let mut filter = ToolStreamFilter::new();
            let mut shown = String::new();
            let mut saw_write_name = false;
            let mut saw_suppressed_bytes = false;
            let bytes = full.as_bytes();
            let mut i = 0;
            while i < bytes.len() {
                let end = (i + chunk_size).min(bytes.len());
                shown.push_str(&filter.push(&full[i..end]));
                if filter.suppressed() {
                    if filter.active_tool_name() == Some("write") {
                        saw_write_name = true;
                    }
                    if filter.suppressed_bytes() > 0 {
                        saw_suppressed_bytes = true;
                    }
                }
                i = end;
            }
            shown.push_str(&filter.flush());
            assert_eq!(
                shown, "Before.\n\nDone writing a.js!",
                "chunk_size={chunk_size}"
            );
            assert!(
                saw_write_name,
                "missed tool name for chunk_size={chunk_size}"
            );
            assert!(
                saw_suppressed_bytes,
                "missed suppressed bytes for chunk_size={chunk_size}"
            );
            assert!(!filter.suppressed());
            assert!(filter.had_suppression());
            assert_eq!(filter.active_tool_name(), None);
            assert_eq!(filter.take_suppressed(), call);
        }
    }

    #[test]
    fn stream_filter_xml_parameter_with_literal_close_tags_does_not_unsuppress_early() {
        let call = concat!(
            "<tool_call><function=write>",
            "<parameter=path>parser_test.txt</parameter>",
            "<parameter=content>",
            "example </tool_call> and </function> and </parameter> literal text",
            "</parameter>",
            "</function></tool_call>"
        );
        let full = format!("{call}\nTrailing prose.");

        for chunk_size in [1usize, 2, 4, 9, 19] {
            let mut filter = ToolStreamFilter::new();
            let mut shown = String::new();
            let bytes = full.as_bytes();
            let mut i = 0;
            while i < bytes.len() {
                let end = (i + chunk_size).min(bytes.len());
                shown.push_str(&filter.push(&full[i..end]));
                i = end;
            }
            shown.push_str(&filter.flush());
            assert_eq!(
                shown, "\nTrailing prose.",
                "premature unsuppression for chunk_size={chunk_size}"
            );
            assert!(!filter.suppressed());
            assert!(filter.had_suppression());
            assert_eq!(filter.take_suppressed(), call);
        }
    }

    #[test]
    fn stream_filter_releases_false_positive_markers_in_prose() {
        let cases = [
            "<tool_call> is used for tools.",
            "Models emit <tool_call> tags when invoking functions.",
            "<tool_call>\nThis line is plain prose, not a call.",
            "<tool_call>\n```python\nprint('hi')\n```\n",
            "<tool_call><functions> are not tool calls",
            "<start_function_call> is a Gemma 3 marker.",
            "<|tool_call> is a Gemma 4 marker.",
            "The tag [TOOL_CALLS] is used before [ARGS] in Mistral.",
            "<|tool_call_start|> is LFM2.5 syntax.",
            "<atem:function_calls> starts a Glimmer block.",
            "Trailing bare marker at EOF: <tool_call>",
        ];

        for text in cases {
            for chunk_size in [1usize, 3, 11, text.len()] {
                let mut filter = ToolStreamFilter::new();
                let mut shown = String::new();
                let bytes = text.as_bytes();
                let mut i = 0;
                while i < bytes.len() {
                    let end = (i + chunk_size).min(bytes.len());
                    shown.push_str(&filter.push(&text[i..end]));
                    assert!(
                        !filter.suppressed(),
                        "false positive latched on {text:?} chunk_size={chunk_size}"
                    );
                    i = end;
                }
                shown.push_str(&filter.flush());
                assert_eq!(
                    shown, text,
                    "prose corrupted on {text:?} chunk_size={chunk_size}"
                );
                assert!(!filter.suppressed());
                assert!(!filter.had_suppression());
                assert_eq!(filter.suppressed_bytes(), 0);
                assert_eq!(filter.active_tool_name(), None);
            }
        }
    }

    #[test]
    fn stream_filter_handles_consecutive_tool_calls_with_prose_between() {
        let call1 =
            "<tool_call><function=ls><parameter=path>src</parameter></function></tool_call>";
        let call2 = "<tool_call><function=read><parameter=path>Cargo.toml</parameter></function></tool_call>";
        let full = format!("Step 1:\n{call1}\nStep 2:\n{call2}\nAll done.");

        for chunk_size in [1usize, 3, 8, 23, full.len()] {
            let mut filter = ToolStreamFilter::new();
            let mut shown = String::new();
            let mut names_seen = Vec::new();
            let bytes = full.as_bytes();
            let mut i = 0;
            while i < bytes.len() {
                let end = (i + chunk_size).min(bytes.len());
                shown.push_str(&filter.push(&full[i..end]));
                if let Some(name) = filter.active_tool_name()
                    && names_seen.last().map(String::as_str) != Some(name)
                {
                    names_seen.push(name.to_string());
                }
                i = end;
            }
            shown.push_str(&filter.flush());
            assert_eq!(
                shown, "Step 1:\n\nStep 2:\n\nAll done.",
                "chunk_size={chunk_size}"
            );
            assert!(!filter.suppressed());
            assert!(filter.had_suppression());
            assert_eq!(filter.active_tool_name(), None);
            assert_eq!(filter.take_suppressed(), format!("{call1}{call2}"));
            if chunk_size <= 8 {
                assert_eq!(names_seen, vec!["ls", "read"]);
            }
        }
    }

    #[test]
    fn stream_filter_unsuppresses_other_formats_and_peeks_tool_names() {
        // Gemma 4 with embedded close tag inside delimited string.
        let mut g4 = ToolStreamFilter::new();
        let mut shown = String::new();
        shown.push_str(&g4.push("Look: <|tool_call>call:grep{"));
        assert!(g4.suppressed());
        assert_eq!(g4.active_tool_name(), Some("grep"));
        shown.push_str(&g4.push("pattern:<|\"|><tool_call|><|\"|>}<tool_call|> after"));
        shown.push_str(&g4.flush());
        assert_eq!(shown, "Look:  after");
        assert!(!g4.suppressed());
        assert!(g4.had_suppression());

        // Gemma 3 (<start_function_call> ... <end_function_call>).
        let mut g3 = ToolStreamFilter::new();
        assert_eq!(g3.push("<start_function_call>call:read{"), "");
        assert!(g3.suppressed());
        assert_eq!(g3.active_tool_name(), Some("read"));
        assert_eq!(
            g3.push("path:<escape>a.rs<escape>}<end_function_call>OK"),
            "OK"
        );
        assert!(!g3.suppressed());

        // LFM2.5 (<|tool_call_start|> ... <|tool_call_end|>) with embedded end tag.
        let mut lfm = ToolStreamFilter::new();
        assert_eq!(lfm.push("<|tool_call_start|>[bash("), "");
        assert!(lfm.suppressed());
        assert_eq!(lfm.active_tool_name(), Some("bash"));
        assert_eq!(
            lfm.push("cmd=\"<|tool_call_end|>\")]<|tool_call_end|>done"),
            "done"
        );
        assert!(!lfm.suppressed());

        // Muse Glimmer (<atem:function_calls> ... </atem:function_calls>).
        let mut atem = ToolStreamFilter::new();
        assert_eq!(
            atem.push(
                "<atem:function_calls><atem:invoke name=\"grep\"><atem:parameter name=\"pattern\">"
            ),
            ""
        );
        assert!(atem.suppressed());
        assert_eq!(atem.active_tool_name(), Some("grep"));
        assert_eq!(
            atem.push(
                "</atem:function_calls></atem:parameter></atem:invoke></atem:function_calls>tail"
            ),
            "tail"
        );
        assert!(!atem.suppressed());

        // Mistral [TOOL_CALLS]name[ARGS]{...} followed by prose.
        let mut mistral = ToolStreamFilter::new();
        assert_eq!(mistral.push("[TOOL_CALLS]ls[ARGS]{"), "");
        assert!(mistral.suppressed());
        assert_eq!(mistral.active_tool_name(), Some("ls"));
        assert_eq!(mistral.push("\"path\":\"src\"}next"), "next");
        assert!(!mistral.suppressed());

        // JSON <tool_call> with fenced JSON and literal </tool_call> inside a string.
        let mut fenced_json = ToolStreamFilter::new();
        assert_eq!(
            fenced_json.push("<tool_call>\n```json\n{\"name\": \"bash\", "),
            ""
        );
        assert!(fenced_json.suppressed());
        assert_eq!(fenced_json.active_tool_name(), Some("bash"));
        assert_eq!(
            fenced_json
                .push("\"arguments\": {\"cmd\": \"echo </tool_call>\"}}\n```\n</tool_call>bye"),
            "bye"
        );
        assert!(!fenced_json.suppressed());
    }

    #[test]
    fn parses_glimmer_atem_tool_calls_and_strips_recipient_header() {
        let raw = concat!(
            "<|start|>assistant to=commentary<|message|>Checking files<|eom|>",
            "<|start|>assistant to=grep<|message|><atem:function_calls>\n",
            "<atem:invoke name=\"grep\">\n",
            "<atem:parameter name=\"pattern\">fn main\nsecond line</atem:parameter>\n",
            "<atem:parameter name=\"max_results\">25</atem:parameter>\n",
            "<atem:parameter name=\"case_sensitive\">true</atem:parameter>\n",
            "</atem:invoke>\n",
            "</atem:function_calls>"
        );
        let mut next_id = 1;
        let parsed = parse_tool_calls(raw, &mut next_id);
        assert_eq!(
            parsed.text,
            "<|start|>assistant to=commentary<|message|>Checking files<|eom|>"
        );
        assert_eq!(parsed.calls.len(), 1);
        assert_eq!(parsed.calls[0].function.name, "grep");
        let args = parsed.calls[0]
            .function
            .arguments
            .as_ref()
            .and_then(Value::as_object)
            .expect("object args");
        assert_eq!(
            args.get("pattern"),
            Some(&Value::String("fn main\nsecond line".to_string()))
        );
        assert_eq!(args.get("max_results"), Some(&Value::Number(25.0)));
        assert_eq!(args.get("case_sensitive"), Some(&Value::Bool(true)));
    }
}
