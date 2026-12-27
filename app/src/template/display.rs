//! Reads a model's framing tokens (`<|message_model|>`, `<|end_message|>`) and
//! reasoning tags from its chat template. Display only.

/// How one template frames its messages.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DisplayTags {
    /// Opens the reasoning block, e.g. `<|content_thinking|>`.
    pub thinking_open: Option<String>,
    /// Closes it, usually the message terminator.
    pub thinking_close: Option<String>,
    /// Tokens the template emits as structure around content.
    pub framing: Vec<String>,
}

/// Reasoning delimiters that belong to the reasoning splitter, never to
/// message framing.
const REASONING_TOKENS: &[&str] = &[
    "<think>",
    "</think>",
    "<|channel>thought",
    "<channel|>",
    "<|content_thinking|>",
];

const GEMMA4_THINK_OPEN: &str = "<|channel>thought";
const GEMMA4_THINK_CLOSE: &str = "<channel|>";
const GLIMMER_SELF_TAG: &str = "<|start|>assistant to=self<|message|>";
const GLIMMER_THINK_OPEN: &str = " to=self<|message|>";
const GLIMMER_THINK_CLOSE: &str = "<|eom|>";

/// Reads the framing tokens and the reasoning block from a template source.
///
/// A framing token is any short quoted `<...>` literal.
pub fn display_tags(template: &str) -> DisplayTags {
    if template.len() > crate::template::jinja::MAX_TEMPLATE_BYTES {
        return DisplayTags::default();
    }
    if template.contains(GLIMMER_SELF_TAG) && template.contains(GLIMMER_THINK_CLOSE) {
        return DisplayTags {
            thinking_open: Some(GLIMMER_THINK_OPEN.to_string()),
            thinking_close: Some(GLIMMER_THINK_CLOSE.to_string()),
            framing: vec![
                "<|start|>assistant to=user<|message|>".to_string(),
                "<|start|>assistant to=commentary<|message|>".to_string(),
                " to=user<|message|>".to_string(),
                " to=commentary<|message|>".to_string(),
                "<|start|>assistant".to_string(),
                "<|eot|>".to_string(),
                "<|eom|>".to_string(),
                "<|start|>".to_string(),
                "<|message|>".to_string(),
            ],
        };
    }
    let literals = quoted_angle_tokens(template);
    if literals.is_empty() {
        return DisplayTags::default();
    }
    // The reasoning tags are the literals around the reasoning field on the
    // line that wraps it, not its first mention (an `is defined` check).
    let (thinking_open, thinking_close) = reasoning_block(template, &literals);
    // Only message-wrapping markers. Stripping tool or image tokens would cut
    // answers that mention them.
    let wrapping = wrapping_lines(template);
    let mut framing: Vec<String> = Vec::new();
    for (position, token) in literals {
        if Some(&token) == thinking_open.as_ref()
            || REASONING_TOKENS.contains(&token.as_str())
            || framing.contains(&token)
        {
            continue;
        }
        let Some(&(_, _, is_reasoning_line)) = wrapping
            .iter()
            .find(|(start, end, _)| position >= *start && position < *end)
        else {
            continue;
        };
        if Some(&token) == thinking_close.as_ref() && is_reasoning_line {
            continue;
        }
        framing.push(token);
    }
    DisplayTags {
        thinking_open,
        thinking_close,
        framing,
    }
}

/// Byte ranges of the lines that wrap a message field, plus whether the line
/// wraps a reasoning field.
fn wrapping_lines(template: &str) -> Vec<(usize, usize, bool)> {
    const INCLUDE: &[&str] = &[
        "message.content",
        "message.role",
        "message['role']",
        "message['content']",
        "reasoning_content",
        "reasoning_text",
        "content_text",
        "role_token",
    ];
    const EXCLUDE: &[&str] = &[
        "tool_call",
        "tool_response",
        "content_invoke_tool_json",
        "content_image",
        "unused_",
    ];
    let mut ranges = Vec::new();
    let mut start = 0usize;
    for line in template.split_inclusive('\n') {
        let end = start + line.len();
        let excluded = EXCLUDE.iter().any(|marker| line.contains(marker));
        if !excluded && INCLUDE.iter().any(|field| line.contains(field)) {
            let is_reasoning = line.contains("reasoning_content")
                || line.contains("reasoning_text")
                || line.contains("thinking_text");
            ranges.push((start, end, is_reasoning));
        }
        start = end;
    }
    ranges
}

/// Returns the literals around the reasoning field, if any.
fn reasoning_block(
    template: &str,
    literals: &[(usize, String)],
) -> (Option<String>, Option<String>) {
    const FIELDS: &[&str] = &["reasoning_content", "reasoning_text", "thinking_text"];
    let mut line_start = 0usize;
    for line in template.split_inclusive('\n') {
        let line_end = line_start + line.len();
        if let Some(rel) = FIELDS.iter().filter_map(|field| line.find(field)).min() {
            let field_pos = line_start + rel;
            let open = literals
                .iter()
                .filter(|(pos, _)| *pos >= line_start && *pos < field_pos)
                .map(|(_, token)| token)
                .next_back();
            let close = literals
                .iter()
                .filter(|(pos, _)| *pos > field_pos && *pos < line_end)
                .map(|(_, token)| token)
                .next();
            if let (Some(open), Some(close)) = (open, close)
                && open != close
            {
                return (Some(open.clone()), Some(close.clone()));
            }
        }
        line_start = line_end;
    }
    if template.contains(GEMMA4_THINK_OPEN) && template.contains(GEMMA4_THINK_CLOSE) {
        return (
            Some(GEMMA4_THINK_OPEN.to_string()),
            Some(GEMMA4_THINK_CLOSE.to_string()),
        );
    }
    (None, None)
}

/// Strips leading and trailing literal or escaped `\n`/`\r` sequences from a
/// quoted template literal so `'\n</think>\n'` exposes `</think>`.
fn trim_quoted_newlines(mut text: &str) -> &str {
    loop {
        if let Some(rest) = text
            .strip_prefix('\n')
            .or_else(|| text.strip_prefix('\r'))
            .or_else(|| text.strip_prefix("\\n"))
            .or_else(|| text.strip_prefix("\\r"))
        {
            text = rest;
        } else if let Some(rest) = text
            .strip_suffix('\n')
            .or_else(|| text.strip_suffix('\r'))
            .or_else(|| text.strip_suffix("\\n"))
            .or_else(|| text.strip_suffix("\\r"))
        {
            text = rest;
        } else {
            break;
        }
    }
    text
}

/// Every quoted `<...>` token in the source, with its position.
///
/// One literal often carries several tokens back to back
/// (`"<|message_system|><|content_text|>Thinking effort level: "`), so each
/// literal is split into the run of tokens at its start.
fn quoted_angle_tokens(template: &str) -> Vec<(usize, String)> {
    // Every occurrence keeps its position: the block's closing token usually
    // appears earlier in the template too, and only the one after the reasoning
    // field closes the block.
    let mut out: Vec<(usize, String)> = Vec::new();
    let bytes = template.as_bytes();
    let mut index = 0usize;
    while index < bytes.len() {
        if bytes[index..].starts_with(b"{#") {
            match template[index + 2..].find("#}") {
                Some(rel) => index += 2 + rel + 2,
                None => break,
            }
            continue;
        }
        let quote = bytes[index];
        if quote != b'"' && quote != b'\'' {
            index += 1;
            continue;
        }
        let start = index + 1;
        let mut end = start;
        while end < bytes.len() {
            if bytes[end] == b'\\' && end + 1 < bytes.len() {
                end += 2;
                continue;
            }
            if bytes[end] == quote {
                break;
            }
            end += 1;
        }
        if end >= bytes.len() {
            break;
        }
        let mut rest = trim_quoted_newlines(&template[start..end]);
        while rest.starts_with('<') {
            if let Some(after) = rest.strip_prefix(GEMMA4_THINK_OPEN) {
                out.push((index, GEMMA4_THINK_OPEN.to_string()));
                rest = after;
                continue;
            }
            let Some(close) = rest.find('>') else { break };
            let token = &rest[..=close];
            let plausible = token.len() <= 40 && !token.contains(' ') && token.len() > 2;
            if !plausible {
                break;
            }
            out.push((index, token.to_string()));
            rest = &rest[close + 1..];
        }
        index = end + 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Inkling's shape: a role map, an effort message, reasoning wrapped in one
    /// token and terminated by the message end.
    const INKLING: &str = r#"
{%- set role_token = {"user": "<|message_user|>", "assistant": "<|message_model|>"} -%}
{{- "<|message_system|><|content_text|>Thinking effort level: " -}}{{- "<|end_message|>" -}}
{%- if message.role == "assistant" -%}
    {{- rtok ~ "<|content_thinking|>" ~ message.reasoning_content ~ "<|end_message|>" -}}
    {{- rtok ~ "<|content_text|>" ~ message.content ~ "<|end_message|>" -}}
{%- endif -%}
"#;

    #[test]
    fn the_reasoning_block_is_the_token_before_the_reasoning_field() {
        let tags = display_tags(INKLING);
        assert_eq!(tags.thinking_open.as_deref(), Some("<|content_thinking|>"));
        assert_eq!(tags.thinking_close.as_deref(), Some("<|end_message|>"));
    }

    #[test]
    fn a_guard_that_mentions_the_field_does_not_win() {
        // Inkling tests `is defined` on the field a line before it wraps it; the
        // literal before that guard belongs to the effort message, not the block.
        let template = r#"
{{- "<|message_system|><|content_text|>Thinking effort level: " -}}{{- "<|end_message|>" -}}
{%- if message.role == "assistant" and message.reasoning_content is defined -%}
    {{- rtok ~ "<|content_thinking|>" ~ message.reasoning_content ~ "<|end_message|>" -}}
{%- endif -%}
"#;
        let tags = display_tags(template);
        assert_eq!(tags.thinking_open.as_deref(), Some("<|content_thinking|>"));
        assert_eq!(tags.thinking_close.as_deref(), Some("<|end_message|>"));
    }

    #[test]
    fn every_framing_token_is_collected_but_the_thinking_one() {
        let tags = display_tags(INKLING);
        for token in [
            "<|message_user|>",
            "<|message_model|>",
            "<|message_system|>",
            "<|content_text|>",
            "<|end_message|>",
        ] {
            assert!(
                tags.framing.iter().any(|t| t == token),
                "{token} missing from {:?}",
                tags.framing
            );
        }
        assert!(
            !tags.framing.iter().any(|t| t == "<|content_thinking|>"),
            "the thinking tag is handled by the splitter, not stripped as framing"
        );
    }

    #[test]
    fn a_template_with_no_markers_reads_as_empty() {
        let tags = display_tags("{% for m in messages %}{{ m.content }}{% endfor %}");
        assert_eq!(tags, DisplayTags::default());
    }

    #[test]
    fn a_chatml_template_has_no_block_and_keeps_its_feature_tokens() {
        // `im_start`/`im_end` wrap the message and are stripped; `<tools>` is a
        // feature the answer may legitimately mention, so it is not.
        let template = r#"
{%- if tools -%}{{- "<tools>" -}}{%- endif -%}
{{- "<|im_start|>" ~ message.role ~ "\n" ~ message.content ~ "<|im_end|>" -}}
"#;
        let tags = display_tags(template);
        assert_eq!(tags.thinking_open, None);
        assert!(tags.framing.iter().any(|t| t == "<|im_start|>"), "{tags:?}");
        assert!(
            !tags.framing.iter().any(|t| t == "<tools>"),
            "a feature token is not framing: {tags:?}"
        );
    }

    #[test]
    fn the_derived_tags_split_an_inkling_stream() {
        // End to end for the differentiator: the tags read from the template are
        // the tags the splitter uses, so reasoning is dim and the answer plain.
        let tags = display_tags(INKLING);
        let open = tags.thinking_open.expect("open");
        let close = tags.thinking_close.expect("close");
        let mut splitter = mantle_decoding::reasoning::Splitter::with_tags(
            mantle_decoding::reasoning::ThinkTags::new(open, close),
        );
        let stream = "<|message_model|><|content_thinking|>two times three is six<|end_message|><|message_model|><|content_text|>6";
        let deltas = splitter.push(stream);
        let kinds: Vec<mantle_decoding::reasoning::DeltaKind> =
            deltas.iter().map(|d| d.kind).collect();
        assert!(
            kinds.contains(&mantle_decoding::reasoning::DeltaKind::Reasoning)
                && kinds.contains(&mantle_decoding::reasoning::DeltaKind::Content),
            "{kinds:?}"
        );
    }

    #[test]
    fn inkling_tool_and_image_lines_are_excluded_from_framing() {
        let template = r#"
{%- set role_token = {"user": "<|message_user|>", "assistant": "<|message_model|>", "system": "<|message_system|>", "tool": "<|message_tool|>"} -%}
{{- rtok ~ "<|content_thinking|>" ~ message.reasoning_content ~ "<|end_message|>" -}}
{{- rtok ~ "<|content_text|>" ~ message.content ~ "<|end_message|>" -}}
{{- rtok ~ "<|content_image|><|unused_200054|><|end_message|>" -}}
{{- "<|message_model|>" ~ fn.name ~ "<|content_invoke_tool_json|>" -}}
"#;
        let tags = display_tags(template);
        assert_eq!(tags.thinking_open.as_deref(), Some("<|content_thinking|>"));
        assert_eq!(tags.thinking_close.as_deref(), Some("<|end_message|>"));
        for forbidden in [
            "<|content_thinking|>",
            "<|content_invoke_tool_json|>",
            "<|content_image|>",
            "<|unused_200054|>",
        ] {
            assert!(
                !tags.framing.iter().any(|t| t == forbidden),
                "{forbidden} leaked into framing: {:?}",
                tags.framing
            );
        }
        assert!(tags.framing.iter().any(|t| t == "<|message_model|>"));
        assert!(tags.framing.iter().any(|t| t == "<|content_text|>"));
    }

    #[test]
    fn gemma4_channel_thought_tags_are_detected_and_not_framing() {
        let template = r#"
{%- set thinking_text = message.get('reasoning') or message.get('reasoning_content') -%}
{%- if thinking_text and loop.index0 > ns_turn.last_user_idx and message.get('tool_calls') -%}
    {{- '<|channel>thought\n' + thinking_text + '\n<channel|>' -}}
{%- endif -%}
{{- '<|turn>' + message['role'] + '\n' + message['content'] + '<turn|>\n' -}}
"#;
        let tags = display_tags(template);
        assert_eq!(tags.thinking_open.as_deref(), Some("<|channel>thought"));
        assert_eq!(tags.thinking_close.as_deref(), Some("<channel|>"));
        assert!(
            !tags.framing.iter().any(|t| t == "<|channel>thought"),
            "{tags:?}"
        );
        assert!(!tags.framing.iter().any(|t| t == "<channel|>"), "{tags:?}");
    }

    #[test]
    fn granite_and_lfm3_think_tags_are_never_in_framing() {
        let granite = r#"
{%- set content = "<think>\n" ~ message.reasoning_content ~ "\n</think>\n" ~ (message.content | default('', true)) %}
{{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>\n' }}
"#;
        let g_tags = display_tags(granite);
        assert_eq!(g_tags.thinking_open.as_deref(), Some("<think>"));
        assert_eq!(g_tags.thinking_close.as_deref(), Some("</think>"));
        assert!(!g_tags.framing.iter().any(|t| t == "<think>"), "{g_tags:?}");
        assert!(
            !g_tags.framing.iter().any(|t| t == "</think>"),
            "{g_tags:?}"
        );
        assert!(g_tags.framing.iter().any(|t| t == "<|im_start|>"));
        assert!(g_tags.framing.iter().any(|t| t == "<|im_end|>"));

        let lfm3 = r#"
{{- "<|im_start|>" + message.role + "\n" -}}
{{- "<think>" + (thinking or "") + "</think>" -}}
{{- '<|im_start|>' + message.role + '\n<think>\n' + reasoning_content + '\n</think>\n\n' + content }}
"#;
        let l_tags = display_tags(lfm3);
        assert_eq!(l_tags.thinking_open.as_deref(), Some("<think>"));
        assert_eq!(l_tags.thinking_close.as_deref(), Some("</think>"));
        assert!(!l_tags.framing.iter().any(|t| t == "<think>"), "{l_tags:?}");
        assert!(
            !l_tags.framing.iter().any(|t| t == "</think>"),
            "{l_tags:?}"
        );
    }

    #[test]
    fn jinja_comment_apostrophe_does_not_desync_framing_quotes() {
        let template = r#"
{# Assistant message doesn't have tool calls. #}
{{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>\n' }}
"#;
        let tags = display_tags(template);
        assert!(
            tags.framing.iter().any(|t| t == "<|im_start|>"),
            "missing <|im_start|>: {tags:?}"
        );
        assert!(
            tags.framing.iter().any(|t| t == "<|im_end|>"),
            "missing <|im_end|>: {tags:?}"
        );
    }

    #[test]
    fn tool_response_check_lines_do_not_leak_into_framing() {
        let template = r#"
{%- if ns.multi_step_tool and message.role == "user" and message.content is string and not(message.content.startswith('<tool_response>') and message.content.endswith('</tool_response>')) %}
    {%- set ns.multi_step_tool = false %}
{%- endif %}
{{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>\n' }}
"#;
        let tags = display_tags(template);
        assert!(
            !tags.framing.iter().any(|t| t == "<tool_response>"),
            "<tool_response> leaked into framing: {tags:?}"
        );
        assert!(
            !tags.framing.iter().any(|t| t == "</tool_response>"),
            "</tool_response> leaked into framing: {tags:?}"
        );
        assert!(tags.framing.iter().any(|t| t == "<|im_start|>"));
        assert!(tags.framing.iter().any(|t| t == "<|im_end|>"));
    }

    #[test]
    fn multibyte_utf8_outside_quotes_and_in_comments_does_not_panic() {
        assert_eq!(display_tags("café"), DisplayTags::default());
        let template = r#"
café — prefix
{# comment with café — doesn't break #}
{{- '<|im_start|>' + message.role + '\n' + "\é" + message.content + '<|im_end|>\n' }}
"#;
        let tags = display_tags(template);
        assert!(tags.framing.iter().any(|t| t == "<|im_start|>"), "{tags:?}");
        assert!(tags.framing.iter().any(|t| t == "<|im_end|>"), "{tags:?}");
    }

    #[test]
    fn glimmer_self_and_user_channels_split_and_strip_cleanly() {
        let tpl = concat!(
            "{%- if reasoning -%}",
            "{{- '<|start|>assistant to=self<|message|>' ~ reasoning ~ '<|eom|>' -}}",
            "{%- endif -%}",
            "{{- '<|start|>assistant to=user<|message|>' ~ body ~ '<|eot|>' -}}",
            "{%- if add_generation_prompt -%}{{- '<|start|>assistant' -}}{%- endif -%}"
        );
        let tags = display_tags(tpl);
        assert_eq!(tags.thinking_open.as_deref(), Some(" to=self<|message|>"));
        assert_eq!(tags.thinking_close.as_deref(), Some("<|eom|>"));

        let mut splitter = mantle_decoding::reasoning::Splitter::with_tags(
            mantle_decoding::reasoning::ThinkTags::new(
                tags.thinking_open.unwrap(),
                tags.thinking_close.unwrap(),
            ),
        );
        let stream = " to=self<|message|>plan step 1<|eom|><|start|>assistant to=user<|message|>Hello world!<|eot|>";
        let mut content = String::new();
        for delta in splitter.push(stream).into_iter().chain(splitter.flush()) {
            if delta.kind == mantle_decoding::reasoning::DeltaKind::Content {
                content.push_str(&delta.text);
            }
        }
        // The CLI strips framing tokens while streaming; the template only has
        // to name every token that frames the visible answer.
        let mut framing = tags.framing.clone();
        framing.sort_by_key(|f| std::cmp::Reverse(f.len()));
        for token in &framing {
            content = content.replace(token.as_str(), "");
        }
        assert_eq!(splitter.result().reasoning, "plan step 1");
        assert_eq!(content, "Hello world!");
    }
}
