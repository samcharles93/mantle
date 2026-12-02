//! How a model frames a message, read from its own template.
//!
//! A family that wraps content in its own tokens (`<|message_model|>`,
//! `<|content_thinking|>`, `<|end_message|>`) needs two things a plain `<think>`
//! splitter cannot give: which token opens its reasoning block, and which tokens
//! are structure rather than text. Both are written in the template, next to the
//! field they wrap, so they are read from there rather than listed per model.
//!
//! Nothing here decides behaviour: it decides what is displayed. Execution never
//! consults it.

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

/// Reads the framing tokens and the reasoning block from a template source.
///
/// A framing token is any quoted `<...>` literal of plausible token length: these
/// formats spell every control token that way, and prose never puts a quoted
/// angle-bracket run in a template.
pub fn display_tags(template: &str) -> DisplayTags {
    let literals = quoted_angle_tokens(template);
    if literals.is_empty() {
        return DisplayTags::default();
    }
    // The block is the pair of literals that wrap the reasoning field on the
    // same line. Anchoring on the field's first mention is not enough: a template
    // tests `is defined` on it before it wraps it, and the literal before that
    // guard belongs to an earlier message.
    let (thinking_open, thinking_close) = reasoning_block(template, &literals);
    // Only the markers that wrap a message: a template also mentions tokens for
    // features it may never use (tools, images), and stripping those from an
    // answer would eat text that legitimately talks about them.
    let wrapping = wrapping_lines(template);
    let mut framing: Vec<String> = Vec::new();
    for (position, token, _) in literals {
        if Some(&token) == thinking_open.as_ref()
            || framing.contains(&token)
            || !wrapping
                .iter()
                .any(|(start, end)| position >= *start && position < *end)
        {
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

/// Byte ranges of the lines that wrap a message field.
fn wrapping_lines(template: &str) -> Vec<(usize, usize)> {
    let mut ranges = Vec::new();
    let mut start = 0usize;
    for line in template.split_inclusive('\n') {
        let end = start + line.len();
        let wraps = [
            "message.content",
            "message.role",
            "reasoning_content",
            "message",
        ]
        .iter()
        .any(|field| line.contains(field));
        if wraps {
            ranges.push((start, end));
        }
        start = end;
    }
    ranges
}

/// The literals that wrap a message's reasoning, when the template wraps it.
fn reasoning_block(
    template: &str,
    literals: &[(usize, String, ())],
) -> (Option<String>, Option<String>) {
    let mut line_start = 0usize;
    for (index, line) in template.split_inclusive('\n').enumerate() {
        let line_end = line_start + line.len();
        if line.contains("reasoning_content") || line.contains("reasoning_text") {
            let on_line: Vec<&(usize, String, ())> = literals
                .iter()
                .filter(|(pos, _, _)| *pos >= line_start && *pos < line_end)
                .collect();
            if on_line.len() >= 2 {
                let open = on_line.first().map(|(_, token, _)| token.clone());
                let close = on_line.last().map(|(_, token, _)| token.clone());
                if open != close {
                    return (open, close);
                }
            }
        }
        let _ = index;
        line_start = line_end;
    }
    (None, None)
}

/// Every quoted `<...>` token in the source, with its position.
///
/// One literal often carries several tokens back to back
/// (`"<|message_system|><|content_text|>Thinking effort level: "`), so each
/// literal is split into the run of tokens at its start. Duplicates keep their
/// first position.
fn quoted_angle_tokens(template: &str) -> Vec<(usize, String, ())> {
    // Every occurrence keeps its position: the block's closing token usually
    // appears earlier in the template too, and only the one after the reasoning
    // field closes the block.
    let mut out: Vec<(usize, String, ())> = Vec::new();
    let mut push = |position: usize, token: String| out.push((position, token, ()));
    let bytes = template.as_bytes();
    let mut index = 0usize;
    while index < bytes.len() {
        if bytes[index] != b'"' {
            index += 1;
            continue;
        }
        let start = index + 1;
        let Some(end) = template[start..].find('"').map(|at| start + at) else {
            break;
        };
        let mut rest = &template[start..end];
        while rest.starts_with('<') {
            let Some(close) = rest.find('>') else { break };
            let token = &rest[..=close];
            let plausible = token.len() <= 40 && !token.contains(' ') && token.len() > 2;
            if !plausible {
                break;
            }
            push(index, token.to_string());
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
}
