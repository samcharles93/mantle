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
    // The reasoning tag is the literal concatenated with `reasoning_content`;
    // the one after it on the same expression closes the block.
    let (thinking_open, thinking_close) = match reasoning_marker(template) {
        Some(at) => {
            let before = literals
                .iter()
                .filter(|(pos, _, _)| *pos < at)
                .max_by_key(|(pos, _, _)| *pos)
                .map(|(_, token, _)| token.clone());
            let after = literals
                .iter()
                .filter(|(pos, _, _)| *pos > at)
                .min_by_key(|(pos, _, _)| *pos)
                .map(|(_, token, _)| token.clone());
            (before, after)
        }
        None => (None, None),
    };
    let mut framing: Vec<String> = Vec::new();
    for (_, token, _) in literals {
        if Some(&token) == thinking_open.as_ref() || framing.contains(&token) {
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

/// Position of the template's own reference to a message's reasoning.
fn reasoning_marker(template: &str) -> Option<usize> {
    template
        .find("reasoning_content")
        .or_else(|| template.find("reasoning_text"))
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
    fn a_chatml_template_keeps_think_out_of_the_framing() {
        // `<think>` is a literal but not a `<|…|>` marker; the ChatML default
        // handles it, and nothing is stripped from the answer.
        let tags = display_tags(r#"{% if enable_thinking %}<think>{% endif %}"#);
        assert!(tags.framing.is_empty(), "{:?}", tags.framing);
        assert_eq!(tags.thinking_open, None);
    }
}
