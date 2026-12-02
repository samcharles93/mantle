//! ChatML renderer (`render_chatml.go`).

use crate::template::error::{ChatMlError, RenderError};
use crate::template::render::RenderResult;
use crate::template::render::write_disabled_thinking;
use crate::template::types::{Message, RenderOptions};
use crate::template::value::{Value, go_json_string};

const THINK_CLOSE: &str = "</think>";

pub(crate) fn render_chatml(opts: &RenderOptions<'_>) -> RenderResult {
    let mut b = String::new();

    if !opts.add_bos && !opts.bos_token.is_empty() {
        b.push_str(opts.bos_token);
    }

    let mut msgs: &[Message] = opts.messages;
    let mut system_prompt = String::new();
    if let Some(first) = msgs.first()
        && first.role.eq_ignore_ascii_case("system")
    {
        system_prompt = match first.content.as_ref() {
            Some(Value::String(s)) => s.clone(),
            other => json_string(other)
                .map_err(|e| RenderError::ChatMl(ChatMlError::SystemContentToJson(e)))?,
        };
        msgs = &msgs[1..];
    }

    if !opts.tools.is_empty() {
        let mut tool_parts = Vec::with_capacity(opts.tools.len());
        for tool in opts.tools {
            match tool {
                Value::String(s) => tool_parts.push(s.clone()),
                other => tool_parts.push(
                    go_json_string(other)
                        .map_err(|e| RenderError::ChatMl(ChatMlError::ToolToJson(e)))?,
                ),
            }
        }
        let tool_list = format!("List of tools: [{}]", tool_parts.join(", "));
        if system_prompt.is_empty() {
            system_prompt = tool_list;
        } else {
            system_prompt.push('\n');
            system_prompt.push_str(&tool_list);
        }
    }

    if !system_prompt.is_empty() {
        b.push_str("<|im_start|>system\n");
        b.push_str(&system_prompt);
        b.push_str("<|im_end|>\n");
    }

    let last_assistant = msgs
        .iter()
        .rposition(|m| m.role == "assistant")
        .map(|i| i as isize)
        .unwrap_or(-1);

    for (i, m) in msgs.iter().enumerate() {
        b.push_str("<|im_start|>");
        b.push_str(&m.role);
        b.push('\n');

        let mut text = String::new();
        match m.content.as_ref() {
            Some(Value::String(s)) => text.push_str(s),
            Some(Value::Array(items)) => {
                // Multimodal content blocks: image/video placeholders become
                // the LFM3-VL markers; text blocks inline; anything else is
                // tojson'd.
                for item in items {
                    let Some(block) = item.as_object() else {
                        text.push_str(&json_string(Some(item)).map_err(|e| {
                            RenderError::ChatMl(ChatMlError::ContentBlockToJson(e))
                        })?);
                        continue;
                    };
                    match block.get("type").and_then(Value::as_str) {
                        Some("image") => text.push_str("<|vision_start|><|image|><|vision_end|>"),
                        Some("video") => text.push_str("<|vision_start|><|video|><|vision_end|>"),
                        // LFM3-Omni chat_template.jinja renders audio content
                        // as this marker; the engine expands the placeholder
                        // into one <|audio|> per audio token.
                        Some("audio") | Some("audio_url") | Some("input_audio") => {
                            text.push_str("<|vision_start|><|audio|><|vision_end|>");
                        }
                        Some("text") => {
                            if let Some(Value::String(t)) = block.get("text") {
                                text.push_str(t);
                            }
                        }
                        _ => {
                            text.push_str(&go_json_string(item).map_err(|e| {
                                RenderError::ChatMl(ChatMlError::ContentBlockToJson(e))
                            })?);
                        }
                    }
                }
            }
            other => {
                text.push_str(
                    &json_string(other)
                        .map_err(|e| RenderError::ChatMl(ChatMlError::ContentToJson(e)))?,
                );
            }
        }

        if m.role == "assistant"
            && i as isize != last_assistant
            && let Some(cut) = text.rfind(THINK_CLOSE)
        {
            text = text[cut + THINK_CLOSE.len()..].trim().to_string();
        }
        b.push_str(&text);
        b.push_str("<|im_end|>\n");
    }

    if opts.add_generation_prompt {
        b.push_str("<|im_start|>assistant\n");
        if opts.template.contains("enable_thinking") {
            // Templates with an enable_thinking switch emit the think open tag
            // (or the empty block) right after the assistant header.
            if opts.disable_thinking {
                b.push_str("<think></think>");
            } else {
                b.push_str("<think>");
            }
        } else {
            write_disabled_thinking(&mut b, opts);
        }
    }
    Ok((b, true))
}

/// `jsonString` on an optional value: Go marshals a nil `any` as `null`.
fn json_string(value: Option<&Value>) -> Result<String, crate::template::value::JsonError> {
    match value {
        Some(value) => go_json_string(value),
        None => Ok("null".to_string()),
    }
}
