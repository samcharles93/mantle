//! Qwen3 renderer (`render_qwen3.go`).

use crate::template::error::{Qwen3Error, RenderError};
use crate::template::render::{RenderResult, write_disabled_thinking};
use crate::template::types::{Message, RenderOptions};
use crate::template::value::{Value, go_json_string};

/// Go's `m[key] != nil`: the key exists and its value is not JSON null.
fn non_null<'a>(
    map: &'a std::collections::BTreeMap<String, Value>,
    key: &str,
) -> Option<&'a Value> {
    map.get(key).filter(|v| !v.is_null())
}

const QWEN3_TOOLS_PREAMBLE: &str = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>";
const QWEN3_TOOLS_EPILOGUE: &str = "\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n";

pub(crate) fn render_qwen3(opts: &RenderOptions<'_>) -> RenderResult {
    let mut b = String::new();

    let mut msgs: &[Message] = opts.messages;
    if !opts.tools.is_empty() {
        b.push_str("<|im_start|>system\n");
        if msgs.first().is_some_and(|m| m.role == "system") {
            write_qwen_system_content(&mut b, msgs[0].content.as_ref())
                .map_err(RenderError::Qwen3)?;
            b.push_str("\n\n");
            msgs = &msgs[1..];
        }
        b.push_str(QWEN3_TOOLS_PREAMBLE);
        for tool in opts.tools {
            b.push('\n');
            b.push_str(
                &go_json_string(tool).map_err(|e| RenderError::Qwen3(Qwen3Error::ToolToJson(e)))?,
            );
        }
        b.push_str(QWEN3_TOOLS_EPILOGUE);
    } else if msgs.first().is_some_and(|m| m.role == "system") {
        b.push_str("<|im_start|>system\n");
        write_qwen_system_content(&mut b, msgs[0].content.as_ref()).map_err(RenderError::Qwen3)?;
        b.push_str("<|im_end|>\n");
        msgs = &msgs[1..];
    }

    // The Go renderer counts image and video blocks but never reads the
    // counters. They are kept as no-ops to keep the port line-for-line.
    let mut image_count = 0usize;
    let mut video_count = 0usize;

    for (i, msg) in msgs.iter().enumerate() {
        match msg.role.as_str() {
            "user" => {
                b.push_str("<|im_start|>user\n");
                write_qwen_user_content(
                    &mut b,
                    msg.content.as_ref(),
                    &mut image_count,
                    &mut video_count,
                )
                .map_err(RenderError::Qwen3)?;
                b.push_str("<|im_end|>\n");
            }
            "assistant" => {
                b.push_str("<|im_start|>assistant\n");
                write_qwen_assistant_content(&mut b, msg.content.as_ref())
                    .map_err(RenderError::Qwen3)?;
                if !msg.tool_calls.is_empty() {
                    for (j, call) in msg.tool_calls.iter().enumerate() {
                        if (j == 0 && msg.content.is_some()) || j > 0 {
                            b.push('\n');
                        }
                        let fn_ = &call.function;
                        b.push_str("<tool_call>\n{\"name\": \"");
                        b.push_str(&fn_.name);
                        b.push_str("\", \"arguments\": ");
                        match fn_.arguments.as_ref() {
                            Some(Value::String(s)) => b.push_str(s),
                            Some(arguments) => {
                                b.push_str(&go_json_string(arguments).map_err(|e| {
                                    RenderError::Qwen3(Qwen3Error::ToolArgumentsToJson(e))
                                })?)
                            }
                            None => b.push_str(&go_json_string(&Value::Null).map_err(|e| {
                                RenderError::Qwen3(Qwen3Error::ToolArgumentsToJson(e))
                            })?),
                        }
                        b.push_str("}\n</tool_call>");
                    }
                }
                b.push_str("<|im_end|>\n");
            }
            "tool" => {
                let prev_role = if i > 0 { msgs[i - 1].role.as_str() } else { "" };
                if i == 0 || prev_role != "tool" {
                    b.push_str("<|im_start|>user");
                }
                b.push_str("\n<tool_response>\n");
                write_qwen_tool_content(
                    &mut b,
                    msg.content.as_ref(),
                    &mut image_count,
                    &mut video_count,
                )
                .map_err(RenderError::Qwen3)?;
                b.push_str("\n</tool_response>");
                let next_role = msgs.get(i + 1).map(|m| m.role.as_str()).unwrap_or("");
                if i == msgs.len() - 1 || next_role != "tool" {
                    b.push_str("<|im_end|>\n");
                }
            }
            _ => {}
        }
    }

    if opts.add_generation_prompt {
        b.push_str("<|im_start|>assistant\n");
        write_disabled_thinking(&mut b, opts);
    }
    Ok((b, true))
}

fn write_qwen_system_content(b: &mut String, content: Option<&Value>) -> Result<(), Qwen3Error> {
    match content {
        Some(Value::String(s)) => {
            b.push_str(s);
            Ok(())
        }
        Some(Value::Array(items)) => {
            for item in items {
                let Some(map) = item.as_object() else {
                    continue;
                };
                if let Some(Value::String(txt)) = map.get("text") {
                    b.push_str(txt);
                }
            }
            Ok(())
        }
        _ => Err(Qwen3Error::InvalidSystemContent),
    }
}

fn write_qwen_user_content(
    b: &mut String,
    content: Option<&Value>,
    image_count: &mut usize,
    video_count: &mut usize,
) -> Result<(), Qwen3Error> {
    write_qwen_media_content(b, content, image_count, video_count)
        .map_err(|InvalidContent| Qwen3Error::InvalidUserContent)
}

fn write_qwen_tool_content(
    b: &mut String,
    content: Option<&Value>,
    image_count: &mut usize,
    video_count: &mut usize,
) -> Result<(), Qwen3Error> {
    write_qwen_media_content(b, content, image_count, video_count)
        .map_err(|InvalidContent| Qwen3Error::InvalidToolContent)
}

/// The content shape was neither a string nor a block array.
struct InvalidContent;

/// Shared body of the user and tool content writers; they differ only in the
/// error they return.
fn write_qwen_media_content(
    b: &mut String,
    content: Option<&Value>,
    image_count: &mut usize,
    video_count: &mut usize,
) -> Result<(), InvalidContent> {
    match content {
        Some(Value::String(s)) => {
            b.push_str(s);
            Ok(())
        }
        Some(Value::Array(items)) => {
            for item in items {
                let Some(map) = item.as_object() else {
                    continue;
                };
                let block_type = map.get("type").and_then(Value::as_str).unwrap_or("");
                if block_type == "image"
                    || non_null(map, "image").is_some()
                    || non_null(map, "image_url").is_some()
                {
                    *image_count += 1;
                    b.push_str("<|vision_start|><|image_pad|><|vision_end|>\n");
                    continue;
                }
                if block_type == "video" || non_null(map, "video").is_some() {
                    *video_count += 1;
                    b.push_str("<|vision_start|><|video_pad|><|vision_end|>\n");
                    continue;
                }
                if let Some(Value::String(txt)) = map.get("text") {
                    b.push_str(txt);
                }
            }
            Ok(())
        }
        _ => Err(InvalidContent),
    }
}

fn write_qwen_assistant_content(b: &mut String, content: Option<&Value>) -> Result<(), Qwen3Error> {
    match content {
        None | Some(Value::Null) => Ok(()),
        Some(Value::String(s)) => {
            b.push_str(s);
            Ok(())
        }
        Some(Value::Array(items)) => {
            for item in items {
                let Some(map) = item.as_object() else {
                    continue;
                };
                if let Some(Value::String(txt)) = map.get("text") {
                    b.push_str(txt);
                }
            }
            Ok(())
        }
        _ => Err(Qwen3Error::InvalidAssistantContent),
    }
}
