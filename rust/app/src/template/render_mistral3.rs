//! Mistral 3 renderer (`render_mistral3.go`).

use std::time::{SystemTime, UNIX_EPOCH};

use crate::template::error::{Mistral3Error, RenderError};
use crate::template::render::RenderResult;
use crate::template::types::{Message, RenderOptions};
use crate::template::value::{Value, go_json_string, go_sprint_opt};

pub(crate) fn render_mistral3(opts: &RenderOptions<'_>) -> RenderResult {
    let mut b = String::new();

    if !opts.add_bos && !opts.bos_token.is_empty() {
        b.push_str(opts.bos_token);
    }

    let today = opts
        .today
        .map(str::to_string)
        .unwrap_or_else(current_utc_date);
    let default_system = format!("You are a helpful AI assistant. Current date: {today}");

    let mut loop_messages: &[Message] = opts.messages;
    if opts.messages.first().is_some_and(|m| m.role == "system") {
        b.push_str("[SYSTEM_PROMPT]");
        write_mistral_system_content(&mut b, opts.messages[0].content.as_ref())
            .map_err(RenderError::Mistral3)?;
        b.push_str("[/SYSTEM_PROMPT]");
        loop_messages = &opts.messages[1..];
    } else {
        b.push_str("[SYSTEM_PROMPT]");
        b.push_str(&default_system);
        b.push_str("[/SYSTEM_PROMPT]");
    }

    if !opts.tools.is_empty() {
        let tools = Value::Array(opts.tools.to_vec());
        b.push_str("[AVAILABLE_TOOLS]");
        b.push_str(
            &go_json_string(&tools)
                .map_err(|e| RenderError::Mistral3(Mistral3Error::ToolsToJson(e)))?,
        );
        b.push_str("[/AVAILABLE_TOOLS]");
    }

    validate_mistral_alternation(loop_messages).map_err(RenderError::Mistral3)?;

    for msg in loop_messages {
        match msg.role.as_str() {
            "user" => {
                write_mistral_user(&mut b, msg.content.as_ref()).map_err(RenderError::Mistral3)?;
            }
            "assistant" => {
                write_mistral_assistant(&mut b, msg, opts.eos_token)
                    .map_err(RenderError::Mistral3)?;
            }
            "tool" => {
                b.push_str("[TOOL_RESULTS]");
                b.push_str(&go_sprint_opt(msg.content.as_ref()));
                b.push_str("[/TOOL_RESULTS]");
            }
            other => {
                return Err(RenderError::Mistral3(Mistral3Error::UnsupportedRole(
                    other.to_string(),
                )));
            }
        }
    }

    Ok((b, true))
}

fn write_mistral_system_content(
    b: &mut String,
    content: Option<&Value>,
) -> Result<(), Mistral3Error> {
    match content {
        Some(Value::String(s)) => {
            b.push_str(s);
            Ok(())
        }
        Some(Value::Array(items)) => {
            for item in items {
                let Some(map) = item.as_object() else {
                    return Err(Mistral3Error::InvalidSystemBlock);
                };
                if map.get("type").and_then(Value::as_str) != Some("text") {
                    return Err(Mistral3Error::OnlyTextBlocksSupportedInSystem);
                }
                if let Some(Value::String(txt)) = map.get("text") {
                    b.push_str(txt);
                }
            }
            Ok(())
        }
        _ => Err(Mistral3Error::InvalidSystemContent),
    }
}

fn validate_mistral_alternation(msgs: &[Message]) -> Result<(), Mistral3Error> {
    let mut index = 0usize;
    for msg in msgs {
        if msg.role == "user" || (msg.role == "assistant" && msg.tool_calls.is_empty()) {
            let expected_user = index.is_multiple_of(2);
            if (msg.role == "user") != expected_user {
                return Err(Mistral3Error::MustAlternate);
            }
            index += 1;
        }
    }
    Ok(())
}

fn write_mistral_user(b: &mut String, content: Option<&Value>) -> Result<(), Mistral3Error> {
    match content {
        Some(Value::String(s)) => {
            b.push_str("[INST]");
            b.push_str(s);
            b.push_str("[/INST]");
            Ok(())
        }
        Some(Value::Array(items)) => {
            b.push_str("[INST]");
            let mut blocks: Vec<&Value> = items.iter().collect();
            if blocks.len() == 2 {
                // Go sorts the two blocks by `type` in place before writing
                // them; an image block therefore precedes a text block.
                blocks.sort_by(|a, b| block_type(a).cmp(block_type(b)));
            }
            for item in blocks {
                let Some(map) = item.as_object() else {
                    return Err(Mistral3Error::InvalidUserBlock);
                };
                match map.get("type").and_then(Value::as_str) {
                    Some("text") => {
                        if let Some(Value::String(txt)) = map.get("text") {
                            b.push_str(txt);
                        }
                    }
                    Some("image") | Some("image_url") => b.push_str("[IMG]"),
                    other => {
                        return Err(Mistral3Error::UnsupportedUserBlockType(
                            other.unwrap_or("").to_string(),
                        ));
                    }
                }
            }
            b.push_str("[/INST]");
            Ok(())
        }
        _ => Err(Mistral3Error::InvalidUserContent),
    }
}

fn block_type(value: &Value) -> &str {
    value.get("type").and_then(Value::as_str).unwrap_or("")
}

fn write_mistral_assistant(
    b: &mut String,
    msg: &Message,
    eos_token: &str,
) -> Result<(), Mistral3Error> {
    let content = msg.content.as_ref();
    let empty_content = match content {
        None | Some(Value::Null) => true,
        Some(Value::String(s)) => s.is_empty(),
        Some(Value::Array(items)) => items.is_empty(),
        _ => false,
    };
    if empty_content && msg.tool_calls.is_empty() {
        return Err(Mistral3Error::AssistantMustHaveContentOrToolCalls);
    }

    match content {
        Some(Value::String(s)) => b.push_str(s),
        Some(Value::Array(items)) => {
            for item in items {
                let Some(map) = item.as_object() else {
                    return Err(Mistral3Error::InvalidAssistantBlock);
                };
                if map.get("type").and_then(Value::as_str) != Some("text") {
                    return Err(Mistral3Error::OnlyTextBlocksSupportedInAssistant);
                }
                if let Some(Value::String(txt)) = map.get("text") {
                    b.push_str(txt);
                }
            }
        }
        _ => {}
    }

    for call in &msg.tool_calls {
        let arg_str = match call.function.arguments.as_ref() {
            Some(Value::String(s)) if s.is_empty() => "{}".to_string(),
            Some(Value::String(s)) => s.clone(),
            Some(other) => go_json_string(other).map_err(Mistral3Error::ToolArgsToJson)?,
            None => "null".to_string(),
        };
        b.push_str("[TOOL_CALLS]");
        b.push_str(&call.function.name);
        b.push_str("[ARGS]");
        b.push_str(&arg_str);
    }

    if !eos_token.is_empty() {
        b.push_str(eos_token);
    }
    Ok(())
}

/// Current date in UTC as `YYYY-MM-DD`.
///
/// Go uses the process's local time here. Reading the local timezone without a
/// dependency is not portable, so the fallback is UTC; callers that need Go's
/// exact value pass [`RenderOptions::today`].
fn current_utc_date() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let days = (secs / 86_400) as i64;
    let (year, month, day) = civil_from_days(days);
    format!("{year:04}-{month:02}-{day:02}")
}

/// Howard Hinnant's `civil_from_days` (days since 1970-01-01).
fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if month <= 2 { year + 1 } else { year };
    (year, month, day)
}
