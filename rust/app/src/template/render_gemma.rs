//! Gemma 3 and Gemma 4 renderers plus the shared Gemma function-call
//! formatter (`render_function_gemma.go`, `render_gemma4.go`).

use std::collections::BTreeMap;

use crate::template::error::{GemmaError, RenderError};
use crate::template::render::RenderResult;
use crate::template::types::{Message, RenderOptions};
use crate::template::value::{Value, go_sprint};

pub(crate) fn render_gemma3(opts: &RenderOptions<'_>) -> RenderResult {
    let mut b = String::new();

    if !opts.add_bos && !opts.bos_token.is_empty() {
        b.push_str(opts.bos_token);
    }

    let mut loop_messages: &[Message] = opts.messages;
    let first_is_system = opts
        .messages
        .first()
        .is_some_and(|m| is_role(&m.role, &["system", "developer"]));

    if !opts.tools.is_empty() || first_is_system {
        b.push_str("<start_of_turn>developer\n");
        if first_is_system {
            write_gemma_system_content(&mut b, opts.messages[0].content.as_ref())
                .map_err(RenderError::Gemma)?;
            loop_messages = &opts.messages[1..];
        }
        if !opts.tools.is_empty() {
            for tool in opts.tools {
                let decl = format_function_declaration(tool).map_err(RenderError::Gemma)?;
                b.push_str("<start_function_declaration>");
                b.push_str(decl.trim());
                b.push_str("<end_function_declaration>");
            }
        }
        b.push_str("<end_of_turn>\n");
    }

    let mut prev_type = "";
    for msg in loop_messages {
        let role = if msg.role == "assistant" {
            "model"
        } else {
            msg.role.as_str()
        };
        if role != "tool" {
            if prev_type != "tool_response" {
                b.push_str("<start_of_turn>");
                b.push_str(role);
                b.push('\n');
            }
            prev_type = "";

            if let Some(content) = msg.content.as_ref().filter(|v| !v.is_null()) {
                write_gemma_message_content(&mut b, Some(content)).map_err(RenderError::Gemma)?;
                prev_type = "content";
            }

            if !msg.tool_calls.is_empty() {
                for (j, call) in msg.tool_calls.iter().enumerate() {
                    let fn_ = &call.function;
                    b.push_str("<start_function_call>call:");
                    b.push_str(&fn_.name);
                    b.push('{');
                    if let Some(arguments) = fn_.arguments.as_ref().filter(|v| !v.is_null()) {
                        match arguments {
                            Value::Object(map) => {
                                b.push_str(
                                    &format_argument_map(map, false).map_err(RenderError::Gemma)?,
                                );
                            }
                            Value::String(s) => b.push_str(s),
                            other => {
                                b.push_str(
                                    &format_argument(Some(other), false)
                                        .map_err(RenderError::Gemma)?,
                                );
                            }
                        }
                    }
                    b.push_str("}<end_function_call>");
                    if j == msg.tool_calls.len() - 1 {
                        b.push_str("<start_function_response>");
                    }
                }
                prev_type = "tool_call";
            }
        } else {
            write_gemma_tool_response(&mut b, msg).map_err(RenderError::Gemma)?;
            prev_type = "tool_response";
        }

        if prev_type != "tool_call" && prev_type != "tool_response" {
            b.push_str("<end_of_turn>\n");
        }
    }

    if opts.add_generation_prompt && prev_type != "tool_response" {
        b.push_str("<start_of_turn>model\n");
    }

    Ok((b, true))
}

pub(crate) fn render_gemma4(opts: &RenderOptions<'_>) -> RenderResult {
    let mut b = String::new();

    if !opts.add_bos && !opts.bos_token.is_empty() {
        b.push_str(opts.bos_token);
    }

    let mut loop_messages: &[Message] = opts.messages;
    let first_is_system = opts
        .messages
        .first()
        .is_some_and(|m| is_role(&m.role, &["system", "developer"]));

    if !opts.tools.is_empty() || first_is_system {
        b.push_str("<|turn>system\n");
        if first_is_system {
            write_gemma_system_content(&mut b, opts.messages[0].content.as_ref())
                .map_err(RenderError::Gemma)?;
            loop_messages = &opts.messages[1..];
        }
        if !opts.tools.is_empty() {
            for tool in opts.tools {
                let decl = format_function_declaration(tool).map_err(RenderError::Gemma)?;
                b.push_str("<|tool>");
                b.push_str(decl.trim());
                b.push_str("<tool|>");
            }
        }
        b.push_str("\n<turn|>\n");
    }

    for msg in loop_messages {
        let role = if msg.role == "assistant" {
            "model"
        } else {
            msg.role.as_str()
        };
        if role == "tool" {
            b.push_str("<|turn>user\n");
            write_gemma4_tool_response(&mut b, msg).map_err(RenderError::Gemma)?;
            b.push_str("\n<turn|>\n");
            continue;
        }

        b.push_str("<|turn>");
        b.push_str(role);
        b.push('\n');
        if let Some(content) = msg.content.as_ref().filter(|v| !v.is_null()) {
            write_gemma_message_content(&mut b, Some(content)).map_err(RenderError::Gemma)?;
        }
        for call in &msg.tool_calls {
            let fn_ = &call.function;
            b.push_str("<|tool_call>call:");
            b.push_str(&fn_.name);
            b.push('{');
            if let Some(arguments) = fn_.arguments.as_ref().filter(|v| !v.is_null()) {
                match arguments {
                    Value::Object(map) => {
                        b.push_str(&format_argument_map(map, false).map_err(RenderError::Gemma)?);
                    }
                    Value::String(s) => b.push_str(s),
                    other => {
                        b.push_str(
                            &format_argument(Some(other), false).map_err(RenderError::Gemma)?,
                        );
                    }
                }
            }
            b.push_str("}<tool_call|>");
        }
        b.push_str("\n<turn|>\n");
    }

    if opts.add_generation_prompt {
        b.push_str("<|turn>model\n");
    }
    Ok((b, true))
}

fn is_role(role: &str, roles: &[&str]) -> bool {
    roles.contains(&role)
}

fn write_gemma_system_content(b: &mut String, content: Option<&Value>) -> Result<(), GemmaError> {
    match content {
        Some(Value::String(s)) => {
            b.push_str(s.trim());
            Ok(())
        }
        Some(Value::Array(items)) => {
            for item in items {
                let Some(map) = item.as_object() else {
                    continue;
                };
                if map.get("type").and_then(Value::as_str) != Some("text") {
                    continue;
                }
                let txt = map.get("text").and_then(Value::as_str).unwrap_or("");
                b.push_str(txt.trim());
            }
            Ok(())
        }
        _ => Err(GemmaError::InvalidSystemContentType),
    }
}

fn write_gemma_message_content(b: &mut String, content: Option<&Value>) -> Result<(), GemmaError> {
    match content {
        Some(Value::String(s)) => {
            b.push_str(s.trim());
            Ok(())
        }
        Some(Value::Array(items)) => {
            for item in items {
                let Some(map) = item.as_object() else {
                    return Err(GemmaError::InvalidContentItem);
                };
                match map.get("type").and_then(Value::as_str) {
                    Some("image") => b.push_str("<start_of_image>"),
                    Some("text") => {
                        let txt = map.get("text").and_then(Value::as_str).unwrap_or("");
                        b.push_str(txt.trim());
                    }
                    other => {
                        return Err(GemmaError::UnsupportedContentType(
                            other.unwrap_or("").to_string(),
                        ));
                    }
                }
            }
            Ok(())
        }
        _ => Err(GemmaError::InvalidContentType),
    }
}

fn write_gemma_tool_response(b: &mut String, msg: &Message) -> Result<(), GemmaError> {
    let Some(content) = msg.content.as_ref().filter(|v| !v.is_null()) else {
        return Ok(());
    };

    if let Some(map) = content.as_object() {
        if let Some(name) = map.get("name")
            && let Some(response) = map.get("response").filter(|v| !v.is_null())
        {
            return write_named_response_map(b, Some(name), Some(response));
        }
        if !msg.name.is_empty() {
            return write_named_response_map(
                b,
                Some(&Value::String(msg.name.clone())),
                Some(content),
            );
        }
        return Err(GemmaError::ToolResponseMappingMissingName);
    }

    if let Value::String(s) = content {
        if msg.name.is_empty() {
            return Err(GemmaError::ToolResponseStringMissingName);
        }
        b.push_str("<start_function_response>response:");
        b.push_str(msg.name.trim());
        b.push_str("{value:");
        let arg = format_argument(Some(&Value::String(s.clone())), false)?;
        b.push_str(&arg);
        b.push_str("}<end_function_response>");
        return Ok(());
    }

    if let Value::Array(items) = content {
        for item in items {
            let Some(map) = item.as_object() else {
                return Err(GemmaError::InvalidToolResponseItem);
            };
            if let Some(name) = map.get("name")
                && let Some(response) = map.get("response").filter(|v| !v.is_null())
            {
                write_named_response_map(b, Some(name), Some(response))?;
                continue;
            }
            if !msg.name.is_empty() {
                write_named_response_map(b, Some(&Value::String(msg.name.clone())), Some(item))?;
                continue;
            }
            return Err(GemmaError::ToolResponseItemMissingName);
        }
        return Ok(());
    }

    Err(GemmaError::InvalidToolResponseContent)
}

fn write_gemma4_tool_response(b: &mut String, msg: &Message) -> Result<(), GemmaError> {
    let Some(content) = msg.content.as_ref().filter(|v| !v.is_null()) else {
        return Ok(());
    };

    let write_response_map =
        |b: &mut String, name: Option<&Value>, response: &Value| -> Result<(), GemmaError> {
            let Some(name_str) = name.and_then(Value::as_str) else {
                return Ok(());
            };
            let Some(resp_map) = response.as_object() else {
                return Ok(());
            };
            b.push_str("<|tool_response>response:");
            b.push_str(name_str.trim());
            b.push('{');
            for (i, (key, value)) in resp_map.iter().enumerate() {
                if i > 0 {
                    b.push(',');
                }
                let arg = format_argument(Some(value), false)?;
                b.push_str(key);
                b.push(':');
                b.push_str(&arg);
            }
            b.push_str("}<tool_response|>");
            Ok(())
        };

    if let Some(map) = content.as_object() {
        if let Some(name) = map.get("name")
            && let Some(response) = map.get("response").filter(|v| !v.is_null())
        {
            return write_response_map(b, Some(name), response);
        }
        if !msg.name.is_empty() {
            return write_response_map(b, Some(&Value::String(msg.name.clone())), content);
        }
        return Ok(());
    }

    if let Value::String(s) = content {
        if !msg.name.is_empty() {
            b.push_str("<|tool_response>response:");
            b.push_str(msg.name.trim());
            b.push_str("{value:");
            let arg = format_argument(Some(&Value::String(s.clone())), false)?;
            b.push_str(&arg);
            b.push_str("}<tool_response|>");
        }
        return Ok(());
    }
    Ok(())
}

fn write_named_response_map(
    b: &mut String,
    name: Option<&Value>,
    response: Option<&Value>,
) -> Result<(), GemmaError> {
    let Some(name_str) = name.and_then(Value::as_str) else {
        return Err(GemmaError::ToolResponseNameMustBeString);
    };
    let Some(resp_map) = response.and_then(Value::as_object) else {
        return Err(GemmaError::ToolResponseMustBeMapping);
    };

    b.push_str("<start_function_response>response:");
    b.push_str(name_str.trim());
    b.push('{');
    for (i, (key, value)) in resp_map.iter().enumerate() {
        if i > 0 {
            b.push(',');
        }
        let arg = format_argument(Some(value), false)?;
        b.push_str(key);
        b.push(':');
        b.push_str(&arg);
    }
    b.push_str("}<end_function_response>");
    Ok(())
}

fn format_function_declaration(tool: &Value) -> Result<String, GemmaError> {
    let Some(tool_map) = tool.as_object() else {
        return Err(GemmaError::ToolMustBeMapping);
    };
    let Some(fn_raw) = tool_map.get("function") else {
        return Err(GemmaError::ToolMissingFunction);
    };
    let Some(fn_) = fn_raw.as_object() else {
        return Err(GemmaError::ToolFunctionMustBeMapping);
    };

    let name = fn_.get("name").and_then(Value::as_str).unwrap_or("");
    let desc = fn_.get("description").and_then(Value::as_str).unwrap_or("");

    let mut b = String::new();
    b.push_str("declaration:");
    b.push_str(name);
    b.push('\n');
    b.push_str("{description:<escape>");
    b.push_str(desc);
    b.push_str("<escape>");

    if let Some(params_raw) = fn_.get("parameters").filter(|v| !v.is_null()) {
        let Some(params) = params_raw.as_object() else {
            return Err(GemmaError::FunctionParametersMustBeMapping);
        };
        b.push_str("\n,parameters:{");
        if let Some(props_raw) = params.get("properties").filter(|v| !v.is_null()) {
            let Some(props) = props_raw.as_object() else {
                return Err(GemmaError::ParametersPropertiesMustBeMapping);
            };
            let formatted = format_parameters(props)?;
            b.push_str("properties:{ ");
            b.push_str(&formatted);
            b.push_str(" },");
        }
        if let Some(req_raw) = params.get("required").filter(|v| !v.is_null()) {
            let Some(req_list) = req_raw.as_array() else {
                return Err(GemmaError::ParametersRequiredMustBeArray);
            };
            b.push_str("required:[");
            for (i, item) in req_list.iter().enumerate() {
                let item_str = item.as_str().unwrap_or("");
                b.push_str("<escape>");
                b.push_str(item_str);
                b.push_str("<escape>");
                if i != req_list.len() - 1 {
                    b.push(',');
                }
            }
            b.push_str("],");
        }
        if let Some(typ) = params.get("type").filter(|v| !v.is_null()) {
            let type_str = typ.as_str().unwrap_or("");
            b.push_str("type:<escape>");
            b.push_str(&type_str.to_uppercase());
            b.push_str("<escape>}");
        } else {
            b.push('}');
        }
    }

    b.push_str("\n}");
    Ok(b)
}

fn format_parameters(properties: &BTreeMap<String, Value>) -> Result<String, GemmaError> {
    const STANDARD_KEYS: [&str; 5] = ["description", "type", "properties", "required", "nullable"];

    let mut b = String::new();
    let mut first = true;
    for (key, val) in properties {
        if STANDARD_KEYS.contains(&key.as_str()) {
            continue;
        }
        let Some(val_map) = val.as_object() else {
            continue;
        };
        if !first {
            b.push(',');
        }
        first = false;
        b.push_str(key);
        b.push_str(":{description:<escape>");
        let desc = val_map
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("");
        b.push_str(desc);
        b.push_str("<escape>");

        let type_str = val_map.get("type").and_then(Value::as_str).unwrap_or("");
        let type_upper = type_str.to_uppercase();
        match type_upper.as_str() {
            "STRING" => {
                if let Some(enum_val) = val_map.get("enum").filter(|v| !v.is_null()) {
                    let formatted = format_argument(Some(enum_val), true)?;
                    b.push_str(",enum:");
                    b.push_str(&formatted);
                }
            }
            "OBJECT" => {
                b.push_str(",properties:{");
                if let Some(props_raw) = val_map.get("properties").filter(|v| !v.is_null()) {
                    if let Some(props) = props_raw.as_object() {
                        b.push_str(&format_parameters(props)?);
                    }
                } else {
                    b.push_str(&format_parameters(val_map)?);
                }
                b.push('}');
                if let Some(req_raw) = val_map.get("required").filter(|v| !v.is_null())
                    && let Some(req_list) = req_raw.as_array()
                {
                    b.push_str(",required:[");
                    for (i, item) in req_list.iter().enumerate() {
                        let item_str = item.as_str().unwrap_or("");
                        b.push_str("<escape>");
                        b.push_str(item_str);
                        b.push_str("<escape>");
                        if i != req_list.len() - 1 {
                            b.push(',');
                        }
                    }
                    b.push(']');
                }
            }
            "ARRAY" => {
                if let Some(items_map) = val_map
                    .get("items")
                    .filter(|v| !v.is_null())
                    .and_then(Value::as_object)
                {
                    b.push_str(",items:{");
                    let mut item_first = true;
                    for (item_key, item_val) in items_map {
                        if item_val.is_null() {
                            continue;
                        }
                        if !item_first {
                            b.push(',');
                        }
                        item_first = false;
                        match item_key.as_str() {
                            "properties" => {
                                b.push_str("properties:{");
                                if let Some(props) = item_val.as_object() {
                                    b.push_str(&format_parameters(props)?);
                                }
                                b.push('}');
                            }
                            "required" => {
                                if let Some(req_list) = item_val.as_array() {
                                    b.push_str("required:[");
                                    for (i, req_item) in req_list.iter().enumerate() {
                                        let item_str = req_item.as_str().unwrap_or("");
                                        b.push_str("<escape>");
                                        b.push_str(item_str);
                                        b.push_str("<escape>");
                                        if i != req_list.len() - 1 {
                                            b.push(',');
                                        }
                                    }
                                    b.push(']');
                                }
                            }
                            "type" => match item_val {
                                Value::String(s) => {
                                    b.push_str("type:");
                                    b.push_str(&format_argument(
                                        Some(&Value::String(s.to_uppercase())),
                                        true,
                                    )?);
                                }
                                Value::Array(items) => {
                                    b.push_str("type:");
                                    let upper: Vec<Value> = items
                                        .iter()
                                        .filter_map(|item| {
                                            item.as_str().map(|s| Value::String(s.to_uppercase()))
                                        })
                                        .collect();
                                    b.push_str(&format_argument(Some(&Value::Array(upper)), true)?);
                                }
                                other => {
                                    b.push_str("type:");
                                    b.push_str(&format_argument(Some(other), true)?);
                                }
                            },
                            _ => {
                                let arg = format_argument(Some(item_val), true)?;
                                b.push_str(item_key);
                                b.push(':');
                                b.push_str(&arg);
                            }
                        }
                    }
                    b.push('}');
                }
            }
            _ => {}
        }

        b.push_str(",type:<escape>");
        b.push_str(&type_upper);
        b.push_str("<escape>}");
    }
    Ok(b)
}

/// Formats an argument the way Gemma's function-call syntax does. `None` is
/// Go's nil `any`, which renders as `null`.
fn format_argument(arg: Option<&Value>, escape_keys: bool) -> Result<String, GemmaError> {
    match arg {
        None | Some(Value::Null) => Ok("null".to_string()),
        Some(Value::String(s)) => Ok(format!("<escape>{s}<escape>")),
        Some(Value::Bool(true)) => Ok("true".to_string()),
        Some(Value::Bool(false)) => Ok("false".to_string()),
        Some(Value::Object(map)) => format_argument_map(map, escape_keys),
        Some(Value::Array(items)) => {
            let mut b = String::new();
            b.push('[');
            for (i, item) in items.iter().enumerate() {
                b.push_str(&format_argument(Some(item), escape_keys)?);
                if i != items.len() - 1 {
                    b.push(',');
                }
            }
            b.push(']');
            Ok(b)
        }
        // Go falls through to `fmt.Sprint`; after JSON decoding this is a
        // number.
        Some(Value::Number(n)) => Ok(go_sprint(&Value::Number(*n))),
    }
}

fn format_argument_map(
    map: &BTreeMap<String, Value>,
    escape_keys: bool,
) -> Result<String, GemmaError> {
    let mut b = String::new();
    b.push('{');
    for (i, (key, value)) in map.iter().enumerate() {
        if i > 0 {
            b.push(',');
        }
        if escape_keys {
            b.push_str("<escape>");
            b.push_str(key);
            b.push_str("<escape>");
        } else {
            b.push_str(key);
        }
        b.push(':');
        b.push_str(&format_argument(Some(value), escape_keys)?);
    }
    b.push('}');
    Ok(b)
}
