//! End-to-end tests for the built-in tool definitions, template compatibility,
//! and render -> parse round-trips across model families.

use std::collections::BTreeMap;

use mantle_app::template::{
    Engine, Message, RenderOptions, ToolCall, ToolCallFunction, Value, render,
};
use mantle_app::tools::parse::parse_tool_calls;
use mantle_app::tools::{ToolName, ToolSet};

fn sample_messages() -> Vec<Message> {
    let args = Value::Object(BTreeMap::from([
        ("path".to_string(), Value::String("Cargo.toml".to_string())),
        ("limit".to_string(), Value::Number(20.0)),
    ]));
    vec![
        Message {
            role: "system".to_string(),
            content: Some(Value::String("You are helpful.".to_string())),
            ..Default::default()
        },
        Message {
            role: "user".to_string(),
            content: Some(Value::String("Check Cargo.toml".to_string())),
            ..Default::default()
        },
        Message {
            role: "assistant".to_string(),
            content: None,
            tool_calls: vec![ToolCall {
                id: "call_1".to_string(),
                call_type: "function".to_string(),
                function: ToolCallFunction {
                    name: "read".to_string(),
                    arguments: Some(args),
                },
            }],
            ..Default::default()
        },
        Message {
            role: "tool".to_string(),
            name: "read".to_string(),
            tool_call_id: "call_1".to_string(),
            content: Some(Value::String("[workspace]\nmembers = []".to_string())),
            ..Default::default()
        },
    ]
}

#[test]
fn builtin_schemas_and_tool_messages_render_in_every_ported_family() {
    let tools = ToolSet::read_only().definitions();
    let messages = sample_messages();

    for arch in ["qwen3", "gemma3", "gemma4", "mistral3", "lfm2"] {
        let rendered = render(&RenderOptions {
            arch,
            bos_token: "<s>",
            eos_token: "</s>",
            add_generation_prompt: true,
            messages: &messages,
            tools: &tools,
            engine: Engine::Ported,
            ..Default::default()
        })
        .unwrap_or_else(|err| panic!("render failed for {arch}: {err}"));
        assert!(rendered.matched, "{arch} should match a renderer");
        for name in ToolName::READ_ONLY {
            assert!(
                rendered.output.contains(name.as_str()),
                "{arch} prompt missing tool `{}`:\n{}",
                name,
                rendered.output
            );
        }
        assert!(
            rendered.output.contains("[workspace]"),
            "{arch} prompt missing tool response:\n{}",
            rendered.output
        );
    }
}

#[test]
fn rendered_tool_calls_round_trip_through_parser() {
    let tools = ToolSet::read_only().definitions();
    let messages = &sample_messages()[..3];

    for arch in ["qwen3", "gemma3", "gemma4", "mistral3"] {
        let rendered = render(&RenderOptions {
            arch,
            bos_token: "<s>",
            eos_token: "</s>",
            add_generation_prompt: false,
            messages,
            tools: &tools,
            engine: Engine::Ported,
            ..Default::default()
        })
        .unwrap_or_else(|err| panic!("render failed for {arch}: {err}"));
        // Isolate the assistant turn so the `<tools>` preamble in the system
        // message is not scanned.
        let assistant_section = rendered
            .output
            .rsplit_once("Check Cargo.toml")
            .map(|(_, tail)| tail)
            .expect("user message in rendered prompt");
        let mut next = 1;
        let parsed = parse_tool_calls(assistant_section, &mut next);
        assert_eq!(
            parsed.calls.len(),
            1,
            "{arch} did not parse back 1 call from:\n{assistant_section}"
        );
        assert_eq!(parsed.calls[0].function.name, "read", "{arch}");
        let args = parsed.calls[0]
            .function
            .arguments
            .as_ref()
            .expect("arguments");
        assert_eq!(
            args.get("path").and_then(Value::as_str),
            Some("Cargo.toml"),
            "{arch}: {args:?}"
        );
        assert_eq!(
            args.get("limit"),
            Some(&Value::Number(20.0)),
            "{arch}: {args:?}"
        );
    }
}
