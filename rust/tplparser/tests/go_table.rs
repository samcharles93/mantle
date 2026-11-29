//! The Go table tests from `internal/tplparser/render_test.go`, ported with
//! exact expected outputs, plus unit tests for the loaders and the Go-compatible
//! JSON encoding.

use std::collections::BTreeMap;

use tplparser::{
    Message, RenderOptions, ToolCall, ToolCallFunction, Value, go_json_string, load_messages_json,
    load_tools_json, render,
};

fn user(content: &str) -> Message {
    Message {
        role: "user".to_string(),
        content: Some(Value::String(content.to_string())),
        ..Message::default()
    }
}

fn system(content: &str) -> Message {
    Message {
        role: "system".to_string(),
        content: Some(Value::String(content.to_string())),
        ..Message::default()
    }
}

fn assistant(content: &str) -> Message {
    Message {
        role: "assistant".to_string(),
        content: Some(Value::String(content.to_string())),
        ..Message::default()
    }
}

fn obj(entries: &[(&str, Value)]) -> Value {
    Value::Object(
        entries
            .iter()
            .map(|(k, v)| ((*k).to_string(), v.clone()))
            .collect::<BTreeMap<_, _>>(),
    )
}

fn text(value: &str) -> Value {
    Value::String(value.to_string())
}

fn render_ok(opts: &RenderOptions<'_>) -> String {
    let rendered = render(opts).unwrap_or_else(|e| panic!("render error: {e}"));
    assert!(rendered.matched, "expected a renderer match");
    rendered.output
}

// TestRenderArchDefaultChatML
#[test]
fn render_arch_default_chatml() {
    let messages = [user("hello")];
    let out = render_ok(&RenderOptions {
        arch: "lfm2",
        bos_token: "<s>",
        add_bos: false,
        add_generation_prompt: true,
        messages: &messages,
        ..RenderOptions::default()
    });
    assert_eq!(
        out,
        "<s><|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n"
    );
    assert!(out.contains("<|im_start|>user\nhello<|im_end|>\n"));
    assert!(out.starts_with("<s>"));
    assert!(out.ends_with("<|im_start|>assistant\n"));
}

// TestRenderTemplateSignatureFallback
#[test]
fn render_template_signature_fallback() {
    let messages = [assistant("ok")];
    let out = render_ok(&RenderOptions {
        arch: "unknown",
        template: "<|im_start|>{{ messages }}<|im_end|>",
        add_generation_prompt: false,
        messages: &messages,
        ..RenderOptions::default()
    });
    assert_eq!(out, "<|im_start|>assistant\nok<|im_end|>\n");
}

// TestRenderArchGemma4
#[test]
fn render_arch_gemma4() {
    let messages = [
        system("rules"),
        user("hello"),
        Message {
            role: "assistant".to_string(),
            content: Some(text("ok")),
            tool_calls: vec![ToolCall {
                function: ToolCallFunction {
                    name: "lookup".to_string(),
                    arguments: Some(obj(&[("q", text("hi"))])),
                },
                ..ToolCall::default()
            }],
            ..Message::default()
        },
        Message {
            role: "tool".to_string(),
            name: "lookup".to_string(),
            content: Some(obj(&[("result", text("done"))])),
            ..Message::default()
        },
    ];
    let out = render_ok(&RenderOptions {
        arch: "gemma4",
        bos_token: "<bos>",
        add_bos: false,
        add_generation_prompt: true,
        messages: &messages,
        ..RenderOptions::default()
    });
    assert_eq!(
        out,
        "<bos><|turn>system\nrules\n<turn|>\n\
         <|turn>user\nhello\n<turn|>\n\
         <|turn>model\nok<|tool_call>call:lookup{{q:<escape>hi<escape>}}<tool_call|>\n<turn|>\n\
         <|turn>user\n<|tool_response>response:lookup{result:<escape>done<escape>}<tool_response|>\n<turn|>\n\
         <|turn>model\n"
    );
    assert!(out.starts_with("<bos><|turn>system\nrules\n<turn|>\n"));
    assert!(out.ends_with("<|turn>model\n"));
}

// TestRenderUnsupported
#[test]
fn render_unsupported() {
    let messages = [user("x")];
    let rendered = render(&RenderOptions {
        arch: "unknown",
        template: "unsupported-template",
        messages: &messages,
        ..RenderOptions::default()
    })
    .expect("render error");
    assert!(!rendered.matched);
    assert_eq!(rendered.output, "");
}

// TestRenderHonoursLeadingBOSToken
#[test]
fn render_honours_leading_bos_token() {
    const BOS: &str = "<s>";
    let tpl = "{{- bos_token }}{%- if tools %}<tools></tools>{%- endif %}\
               {% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}\
               {% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
    let messages = [user("hi")];
    let out = render_ok(&RenderOptions {
        template: tpl,
        bos_token: BOS,
        add_generation_prompt: true,
        messages: &messages,
        ..RenderOptions::default()
    });
    assert!(out.starts_with(BOS));
    assert_eq!(
        out,
        "<s><|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
    );

    // A template that opens with bos_token but dispatches to ChatML (which
    // already writes it when add_bos is false) must not be doubled.
    let chatml = "{{- bos_token }}{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}";
    let once = render_ok(&RenderOptions {
        template: chatml,
        bos_token: BOS,
        messages: &messages,
        ..RenderOptions::default()
    });
    assert_eq!(once.matches(BOS).count(), 1, "output: {once:?}");
    assert_eq!(once, "<s><|im_start|>user\nhi<|im_end|>\n");

    // A template that does not ask for a leading bos_token gains none, even
    // though a BOS token is configured.
    let plain = "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}";
    let no_bos = render_ok(&RenderOptions {
        template: plain,
        bos_token: BOS,
        add_bos: true,
        messages: &messages,
        ..RenderOptions::default()
    });
    assert!(!no_bos.contains(BOS), "output: {no_bos:?}");
    assert_eq!(no_bos, "<|im_start|>user\nhi<|im_end|>\n");
}

// TestRenderDisableThinking
#[test]
fn render_disable_thinking() {
    const WITH_SWITCH: &str = "{{- bos_token }}{%- if tools %}<tools></tools>{%- endif %}\
                                {%- if enable_thinking is false %}<think>\n\n</think>\n\n{%- endif %}";
    const WITHOUT_SWITCH: &str = "{{- bos_token }}{%- if tools %}<tools></tools>{%- endif %}";
    let messages = [user("hi")];
    let cases = [
        (
            "switch declared and disabled",
            WITH_SWITCH,
            true,
            "<s><|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        ),
        (
            "switch declared but not disabled",
            WITH_SWITCH,
            false,
            "<s><|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n",
        ),
        (
            "switch absent",
            WITHOUT_SWITCH,
            true,
            "<s><|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n",
        ),
    ];
    for (name, template, disable_thinking, want) in cases {
        let out = render_ok(&RenderOptions {
            template,
            arch: "llama",
            bos_token: "<s>",
            add_generation_prompt: true,
            disable_thinking,
            messages: &messages,
            ..RenderOptions::default()
        });
        assert_eq!(out, want, "case {name}");
    }
}

// TestRenderChatMLLFM3OmniAudioBlock
#[test]
fn render_chatml_lfm3_omni_audio_block() {
    let messages = [Message {
        role: "user".to_string(),
        content: Some(Value::Array(vec![
            obj(&[("type", text("audio"))]),
            obj(&[("type", text("text")), ("text", text("what do you hear?"))]),
        ])),
        ..Message::default()
    }];
    let out = render_ok(&RenderOptions {
        arch: "lfm3_omni",
        bos_token: "<|startoftext|>",
        add_bos: false,
        add_generation_prompt: true,
        messages: &messages,
        ..RenderOptions::default()
    });
    assert!(out.contains(
        "<|im_start|>user\n<|vision_start|><|audio|><|vision_end|>what do you hear?<|im_end|>\n"
    ));
    assert!(out.ends_with("<|im_start|>assistant\n"));
    assert_eq!(
        out,
        "<|startoftext|><|im_start|>user\n<|vision_start|><|audio|><|vision_end|>what do you hear?<|im_end|>\n<|im_start|>assistant\n"
    );
}

#[test]
fn render_chatml_lfm3_omni_input_audio_alias() {
    let messages = [Message {
        role: "user".to_string(),
        content: Some(Value::Array(vec![
            obj(&[
                ("type", text("input_audio")),
                (
                    "input_audio",
                    obj(&[("data", text("AAAA")), ("format", text("wav"))]),
                ),
            ]),
            obj(&[("type", text("text")), ("text", text("hi"))]),
        ])),
        ..Message::default()
    }];
    let out = render_ok(&RenderOptions {
        arch: "lfm3_omni",
        add_generation_prompt: true,
        messages: &messages,
        ..RenderOptions::default()
    });
    assert!(out.contains("<|vision_start|><|audio|><|vision_end|>hi"));
    assert_eq!(
        out,
        "<|im_start|>user\n<|vision_start|><|audio|><|vision_end|>hi<|im_end|>\n<|im_start|>assistant\n"
    );
}

// The Git reference does not cover Mistral's default system prompt in a table
// test; this pins the explicit-date behaviour that replaces time.Now().
#[test]
fn render_mistral_default_system_uses_today() {
    let messages = [user("hello"), assistant("hi")];
    let out = render_ok(&RenderOptions {
        template: "[SYSTEM_PROMPT][INST]",
        bos_token: "<s>",
        eos_token: "</s>",
        messages: &messages,
        today: Some("2026-11-29"),
        ..RenderOptions::default()
    });
    assert_eq!(
        out,
        "<s>[SYSTEM_PROMPT]You are a helpful AI assistant. Current date: 2026-11-29[/SYSTEM_PROMPT]\
         [INST]hello[/INST]hi</s>"
    );
}

#[test]
fn mistral_rejects_broken_alternation() {
    let messages = [user("a"), user("b")];
    let err = render(&RenderOptions {
        template: "[SYSTEM_PROMPT][INST]",
        arch: "mistral3",
        messages: &messages,
        ..RenderOptions::default()
    })
    .expect_err("expected alternation error");
    assert_eq!(
        err.to_string(),
        "mistral3: messages must alternate user/assistant roles"
    );
}

#[test]
fn qwen_rejects_non_text_tool_content() {
    let messages = [
        user("hi"),
        Message {
            role: "tool".to_string(),
            name: "t".to_string(),
            content: Some(obj(&[("a", Value::Number(1.0))])),
            ..Message::default()
        },
    ];
    let err = render(&RenderOptions {
        arch: "qwen3",
        messages: &messages,
        ..RenderOptions::default()
    })
    .expect_err("expected invalid tool content");
    assert_eq!(err.to_string(), "qwen3: invalid tool content");
}

#[test]
fn gemma_rejects_video_blocks() {
    let messages = [Message {
        role: "user".to_string(),
        content: Some(Value::Array(vec![obj(&[("type", text("video"))])])),
        ..Message::default()
    }];
    let err = render(&RenderOptions {
        arch: "gemma3",
        messages: &messages,
        ..RenderOptions::default()
    })
    .expect_err("expected unsupported content type");
    assert_eq!(err.to_string(), "gemma: unsupported content type \"video\"");
}

#[test]
fn go_json_matches_go_escaping() {
    let value = obj(&[
        (
            "b",
            Value::Array(vec![Value::Bool(true), Value::Null, Value::Number(5.0)]),
        ),
        ("html", text("<&>")),
        ("line", text("a\nb\tc\u{2028}")),
        ("zero", Value::Number(-0.0)),
    ]);
    assert_eq!(
        go_json_string(&value).expect("encode"),
        "{\"b\":[true,null,5],\"html\":\"\\u003c\\u0026\\u003e\",\"line\":\"a\\nb\\tc\\u2028\",\"zero\":-0}"
    );
}

#[test]
fn load_messages_json_accepts_array_and_object_wrapper() {
    let dir = std::env::temp_dir().join(format!("tplparser-json-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create temp dir");

    let array = dir.join("array.json");
    std::fs::write(
        &array,
        r#"[{"role":"user","content":"hi"},{"role":"assistant","content":5}]"#,
    )
    .expect("write");
    let msgs = load_messages_json(&array).expect("load array");
    assert_eq!(msgs.len(), 2);
    assert_eq!(msgs[0].text(), Some("hi"));
    assert_eq!(msgs[1].content, Some(Value::Number(5.0)));

    let wrapped = dir.join("wrapped.json");
    std::fs::write(
        &wrapped,
        r#"{"messages":[{"role":"system","content":"s"}]}"#,
    )
    .expect("write");
    let msgs = load_messages_json(&wrapped).expect("load wrapped");
    assert_eq!(msgs.len(), 1);
    assert_eq!(msgs[0].role, "system");

    let missing = dir.join("missing.json");
    std::fs::write(&missing, r#"{"other":[]}"#).expect("write");
    let err = load_messages_json(&missing).expect_err("missing field");
    assert_eq!(
        err.to_string(),
        "messages json object missing \"messages\" field"
    );

    let wrong = dir.join("wrong.json");
    std::fs::write(&wrong, r#"{"messages":{}}"#).expect("write");
    let err = load_messages_json(&wrong).expect_err("wrong field type");
    assert_eq!(err.to_string(), "messages field must be an array");

    let tools = dir.join("tools.json");
    std::fs::write(&tools, r#"{"tools":[{"type":"function"}]}"#).expect("write");
    let tools = load_tools_json(&tools).expect("load tools");
    assert_eq!(tools.len(), 1);

    std::fs::remove_dir_all(&dir).expect("cleanup");
}

#[test]
fn message_text_matches_tokenizer_helper() {
    let mut msg = Message::default();
    assert_eq!(msg.text(), None);
    msg.content = Some(Value::String("x".to_string()));
    assert_eq!(msg.text(), Some("x"));
    msg.content = Some(Value::Number(1.0));
    assert_eq!(msg.text(), None);
}

#[test]
fn arch_matching_trims_and_lowercases() {
    let messages = [user("hi")];
    let out = render_ok(&RenderOptions {
        arch: "  LFM2\t",
        messages: &messages,
        ..RenderOptions::default()
    });
    assert_eq!(out, "<|im_start|>user\nhi<|im_end|>\n");
}

#[test]
fn chatml_system_role_is_case_insensitive() {
    let messages = [
        Message {
            role: "SyStEm".to_string(),
            content: Some(text("rules")),
            ..Message::default()
        },
        user("hi"),
    ];
    let out = render_ok(&RenderOptions {
        arch: "lfm2",
        messages: &messages,
        ..RenderOptions::default()
    });
    assert_eq!(
        out,
        "<|im_start|>system\nrules<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n"
    );
}

#[test]
fn render_prompt_template_matches_render() {
    let messages = [user("hi")];
    let direct = render_ok(&RenderOptions {
        template: "{{- bos_token }}<tools>",
        bos_token: "<s>",
        add_generation_prompt: true,
        messages: &messages,
        ..RenderOptions::default()
    });
    let shaped = tplparser::render_prompt_template(
        "{{- bos_token }}<tools>",
        "<s>",
        "</s>",
        false,
        &messages,
        &[],
        true,
        false,
        "",
    )
    .expect("render");
    assert!(shaped.matched);
    assert_eq!(shaped.output, direct);
    assert_eq!(
        shaped.output,
        "<s><|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
    );
}
