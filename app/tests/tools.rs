//! End-to-end tests for the built-in tool definitions, template compatibility,
//! and render -> parse round-trips across model families.

use std::collections::BTreeMap;

use mantle_app::template::{
    Engine, Message, RenderOptions, ToolCall, ToolCallFunction, Value, display_tags, render,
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

const QWEN3_TEMPLATE: &str = r#"{%- if tools %}
    {{- '<|im_start|>system\n' }}
    {%- if messages[0].role == 'system' %}
        {{- messages[0].content + '\n\n' }}
    {%- endif %}
    {{- "<tools>" }}
    {%- for tool in tools %}
        {{- "\n" }}
        {{- tool | tojson }}
    {%- endfor %}
    {{- "\n</tools><|im_end|>\n" }}
{%- elif messages[0].role == 'system' %}
    {{- '<|im_start|>system\n' + messages[0].content + '<|im_end|>\n' }}
{%- endif %}
{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) %}
{%- for message in messages[::-1] %}
    {%- set index = (messages|length - 1) - loop.index0 %}
    {%- if ns.multi_step_tool and message.role == "user" and message.content is string and not(message.content.startswith('<tool_response>') and message.content.endswith('</tool_response>')) %}
        {%- set ns.multi_step_tool = false %}
        {%- set ns.last_query_index = index %}
    {%- endif %}
{%- endfor %}
{%- for message in messages %}
    {%- set content = message.content if message.content is string else '' %}
    {%- if (message.role == "user") or (message.role == "system" and not loop.first) %}
        {{- '<|im_start|>' + message.role + '\n' + content + '<|im_end|>\n' }}
    {%- elif message.role == "assistant" %}
        {%- set reasoning_content = '' %}
        {%- if message.reasoning_content is string %}
            {%- set reasoning_content = message.reasoning_content %}
        {%- elif '</think>' in content %}
            {%- set reasoning_content = content.split('</think>')[0].rstrip('\n').split('<think>')[-1].lstrip('\n') %}
            {%- set content = content.split('</think>')[-1].lstrip('\n') %}
        {%- endif %}
        {%- if loop.index0 > ns.last_query_index and (loop.last or reasoning_content) %}
            {{- '<|im_start|>assistant\n<think>\n' + reasoning_content.strip('\n') + '\n</think>\n\n' + content.lstrip('\n') }}
        {%- else %}
            {{- '<|im_start|>assistant\n' + content }}
        {%- endif %}
        {%- if message.tool_calls %}
            {%- for tool_call in message.tool_calls %}
                {%- if (loop.first and content) or (not loop.first) %}{{- '\n' }}{%- endif %}
                {%- set fn = tool_call.function if tool_call.function else tool_call %}
                {{- '<tool_call>\n{"name": "' + fn.name + '", "arguments": ' }}
                {{- fn.arguments if fn.arguments is string else (fn.arguments | tojson) }}
                {{- '}\n</tool_call>' }}
            {%- endfor %}
        {%- endif %}
        {{- '<|im_end|>\n' }}
    {%- elif message.role == "tool" %}
        {%- if loop.first or messages[loop.index0 - 1].role != "tool" %}{{- '<|im_start|>user' }}{%- endif %}
        {{- '\n<tool_response>\n' + content + '\n</tool_response>' }}
        {%- if loop.last or messages[loop.index0 + 1].role != "tool" %}{{- '<|im_end|>\n' }}{%- endif %}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n' }}{%- endif %}"#;

const QWEN35_TEMPLATE: &str = r#"{%- macro render_content(content) -%}
    {%- if content is string -%}{{- content -}}
    {%- elif content is none or content is undefined -%}{{- '' -}}
    {%- else -%}{{- raise_exception('Unexpected content type.') -}}{%- endif -%}
{%- endmacro -%}
{%- if tools and tools is iterable and tools is not mapping %}
    {{- '<|im_start|>system\n<tools>' }}
    {%- for tool in tools %}{{- '\n' + (tool | tojson) }}{%- endfor %}
    {{- '\n</tools>' }}
    {%- if messages[0].role == 'system' %}{{- '\n\n' + (render_content(messages[0].content)|trim) }}{%- endif %}
    {{- '<|im_end|>\n' }}
{%- endif %}
{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) %}
{%- for message in messages[::-1] %}
    {%- set index = (messages|length - 1) - loop.index0 %}
    {%- if ns.multi_step_tool and message.role == "user" %}
        {%- set content = render_content(message.content)|trim %}
        {%- if not(content.startswith('<tool_response>') and content.endswith('</tool_response>')) %}
            {%- set ns.multi_step_tool = false %}
            {%- set ns.last_query_index = index %}
        {%- endif %}
    {%- endif %}
{%- endfor %}
{%- for message in messages %}
    {%- set content = render_content(message.content)|trim %}
    {%- if message.role == "user" %}
        {{- '<|im_start|>user\n' + content + '<|im_end|>\n' }}
    {%- elif message.role == "assistant" %}
        {%- set reasoning_content = message.reasoning_content if message.reasoning_content is string else '' %}
        {%- if loop.index0 > ns.last_query_index %}
            {{- '<|im_start|>assistant\n<think>\n' + (reasoning_content|trim) + '\n</think>\n\n' + content }}
        {%- else %}
            {{- '<|im_start|>assistant\n' + content }}
        {%- endif %}
        {%- if message.tool_calls and message.tool_calls is iterable and message.tool_calls is not mapping %}
            {%- for tool_call in message.tool_calls %}
                {%- set fn = tool_call.function if tool_call.function is defined else tool_call %}
                {{- '<tool_call>\n<function=' + fn.name + '>\n' }}
                {%- if fn.arguments is defined %}
                    {%- for args_name, args_value in fn.arguments|items %}
                        {%- set v = args_value | tojson | safe if args_value is mapping or (args_value is sequence and args_value is not string) else args_value | string %}
                        {{- '<parameter=' + args_name + '>\n' + v + '\n</parameter>\n' }}
                    {%- endfor %}
                {%- endif %}
                {{- '</function>\n</tool_call>' }}
            {%- endfor %}
        {%- endif %}
        {{- '<|im_end|>\n' }}
    {%- elif message.role == "tool" %}
        {%- if loop.previtem and loop.previtem.role != "tool" %}{{- '<|im_start|>user' }}{%- endif %}
        {{- '\n<tool_response>\n' + content + '\n</tool_response>' }}
        {%- if loop.last or loop.nextitem.role != "tool" %}{{- '<|im_end|>\n' }}{%- endif %}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n<think>\n' }}{%- endif %}"#;

const GRANITE42_TEMPLATE: &str = r#"{%- macro tool_to_json(tool) -%}
    {%- set ns_tool = namespace(first=true) -%}
    {{- '{' -}}
    {%- for k, v in tool.items() -%}
        {%- if k != 'defer_loading' and k != 'strict' -%}
            {%- if not ns_tool.first -%}{{- ', ' -}}{%- endif -%}
            {%- set ns_tool.first = false -%}
            {{- '"' ~ k ~ '": ' ~ (v | tojson(ensure_ascii=False)) -}}
        {%- endif -%}
    {%- endfor -%}
    {{- '}' -}}
{%- endmacro -%}
{%- set system_message = messages[0]["content"] if messages[0]["role"] == "system" else "" %}
{%- set loop_messages = messages[1:] if messages[0]["role"] == "system" else messages %}
{%- set ns = namespace(last_user_idx = -1) %}
{%- for m in loop_messages %}
    {%- if m["role"] == "user" %}{%- set ns.last_user_idx = loop.index0 %}{%- endif %}
{%- endfor %}
{{- "<|im_start|>system\n" + system_message }}
{%- if tools is iterable and tools | length > 0 %}
    {{- "\n\n<tools>" }}
    {%- for tool in tools %}
        {%- set t = tool.function if tool.function is defined else tool %}
        {{- '\n' ~ tool_to_json(t) }}
    {%- endfor %}
    {{- "\n</tools>" }}
{%- endif %}
{{- '<|im_end|>\n' }}
{%- for message in loop_messages %}
    {%- if message.role == "assistant" %}
        {%- if message.reasoning_content is defined and message.reasoning_content is string and message.reasoning_content | trim | length > 0 %}
            {%- set content = "<think>\n" ~ message.reasoning_content ~ "\n</think>\n" ~ (message.content | default('', true)) %}
        {%- else %}
            {%- set content = "<think></think>" ~ (message.content | default('', true)) %}
        {%- endif %}
        {{- '<|im_start|>assistant\n' }}
        {%- if loop.index0 < ns.last_user_idx and '</think>' in content %}
            {{- "<think></think>" ~ (content.split('</think>')[-1] | trim) }}
        {%- else %}
            {{- content | trim }}
        {%- endif %}
        {%- if message.tool_calls is defined and message.tool_calls | length > 0 %}
            {%- for tc in message.tool_calls %}
                {%- set fn = tc.function if tc.function is defined else tc %}
                {{- '\n<tool_call>\n<function=' ~ fn.name ~ '>\n' -}}
                {%- if fn.arguments is defined %}
                    {%- for args_name, args_value in fn.arguments|items %}
                        {{- '<parameter=' ~ args_name ~ '>\n' ~ (args_value | string) ~ '\n</parameter>\n' -}}
                    {%- endfor %}
                {%- endif %}
                {{- '</function>\n</tool_call>\n' -}}
            {%- endfor %}
        {%- endif %}
        {{- '<|im_end|>\n' }}
    {%- elif message.role == "user" %}
        {{- '<|im_start|>user\n' + (message.content | string) + '<|im_end|>\n' }}
    {%- elif message.role == "tool" %}
        {%- if loop.previtem and loop.previtem.role != "tool" %}{{- '<|im_start|>user\n' }}{%- endif %}
        {{- '<tool_response>\n' ~ message.content ~ '\n</tool_response>\n' }}
        {%- if loop.last or loop.nextitem.role != "tool" %}{{- '<|im_end|>\n' }}{%- endif %}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n<think>\n' }}{%- endif %}"#;

const GEMMA4_TEMPLATE: &str = r#"{%- macro format_argument(argument, escape_keys=True) -%}
    {%- if argument is string -%}{{- '<|"|>' + argument + '<|"|>' -}}
    {%- elif argument is boolean -%}{{- 'true' if argument else 'false' -}}
    {%- elif argument is mapping -%}
        {{- '{' -}}
        {%- for key, value in argument | dictsort -%}
            {%- if not loop.first %},{% endif -%}
            {{- ('<|"|>' + key + '<|"|>') if escape_keys else key -}}:{{- format_argument(value, escape_keys=escape_keys) -}}
        {%- endfor -%}
        {{- '}' -}}
    {%- elif argument is sequence -%}
        {{- '[' -}}{%- for item in argument -%}{{- format_argument(item, escape_keys=escape_keys) -}}{%- if not loop.last %},{% endif -%}{%- endfor -%}{{- ']' -}}
    {%- else -%}{{- argument -}}{%- endif -%}
{%- endmacro -%}
{%- macro strip_thinking(text) -%}
    {%- set ns = namespace(result='') -%}
    {%- for part in text.split('<channel|>') -%}
        {%- if '<|channel>' in part -%}{%- set ns.result = ns.result + part.split('<|channel>')[0] -%}
        {%- else -%}{%- set ns.result = ns.result + part -%}{%- endif -%}
    {%- endfor -%}
    {{- ns.result | trim -}}
{%- endmacro -%}
{{- bos_token -}}
{%- set loop_messages = messages[1:] if messages[0]['role'] == 'system' else messages -%}
{{- '<|turn>system\n<|think|>\n' -}}
{%- if messages[0]['role'] == 'system' -%}{{- messages[0]['content'] | trim -}}{%- endif -%}
{%- for tool in tools -%}
    {{- '<|tool>declaration:' + tool['function']['name'] + '{description:<|"|>' + tool['function']['description'] + '<|"|>}<tool|>' -}}
{%- endfor -%}
{{- '<turn|>\n' -}}
{%- set ns_turn = namespace(last_user_idx=-1) -%}
{%- for i in range(loop_messages | length) -%}
    {%- if loop_messages[i]['role'] == 'user' -%}{%- set ns_turn.last_user_idx = i -%}{%- endif -%}
{%- endfor -%}
{%- for message in loop_messages -%}
    {%- if message['role'] != 'tool' -%}
        {%- set role = 'model' if message['role'] == 'assistant' else message['role'] -%}
        {%- set prev_nt = namespace(role=None, found=false) -%}
        {%- if loop.index0 > 0 -%}
            {%- for j in range(loop.index0 - 1, -1, -1) -%}
                {%- if not prev_nt.found and loop_messages[j]['role'] != 'tool' -%}
                    {%- set prev_nt.role = loop_messages[j]['role'] -%}
                    {%- set prev_nt.found = true -%}
                {%- endif -%}
            {%- endfor -%}
        {%- endif -%}
        {%- if not (role == 'model' and prev_nt.role == 'assistant') -%}{{- '<|turn>' + role + '\n' -}}{%- endif -%}
        {%- set thinking_text = message.get('reasoning') or message.get('reasoning_content') -%}
        {%- if thinking_text and loop.index0 > ns_turn.last_user_idx and message.get('tool_calls') -%}
            {{- '<|channel>thought\n' + thinking_text + '\n<channel|>' -}}
        {%- endif -%}
        {%- if message['tool_calls'] -%}
            {%- for tc in message['tool_calls'] -%}
                {{- '<|tool_call>call:' + tc['function']['name'] + '{' -}}
                {%- for key, value in tc['function']['arguments'] | dictsort -%}
                    {%- if not loop.first %},{% endif -%}{{- key -}}:{{- format_argument(value, escape_keys=False) -}}
                {%- endfor -%}
                {{- '}<tool_call|>' -}}
            {%- endfor -%}
            {%- for k in range(loop.index0 + 1, loop_messages | length) -%}
                {%- if loop_messages[k]['role'] == 'tool' -%}
                    {%- set follow = loop_messages[k] -%}
                    {%- set tname = follow.get('name') | default('unknown', true) -%}
                    {{- '<|tool_response>response:' + tname + '{value:' + format_argument(follow.get('content'), escape_keys=False) + '}<tool_response|>' -}}
                {%- endif -%}
            {%- endfor -%}
        {%- endif -%}
        {%- if message['content'] is string -%}
            {{- strip_thinking(message['content']) if role == 'model' else (message['content'] | trim) -}}
        {%- endif -%}
        {{- '<turn|>\n' -}}
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|turn>model\n' -}}{%- endif -%}"#;

const INKLING_TEMPLATE: &str = r#"{%- set role_token = {"user": "<|message_user|>", "assistant": "<|message_model|>", "system": "<|message_system|>", "tool": "<|message_tool|>"} -%}
{%- if tools -%}
    {%- set tool_state = namespace(specs=[]) -%}
    {%- for tool in tools -%}
        {%- set fn = tool.function if tool.function is defined else tool -%}
        {%- set spec = {"description": (fn.description if fn.description is defined else ""), "name": fn.name, "parameters": (fn.parameters if fn.parameters is defined else {}), "type": (tool.type if tool.type is defined else "function")} -%}
        {%- set tool_state.specs = tool_state.specs + [spec] -%}
    {%- endfor -%}
    {{- "<|message_system|>tool_declare<|content_xml|>" -}}
    {{- tool_state.specs | tojson(sort_keys=true, separators=(",", ":")) -}}
    {{- "<|end_message|>" -}}
{%- endif -%}
{%- for message in messages -%}
    {%- set rtok = role_token[message.role] ~ (message.name if message.role == "tool" and message.name is defined else "") -%}
    {%- set rendered -%}
    {%- if message.role == "assistant" and message.reasoning_content is defined and message.reasoning_content -%}
        {{- rtok ~ "<|content_thinking|>" ~ message.reasoning_content ~ "<|end_message|>" -}}
    {%- endif -%}
    {%- if message.content is string and (message.content or not (message.role == "assistant" and (message.tool_calls or message.reasoning_content))) -%}
        {{- rtok ~ "<|content_text|>" ~ message.content ~ "<|end_message|>" -}}
    {%- elif message.content -%}
        {{- rtok ~ "<|content_image|><|unused_200054|><|end_message|>" -}}
    {%- endif -%}
    {%- if message.role == "assistant" and message.tool_calls -%}
        {%- for tc in message.tool_calls -%}
            {%- set fn = tc.function -%}
            {%- set args = fn.arguments if fn.arguments is defined and fn.arguments else {} -%}
            {{- "<|message_model|>" ~ fn.name ~ "<|content_invoke_tool_json|>" -}}
            {{- '{"name":' ~ (fn.name | tojson(sort_keys=true, separators=(",", ":"))) ~ ',"args":{' -}}
            {%- for key, value in args | dictsort(case_sensitive=true) -%}
                {{- (key | tojson) ~ ":" ~ (value | tojson(separators=(",", ":"))) -}}
                {%- if not loop.last -%},{%- endif -%}
            {%- endfor -%}
            {{- "}}<|end_message|>" -}}
        {%- endfor -%}
    {%- endif -%}
    {%- if message.role == "assistant" -%}{{- "<|content_model_end_sampling|>" -}}{%- endif -%}
    {%- endset -%}
    {%- if message.role == "assistant" -%}{%- generation -%}{{- rendered -}}{%- endgeneration -%}{%- else -%}{{- rendered -}}{%- endif -%}
{%- endfor -%}"#;

const LFM25_TEMPLATE: &str = r#"{{- bos_token -}}
{%- macro format_arg_value(arg_value) -%}
    {%- if arg_value is string -%}{{- "'" + arg_value + "'" -}}
    {%- elif arg_value is mapping -%}{{- arg_value | tojson -}}
    {%- else -%}{{- arg_value | string -}}{%- endif -%}
{%- endmacro -%}
{%- macro render_tool_calls(tool_calls) -%}
    {%- set tool_calls_ns = namespace(tool_calls=[]) -%}
    {%- for tool_call in tool_calls -%}
        {%- set func_name = tool_call["function"]["name"] -%}
        {%- set func_args = tool_call["function"]["arguments"] -%}
        {%- set args_ns = namespace(arg_strings=[]) -%}
        {%- for arg_name, arg_value in func_args.items() -%}
            {%- set args_ns.arg_strings = args_ns.arg_strings + [arg_name + "=" + format_arg_value(arg_value)] -%}
        {%- endfor -%}
        {%- set tool_calls_ns.tool_calls = tool_calls_ns.tool_calls + [func_name + "(" + (args_ns.arg_strings | join(", ")) + ")"] -%}
    {%- endfor -%}
    {{- "<|tool_call_start|>[" + (tool_calls_ns.tool_calls | join(", ")) + "]<|tool_call_end|>" -}}
{%- endmacro -%}
{%- set ns = namespace(system_prompt="", last_user_index=-1) -%}
{%- if messages[0]["role"] == "system" -%}
    {%- set ns.system_prompt = messages[0].get("content") or "" -%}
    {%- set messages = messages[1:] -%}
{%- endif -%}
{%- if tools -%}
    {%- set ns.system_prompt = ns.system_prompt + ("\n" if ns.system_prompt else "") + "List of tools: [" -%}
    {%- for tool in tools -%}
        {%- set ns.system_prompt = ns.system_prompt + (tool | tojson) + (", " if not loop.last else "") -%}
    {%- endfor -%}
    {%- set ns.system_prompt = ns.system_prompt + "]" -%}
{%- endif -%}
{%- if ns.system_prompt -%}{{- "<|im_start|>system\n" + ns.system_prompt + "<|im_end|>\n" -}}{%- endif -%}
{%- for message in messages -%}
    {%- if message["role"] == "user" -%}{%- set ns.last_user_index = loop.index0 -%}{%- endif -%}
{%- endfor -%}
{%- for message in messages -%}
    {{- "<|im_start|>" + message.role + "\n" -}}
    {%- if message.role == "assistant" -%}
        {%- generation -%}
        {%- set thinking = message.thinking or message.reasoning or message.reasoning_content -%}
        {%- if thinking is string and thinking and loop.index0 > ns.last_user_index -%}
            {{- "<think>" + thinking + "</think>" -}}
        {%- endif -%}
        {%- set _cfm_tag = "CONTINUE_FINAL_MESSAGE_TAG " -%}
        {%- if message.content is defined -%}
            {%- set content = message.content -%}
            {%- if loop.index0 <= ns.last_user_index and "</think>" in content -%}
                {%- set content = content.split("</think>")[-1] | trim -%}
            {%- endif -%}
            {%- if not (message.tool_calls is defined and content.endswith(_cfm_tag)) -%}{{- content -}}{%- endif -%}
        {%- endif -%}
        {%- if message.tool_calls is defined -%}{{- render_tool_calls(message.tool_calls) -}}{%- endif -%}
        {{- "<|im_end|>\n" -}}
        {%- endgeneration -%}
    {%- else -%}
        {%- if message.get("content") -%}{{- message["content"] -}}{%- endif -%}
        {{- "<|im_end|>\n" -}}
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- "<|im_start|>assistant\n" -}}{%- endif -%}"#;

const LFM3_TEMPLATE: &str = r#"{{- bos_token -}}
{%- macro tool_to_json(tool) -%}
    {%- set fn = tool.function if tool.function is defined else tool -%}
    {%- set ns_t = namespace(first=true) -%}
    {{- "{" -}}
    {%- for k, v in fn.items() -%}
        {%- if k != "defer_loading" -%}
            {%- if not ns_t.first -%}{{- ", " -}}{%- endif -%}
            {%- set ns_t.first = false -%}
            {{- k | tojson -}}{{- ": " -}}{{- v | tojson -}}
        {%- endif -%}
    {%- endfor -%}
    {{- "}" -}}
{%- endmacro -%}
{%- macro render_tool_calls(tool_calls) -%}
    {%- for tool_call in tool_calls -%}
        {%- set func = tool_call["function"] if "function" in tool_call else tool_call -%}
        {%- set func_args = func.get("arguments") -%}
        {{- "<tool_call>\n<function=" + func["name"] + ">\n" -}}
        {%- if func_args is mapping -%}
            {%- for arg_name, arg_value in func_args.items() -%}
                {{- "<parameter=" + arg_name + ">\n" + (arg_value | string) + "\n</parameter>\n" -}}
            {%- endfor -%}
        {%- endif -%}
        {{- "</function>\n</tool_call>" -}}
    {%- endfor -%}
{%- endmacro -%}
{%- set ns = namespace(system_prompt="", last_user_index=-1) -%}
{%- if messages and messages[0]["role"] == "system" -%}
    {%- set ns.system_prompt = messages[0].get("content") or "" -%}
    {%- set messages = messages[1:] -%}
{%- endif -%}
{%- if tools -%}
    {%- set tools_ns = namespace(lines=[]) -%}
    {%- for tool in tools -%}
        {%- set fn = tool.function if tool.function is defined else tool -%}
        {%- set tools_ns.lines = tools_ns.lines + [tool_to_json(fn)] -%}
    {%- endfor -%}
    {%- set ns.system_prompt = ns.system_prompt + "\n\n<tools>\n" + (tools_ns.lines | join("\n")) + "\n</tools>" -%}
{%- endif -%}
{%- if ns.system_prompt -%}{{- "<|im_start|>system\n" + ns.system_prompt + "<|im_end|>\n" -}}{%- endif -%}
{%- for message in messages -%}
    {%- if message["role"] == "user" -%}{%- set ns.last_user_index = loop.index0 -%}{%- endif -%}
{%- endfor -%}
{%- for message in messages -%}
    {{- "<|im_start|>" + message.role + "\n" -}}
    {%- if message.role == "assistant" -%}
        {%- generation -%}
        {%- set thinking = message.thinking if message.thinking is defined else message.reasoning if message.reasoning is defined else message.reasoning_content -%}
        {%- set keep_thinking = loop.index0 > ns.last_user_index -%}
        {%- if thinking is defined and keep_thinking -%}
            {{- "<think>" + (thinking or "") + "</think>" -}}
        {%- elif keep_thinking -%}
            {{- "<think></think>" -}}
        {%- endif -%}
        {%- set content = message.get("content") or "" -%}
        {%- if not keep_thinking -%}
            {%- if "</think>" in content -%}{{- "<think></think>" + (content.split("</think>")[-1] | trim) -}}
            {%- else -%}{{- "<think></think>" + content -}}{%- endif -%}
        {%- else -%}
            {{- content -}}
        {%- endif -%}
        {%- if message.tool_calls -%}{{- render_tool_calls(message.tool_calls) -}}{%- endif -%}
        {{- "<|im_end|>\n" -}}
        {%- endgeneration -%}
    {%- elif message.role == "tool" -%}
        {{- "<tool_response>\n" + ("" if message.get("content") is none else message.get("content")) + "\n</tool_response><|im_end|>\n" -}}
    {%- else -%}
        {%- if message.get("content") -%}{{- message["content"] -}}{%- endif -%}
        {{- "<|im_end|>\n" -}}
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- "<|im_start|>assistant\n<think>" -}}{%- endif -%}"#;

fn jinja_turn_messages() -> (Vec<Message>, Vec<Message>, Vec<Message>) {
    let args = Value::Object(BTreeMap::from([
        ("path".to_string(), Value::String("Cargo.toml".to_string())),
        ("limit".to_string(), Value::Number(20.0)),
    ]));
    let round0 = vec![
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
    ];
    let mut round1 = round0.clone();
    round1.push(Message {
        role: "assistant".to_string(),
        content: None,
        reasoning_content: Some("Need to inspect Cargo.toml first.".to_string()),
        tool_calls: vec![ToolCall {
            id: "call_1".to_string(),
            call_type: "function".to_string(),
            function: ToolCallFunction {
                name: "read".to_string(),
                arguments: Some(args),
            },
        }],
        ..Default::default()
    });
    round1.push(Message {
        role: "tool".to_string(),
        name: "read".to_string(),
        tool_call_id: "call_1".to_string(),
        content: Some(Value::String("[workspace]\nmembers = []".to_string())),
        ..Default::default()
    });
    let mut turn2 = round1.clone();
    turn2.push(Message {
        role: "assistant".to_string(),
        content: Some(Value::String(
            "Cargo.toml defines an empty workspace.".to_string(),
        )),
        ..Default::default()
    });
    turn2.push(Message {
        role: "user".to_string(),
        content: Some(Value::String("Now list files.".to_string())),
        ..Default::default()
    });
    (round0, round1, turn2)
}

#[test]
fn real_model_templates_render_all_tool_rounds_under_jinja() {
    let tools = ToolSet::read_only().definitions();
    let (round0, round1, turn2) = jinja_turn_messages();
    let templates = [
        ("qwen3", QWEN3_TEMPLATE),
        ("qwen3.5", QWEN35_TEMPLATE),
        ("granite4.2", GRANITE42_TEMPLATE),
        ("gemma4", GEMMA4_TEMPLATE),
        ("inkling", INKLING_TEMPLATE),
        ("lfm2.5", LFM25_TEMPLATE),
        ("lfm3", LFM3_TEMPLATE),
    ];

    for (family, template) in templates {
        for (stage, msgs) in [("round0", &round0), ("round1", &round1), ("turn2", &turn2)] {
            let rendered = render(&RenderOptions {
                template,
                arch: family,
                bos_token: "<bos>",
                eos_token: "<eos>",
                add_generation_prompt: true,
                messages: msgs,
                tools: &tools,
                engine: Engine::Jinja,
                ..Default::default()
            })
            .unwrap_or_else(|err| panic!("{family}/{stage} failed under Engine::Jinja: {err}"));
            assert!(rendered.matched, "{family}/{stage} must match");
            assert!(
                !rendered.output.contains(r#"["function","type"]"#),
                "{family}/{stage} serialized tool dict as key list:\n{}",
                rendered.output
            );
            for name in ToolName::READ_ONLY {
                assert!(
                    rendered.output.contains(name.as_str()),
                    "{family}/{stage} missing tool `{name}`:\n{}",
                    rendered.output
                );
            }
            if stage == "round1" {
                assert!(
                    rendered
                        .output
                        .contains("Need to inspect Cargo.toml first."),
                    "{family}/{stage} dropped reasoning_content:\n{}",
                    rendered.output
                );
                assert!(
                    rendered.output.contains("[workspace]"),
                    "{family}/{stage} missing tool response:\n{}",
                    rendered.output
                );
            }
            if stage == "turn2" {
                assert!(
                    rendered
                        .output
                        .contains("Cargo.toml defines an empty workspace."),
                    "{family}/{stage} missing prior assistant answer:\n{}",
                    rendered.output
                );
                assert!(
                    rendered.output.contains("Now list files."),
                    "{family}/{stage} missing follow-up user turn:\n{}",
                    rendered.output
                );
            }
        }
    }
}

#[test]
fn display_tags_work_on_inkling_and_gemma4_templates() {
    let inkling = display_tags(INKLING_TEMPLATE);
    assert_eq!(
        inkling.thinking_open.as_deref(),
        Some("<|content_thinking|>")
    );
    assert_eq!(inkling.thinking_close.as_deref(), Some("<|end_message|>"));
    for forbidden in [
        "<|content_thinking|>",
        "<|content_invoke_tool_json|>",
        "<|content_image|>",
        "<|unused_200054|>",
    ] {
        assert!(
            !inkling.framing.iter().any(|t| t == forbidden),
            "inkling framing must exclude {forbidden}: {:?}",
            inkling.framing
        );
    }

    let gemma4 = display_tags(GEMMA4_TEMPLATE);
    assert_eq!(gemma4.thinking_open.as_deref(), Some("<|channel>thought"));
    assert_eq!(gemma4.thinking_close.as_deref(), Some("<channel|>"));
    assert!(!gemma4.framing.iter().any(|t| t == "<|channel>thought"));
    assert!(!gemma4.framing.iter().any(|t| t == "<channel|>"));
}

#[test]
fn chatml_ported_preserves_tool_calls_without_null_and_round_trips() {
    let tools = ToolSet::read_only().definitions();
    let messages = &sample_messages()[..3];
    let rendered = render(&RenderOptions {
        arch: "lfm2",
        add_generation_prompt: false,
        messages,
        tools: &tools,
        engine: Engine::Ported,
        ..Default::default()
    })
    .expect("render lfm2");
    let assistant_section = rendered
        .output
        .rsplit_once("<|im_start|>assistant\n")
        .map(|(_, tail)| tail)
        .expect("assistant block");
    assert!(
        !assistant_section.starts_with("null"),
        "assistant tool-call message must not emit literal null: {assistant_section:?}"
    );
    assert!(
        assistant_section.contains("<|tool_call_start|>")
            && assistant_section.contains("<|tool_call_end|>"),
        "expected ChatML/LFM2 tool-call wrapper: {assistant_section:?}"
    );
    let mut next = 1;
    let parsed = parse_tool_calls(assistant_section, &mut next);
    assert_eq!(parsed.calls.len(), 1, "{assistant_section:?}");
    assert_eq!(parsed.calls[0].function.name, "read");
    let args = parsed.calls[0].function.arguments.as_ref().expect("args");
    assert_eq!(args.get("path").and_then(Value::as_str), Some("Cargo.toml"));
    assert_eq!(args.get("limit"), Some(&Value::Number(20.0)));
}

#[test]
fn ported_edge_cases_qwen3_mistral3_and_json_i64_max() {
    // Qwen3: empty-string or null content before tool_calls must not emit stray newline.
    let qwen_msgs = vec![
        Message {
            role: "user".to_string(),
            content: Some(Value::String("ls".to_string())),
            ..Default::default()
        },
        Message {
            role: "assistant".to_string(),
            content: Some(Value::String(String::new())),
            tool_calls: vec![ToolCall {
                function: ToolCallFunction {
                    name: "ls".to_string(),
                    arguments: Some(Value::Object(BTreeMap::new())),
                },
                ..Default::default()
            }],
            ..Default::default()
        },
    ];
    let qwen = render(&RenderOptions {
        arch: "qwen3",
        messages: &qwen_msgs,
        engine: Engine::Ported,
        ..Default::default()
    })
    .expect("qwen3");
    assert!(
        qwen.output.contains("<|im_start|>assistant\n<tool_call>\n"),
        "stray newline before tool_call: {:?}",
        qwen.output
    );

    // Mistral3: missing arguments emit `{}` rather than `null`.
    let mistral_msgs = vec![
        Message {
            role: "user".to_string(),
            content: Some(Value::String("ls".to_string())),
            ..Default::default()
        },
        Message {
            role: "assistant".to_string(),
            content: None,
            tool_calls: vec![ToolCall {
                function: ToolCallFunction {
                    name: "ls".to_string(),
                    arguments: None,
                },
                ..Default::default()
            }],
            ..Default::default()
        },
    ];
    let mistral = render(&RenderOptions {
        arch: "mistral3",
        today: Some("2026-12-07"),
        messages: &mistral_msgs,
        engine: Engine::Ported,
        ..Default::default()
    })
    .expect("mistral3");
    assert!(
        mistral.output.contains("[TOOL_CALLS]ls[ARGS]{}"),
        "expected empty object args: {:?}",
        mistral.output
    );

    // `i64::MAX as f64` rounds to 2^63 and must not saturate to `i64::MAX`.
    let converted = serde_json::Value::from(&Value::Number(i64::MAX as f64));
    assert_ne!(converted.as_i64(), Some(i64::MAX));
    assert_eq!(converted.as_f64(), Some(i64::MAX as f64));
}

#[test]
fn lfm3_template_renders_tool_message_with_none_content() {
    let messages = vec![
        Message {
            role: "user".to_string(),
            content: Some(Value::String("Run tool".to_string())),
            ..Default::default()
        },
        Message {
            role: "tool".to_string(),
            name: "ls".to_string(),
            tool_call_id: "call_1".to_string(),
            content: None,
            ..Default::default()
        },
    ];
    let rendered = render(&RenderOptions {
        template: LFM3_TEMPLATE,
        arch: "lfm3",
        bos_token: "<bos>",
        add_generation_prompt: true,
        messages: &messages,
        engine: Engine::Jinja,
        ..Default::default()
    })
    .expect("LFM3 with tool content: None must succeed");
    assert!(
        rendered
            .output
            .contains("<|im_start|>tool\n<tool_response>\n\n</tool_response><|im_end|>\n"),
        "expected empty tool_response body: {:?}",
        rendered.output
    );
}
