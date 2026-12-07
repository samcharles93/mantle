//! Multi-turn tool-calling loop for `mantle run --agent` / `--tools`.
//!
//! Each round renders the full conversation with tool definitions, streams a
//! model turn (reusing the KV cache prefix from prior rounds), parses any
//! emitted tool calls, executes them against the workspace, and feeds the
//! results back until the model produces a final answer or reaches
//! `--max-tool-turns`.

use std::path::PathBuf;

use mantle_app::template::{Message, Value};
use mantle_app::tools::parse::parse_tool_calls;
use mantle_app::tools::{self, ToolResult, ToolSet};
use mantle_engine::multimodal::MediaInput;

use crate::style::{self, Output, RunSummary, Stats};
use crate::turn::{self, Loaded, Stop};
use crate::{RunArgs, assistant_message, chat, render_conversation_with_tools};

/// Runtime settings for the built-in tool loop.
#[derive(Clone, Debug)]
pub(crate) struct AgentConfig {
    pub tools: ToolSet,
    pub workdir: PathBuf,
    /// Maximum tool-execution rounds per user prompt; 0 means unlimited.
    pub max_turns: usize,
    /// Ask for `[y/N]` confirmation on stderr before executing each tool call.
    pub confirm: bool,
}

impl AgentConfig {
    pub(crate) fn enabled(&self) -> bool {
        !self.tools.is_empty()
    }
}

/// Aggregated result of a completed user turn (including any tool rounds).
pub(crate) struct AgentOutcome {
    pub summary: RunSummary,
}

/// Runs one user turn (with zero or more tool-call rounds) and appends all
/// assistant and tool messages to `messages`.
pub(crate) fn run_turn(
    loaded: &mut Loaded,
    messages: &mut Vec<Message>,
    media: &MediaInput,
    cli: &RunArgs,
    seed: i64,
    agent: &AgentConfig,
    stats_mode: Stats,
) -> Result<AgentOutcome, Box<dyn std::error::Error>> {
    run_turn_with_confirm(
        loaded,
        messages,
        media,
        cli,
        seed,
        agent,
        stats_mode,
        style::confirm_tool,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_turn_with_confirm(
    loaded: &mut Loaded,
    messages: &mut Vec<Message>,
    media: &MediaInput,
    cli: &RunArgs,
    seed: i64,
    agent: &AgentConfig,
    stats_mode: Stats,
    mut confirm: impl FnMut(&str) -> bool,
) -> Result<AgentOutcome, Box<dyn std::error::Error>> {
    if !agent.enabled() {
        let rendered = crate::render_conversation(loaded, messages, cli)?;
        let mut output = Output::detect()
            .with_framing(rendered.display.framing.clone())
            .with_stats(stats_mode);
        let outcome = chat::interruptible(|cancel| {
            turn::stream_turn(loaded, &rendered, media, cli, &mut output, cancel)
        })?;
        println!();
        output.summary(&outcome.summary, &loaded.name, seed);
        messages.push(assistant_message(&outcome.answer));
        return Ok(AgentOutcome {
            summary: outcome.summary,
        });
    }

    let tool_defs = agent.tools.definitions();
    let guidance = agent.tools.system_guidance(&agent.workdir);
    let mut next_id = next_tool_call_id(messages);
    let mut tool_rounds = 0usize;
    let mut total: Option<RunSummary> = None;
    let empty_media = MediaInput::default();

    loop {
        let round_media = if tool_rounds == 0 {
            media
        } else {
            &empty_media
        };
        let prompt_messages = with_tool_guidance(messages, &guidance);
        let rendered = render_conversation_with_tools(loaded, &prompt_messages, &tool_defs, cli)?;
        let mut output = Output::detect()
            .with_framing(rendered.display.framing.clone())
            .with_stats(stats_mode)
            .with_tool_filter(true);
        let outcome = chat::interruptible(|cancel| {
            turn::stream_turn(loaded, &rendered, round_media, cli, &mut output, cancel)
        })?;
        let summary = merge_summary(total.take(), outcome.summary);
        let parsed = parse_tool_calls(&outcome.raw_answer, &mut next_id);

        if parsed.calls.is_empty() || outcome.stopped == Stop::Cancelled {
            if !output.has_answered() && !outcome.answer.trim().is_empty() {
                print!("{}", outcome.answer.trim_start_matches(['\n', '\r']));
            }
            println!();
            output.summary(&summary, &loaded.name, seed);
            messages.push(assistant_message(&outcome.answer));
            return Ok(AgentOutcome { summary });
        }

        if output.has_answered() {
            println!();
        }

        // Preserve any leading prose alongside the structured calls; keep
        // content as `None` when empty so templates do not emit stray newlines.
        let clean_prose = output.unframed(&parsed.text);
        let clean_prose = clean_prose.trim();
        messages.push(Message {
            role: "assistant".to_string(),
            content: (!clean_prose.is_empty()).then(|| Value::String(clean_prose.to_string())),
            tool_calls: parsed.calls.clone(),
            ..Default::default()
        });

        for call in &parsed.calls {
            let call_summary =
                tools::format_call_summary(&call.function.name, call.function.arguments.as_ref());
            let result = if agent.confirm {
                if confirm(&call_summary) {
                    tools::execute(
                        &agent.tools,
                        &agent.workdir,
                        &call.function.name,
                        call.function.arguments.as_ref(),
                    )
                } else {
                    ToolResult::err("declined by user")
                }
            } else {
                style::tool_call(&call_summary);
                tools::execute(
                    &agent.tools,
                    &agent.workdir,
                    &call.function.name,
                    call.function.arguments.as_ref(),
                )
            };
            style::tool_result(&call.function.name, &result.brief, result.is_error);
            messages.push(Message {
                role: "tool".to_string(),
                content: Some(Value::String(result.output)),
                name: call.function.name.clone(),
                tool_call_id: call.id.clone(),
                ..Default::default()
            });
        }

        tool_rounds += 1;
        total = Some(summary);

        if agent.max_turns > 0 && tool_rounds >= agent.max_turns {
            style::warning(&format!(
                "reached --max-tool-turns ({}); stopping tool loop",
                agent.max_turns
            ));
            let final_summary = total.expect("summary recorded");
            Output::detect()
                .with_stats(stats_mode)
                .summary(&final_summary, &loaded.name, seed);
            return Ok(AgentOutcome {
                summary: final_summary,
            });
        }
    }
}

/// Returns the next monotonic `call_<N>` number not yet used in `messages`.
fn next_tool_call_id(messages: &[Message]) -> usize {
    let mut max_seen = 0usize;
    for msg in messages {
        for call in &msg.tool_calls {
            if let Some(rest) = call.id.strip_prefix("call_")
                && let Ok(n) = rest.parse::<usize>()
            {
                max_seen = max_seen.max(n);
            }
        }
    }
    max_seen + 1
}

/// Returns a copy of `messages` with `guidance` appended to the system message
/// (or inserted as one) without mutating the saved conversation.
pub(crate) fn with_tool_guidance(messages: &[Message], guidance: &str) -> Vec<Message> {
    let mut out = messages.to_vec();
    if guidance.is_empty() {
        return out;
    }
    if let Some(first) = out.first_mut()
        && first.role.eq_ignore_ascii_case("system")
    {
        match &mut first.content {
            Some(Value::String(existing)) => {
                if !existing.contains(guidance) {
                    if !existing.is_empty() {
                        existing.push_str("\n\n");
                    }
                    existing.push_str(guidance);
                }
            }
            None | Some(Value::Null) => {
                first.content = Some(Value::String(guidance.to_string()));
            }
            _ => {}
        }
        return out;
    }
    out.insert(
        0,
        Message {
            role: "system".to_string(),
            content: Some(Value::String(guidance.to_string())),
            ..Default::default()
        },
    );
    out
}

fn merge_summary(prev: Option<RunSummary>, next: RunSummary) -> RunSummary {
    let Some(prev) = prev else {
        return next;
    };
    let gen_tokens = prev.gen_tokens + next.gen_tokens;
    let gen_secs = prev.gen_secs + next.gen_secs;
    let prompt_tokens = prev.prompt_tokens + next.prompt_tokens;
    let prompt_secs = prev.prompt_secs + next.prompt_secs;
    let rate = |tokens: usize, secs: f64| {
        if secs > 0.0 {
            tokens as f64 / secs
        } else {
            0.0
        }
    };
    RunSummary {
        gen_tps: rate(gen_tokens, gen_secs),
        gen_tokens,
        gen_secs,
        prompt_tps: rate(prompt_tokens, prompt_secs),
        prompt_tokens,
        prompt_secs,
        total_secs: prev.total_secs + next.total_secs,
        context: next.context,
        thought_tokens: prev.thought_tokens + next.thought_tokens,
        context_limit: next.context_limit,
        stop: next.stop,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use std::time::Duration;

    use mantle_engine::generate::Stats as GenStats;
    use mantle_engine::session::TurnResult;
    use mantle_tokenizer::Tokenizer;

    use super::*;
    use crate::turn::{Ran, Turns};

    struct ScriptedTurns {
        replies: VecDeque<String>,
        prompts_seen: Vec<String>,
    }

    impl Turns for ScriptedTurns {
        fn turn(
            &mut self,
            prompt: &str,
            _media: &MediaInput,
            steps: i64,
            _cancel: &AtomicBool,
            stream: &mut dyn FnMut(&str),
        ) -> Result<Ran, String> {
            self.prompts_seen.push(prompt.to_string());
            let reply = self
                .replies
                .pop_front()
                .ok_or_else(|| "no more scripted replies".to_string())?;
            stream(&reply);
            Ok(Ran {
                result: TurnResult {
                    generated_text: reply,
                    tokens: vec![1; 10],
                    stats: GenStats {
                        prompt_tokens: 5,
                        tokens_generated: 5,
                        prompt_duration: Duration::from_millis(10),
                        generation_duration: Duration::from_millis(20),
                        cancelled: false,
                    },
                },
                steps,
                capped: false,
            })
        }

        fn reset(&mut self) {}
        fn context_limit(&self) -> usize {
            4096
        }
        fn prefill_fallback(&self) -> Option<String> {
            None
        }
    }

    fn mock_loaded(replies: Vec<&str>) -> Loaded {
        let tok_json = br#"{"version":"1.0","model":{"type":"BPE","vocab":{"a":0,"<|im_end|>":1},"merges":[]},"added_tokens":[{"id":1,"content":"<|im_end|>","special":true}]}"#;
        let tok_cfg = br#"{"eos_token":"<|im_end|>"}"#;
        let tokenizer = Arc::new(Tokenizer::from_slices(tok_json, tok_cfg).expect("tokenizer"));
        Loaded {
            turns: Box::new(ScriptedTurns {
                replies: replies.into_iter().map(String::from).collect(),
                prompts_seen: Vec::new(),
            }),
            profile: None,
            tokenizer,
            tok_cfg: tok_cfg.to_vec(),
            hf_cfg: Vec::new(),
            arch: "qwen3".to_string(),
            path: PathBuf::from("mock.mcf"),
            name: "mock".to_string(),
            backend: "cpu",
        }
    }

    #[test]
    fn agent_loop_executes_tool_and_returns_final_answer() {
        let dir = std::env::temp_dir().join(format!("mantle-agent-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        std::fs::write(dir.join("note.txt"), "hello from workspace\n").expect("write");

        let mut loaded = mock_loaded(vec![
            "<tool_call>\n{\"name\": \"read\", \"arguments\": {\"path\": \"note.txt\"}}\n</tool_call>",
            "The file says: hello from workspace.",
        ]);
        let cli = crate::turn::tests::run_args(&["-q"]);
        let agent = AgentConfig {
            tools: ToolSet::read_only(),
            workdir: dir.clone(),
            max_turns: 4,
            confirm: false,
        };
        let mut messages = vec![crate::user_message("Read note.txt", &MediaInput::default())];
        let outcome = run_turn_with_confirm(
            &mut loaded,
            &mut messages,
            &MediaInput::default(),
            &cli,
            1,
            &agent,
            Stats::Off,
            |_| true,
        )
        .expect("agent turn");

        let roles: Vec<&str> = messages.iter().map(|m| m.role.as_str()).collect();
        assert_eq!(roles, ["user", "assistant", "tool", "assistant"]);
        assert_eq!(messages[1].tool_calls.len(), 1);
        assert_eq!(messages[1].tool_calls[0].function.name, "read");
        assert_eq!(messages[2].name, "read");
        assert_eq!(messages[2].tool_call_id, "call_1");
        assert_eq!(messages[2].text(), Some("hello from workspace"));
        assert_eq!(
            messages[3].text(),
            Some("The file says: hello from workspace.")
        );
        assert_eq!(outcome.summary.gen_tokens, 10);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn confirm_decline_returns_error_message_to_model() {
        let dir = std::env::temp_dir().join(format!("mantle-agent-decline-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");

        let mut loaded = mock_loaded(vec![
            "<tool_call>\n<function=ls>\n</function>\n</tool_call>",
            "Understood, skipping ls.",
        ]);
        let cli = crate::turn::tests::run_args(&["-q"]);
        let agent = AgentConfig {
            tools: ToolSet::read_only(),
            workdir: dir.clone(),
            max_turns: 4,
            confirm: true,
        };
        let mut messages = vec![crate::user_message("List files", &MediaInput::default())];
        run_turn_with_confirm(
            &mut loaded,
            &mut messages,
            &MediaInput::default(),
            &cli,
            1,
            &agent,
            Stats::Off,
            |_| false,
        )
        .expect("agent turn");

        assert_eq!(messages[2].role, "tool");
        assert!(
            messages[2]
                .text()
                .unwrap_or_default()
                .contains("declined by user")
        );
        assert_eq!(messages[3].text(), Some("Understood, skipping ls."));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn max_tool_turns_stops_infinite_loop() {
        let dir = std::env::temp_dir().join(format!("mantle-agent-cap-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");

        let mut loaded = mock_loaded(vec![
            "<tool_call>\n{\"name\": \"ls\", \"arguments\": {}}\n</tool_call>",
            "<tool_call>\n{\"name\": \"ls\", \"arguments\": {}}\n</tool_call>",
            "Should never reach this.",
        ]);
        let cli = crate::turn::tests::run_args(&["-q"]);
        let agent = AgentConfig {
            tools: ToolSet::read_only(),
            workdir: dir.clone(),
            max_turns: 2,
            confirm: false,
        };
        let mut messages = vec![crate::user_message("Loop", &MediaInput::default())];
        run_turn_with_confirm(
            &mut loaded,
            &mut messages,
            &MediaInput::default(),
            &cli,
            1,
            &agent,
            Stats::Off,
            |_| true,
        )
        .expect("agent turn");

        let roles: Vec<&str> = messages.iter().map(|m| m.role.as_str()).collect();
        assert_eq!(roles, ["user", "assistant", "tool", "assistant", "tool"]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
