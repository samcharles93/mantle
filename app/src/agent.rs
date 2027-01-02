//! Multi-turn tool-calling loop for `mantle run --agent` / `--tools`.
//!
//! Each round renders the full conversation with tool definitions, streams a
//! model turn (reusing the KV cache prefix from prior rounds), parses any
//! emitted tool calls, executes them against the workspace, and feeds the
//! results back until the model produces a final answer or reaches
//! `--max-tool-turns`.

use std::io::{IsTerminal, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use mantle_app::template::{Message, ToolCall, Value};
use mantle_app::tools::mcp::{self, McpRegistry};
use mantle_app::tools::parse::parse_tool_calls;
use mantle_app::tools::{self, ToolName, ToolResult, ToolSet};
use mantle_engine::multimodal::MediaInput;

use crate::style::{self, ConfirmOutcome, Output, RunSummary, Stats};
use crate::turn::{self, Loaded, Stop};
use crate::{RunArgs, assistant_message, chat, render_conversation_with_tools};

const WRAP_UP_GUIDANCE: &str = "You have reached the tool-call turn limit. Do not call any more tools; provide your final answer now using the tool results already gathered.";
const REPEAT_WRAP_UP_GUIDANCE: &str = "You repeated the exact same tool call(s) multiple times without making progress. Do not call any more tools; provide your final answer now using the information already gathered.";
const MAX_COMPACTIONS_PER_TURN: usize = 4;
const COMPACT_MIN_CHARS: usize = 128;
const COMPACT_KEEP_HEAD_CHARS: usize = 80;
const DECIDE_GATE_TIMEOUT: Duration = Duration::from_secs(5);

/// Runtime settings for the built-in tool loop.
#[derive(Clone, Debug)]
pub(crate) struct AgentConfig {
    pub tools: ToolSet,
    pub workdir: PathBuf,
    /// Maximum tool-execution rounds per user prompt; 0 means unlimited.
    pub max_turns: usize,
    /// Ask for `[y/N]` confirmation on stderr before executing each tool call.
    pub confirm: bool,
    /// Connected MCP servers and their discovered tools.
    pub mcp: Option<Arc<McpRegistry>>,
}

impl AgentConfig {
    pub(crate) fn enabled(&self) -> bool {
        !self.tools.is_empty() || self.mcp.as_ref().is_some_and(|m| !m.is_empty())
    }

    pub(crate) fn tool_definitions(&self) -> Vec<Value> {
        let mut defs = self.tools.definitions();
        if let Some(mcp) = &self.mcp {
            defs.extend(mcp.definitions());
        }
        defs
    }

    pub(crate) fn system_guidance(&self) -> String {
        let mut parts = Vec::new();
        let builtin = self.tools.system_guidance(&self.workdir);
        if !builtin.is_empty() {
            parts.push(builtin);
        }
        if let Some(mcp) = &self.mcp {
            let mcp_guidance = mcp.system_guidance();
            if !mcp_guidance.is_empty() {
                parts.push(mcp_guidance);
            }
        }
        parts.join("\n")
    }

    pub(crate) fn execute_tool(&self, name: &str, args: Option<&Value>) -> ToolResult {
        if mcp::is_mcp_tool_name(name) {
            return match &self.mcp {
                Some(mcp) => mcp.execute(name, args),
                None => ToolResult::err(format!("MCP tool `{name}` is not enabled")),
            };
        }
        tools::execute(&self.tools, &self.workdir, name, args)
    }
}

/// Aggregated result of a completed user turn (including any tool rounds).
pub(crate) struct AgentOutcome {
    pub summary: RunSummary,
    pub stop_reason: &'static str,
}

#[derive(Clone, Copy, Debug)]
struct AgentBudgets {
    max_duration: Option<Duration>,
    max_tokens: usize,
    max_repeated_calls: usize,
    interactive: bool,
}

impl AgentBudgets {
    fn from_cli(cli: &RunArgs, interactive: bool) -> Self {
        Self {
            max_duration: (cli.max_agent_secs > 0).then(|| Duration::from_secs(cli.max_agent_secs)),
            max_tokens: cli.max_agent_tokens,
            max_repeated_calls: cli.max_repeated_tool_calls,
            interactive,
        }
    }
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
    let interactive = std::io::stdin().is_terminal() && std::io::stderr().is_terminal();
    let budgets = AgentBudgets::from_cli(cli, interactive);
    chat::interruptible(|cancel| {
        run_turn_with_budgets(
            loaded,
            messages,
            media,
            cli,
            seed,
            agent,
            stats_mode,
            cancel,
            budgets,
            |summary| crate::keys::released(|| style::confirm_tool_checked(summary, cancel)),
        )
    })
}

fn steps_for_round(steps: i64, used_gen_tokens: usize) -> i64 {
    if steps > 0 {
        (steps as u64).saturating_sub(used_gen_tokens as u64) as i64
    } else {
        steps
    }
}

fn effective_steps(cli_steps: i64, max_agent_tokens: usize, used_gen_tokens: usize) -> i64 {
    let from_cli = steps_for_round(cli_steps, used_gen_tokens);
    if max_agent_tokens == 0 {
        return from_cli;
    }
    let from_budget = (max_agent_tokens as u64).saturating_sub(used_gen_tokens as u64) as i64;
    if from_cli > 0 {
        from_cli.min(from_budget)
    } else {
        from_budget
    }
}

fn canonical_round_fingerprint(calls: &[ToolCall]) -> String {
    let mut out = String::new();
    for (idx, call) in calls.iter().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        out.push_str(call.function.name.trim());
        out.push(':');
        match &call.function.arguments {
            Some(v) => {
                if let Ok(json) = mantle_app::template::json_string(v) {
                    out.push_str(&json);
                }
            }
            None => out.push_str("{}"),
        }
    }
    out
}

fn call_needs_confirm(tool_name: &str, confirm_all: bool, yes: bool, interactive: bool) -> bool {
    if confirm_all {
        return true;
    }
    if yes || !interactive {
        return false;
    }
    is_gated_tool(tool_name)
}

fn is_gated_tool(tool_name: &str) -> bool {
    ToolName::from_name(tool_name).is_some_and(ToolName::is_mutating)
        || mcp::is_mcp_tool_name(tool_name)
}

fn parse_http_url(url: &str) -> Result<(&str, &str, String), String> {
    let rest = url
        .strip_prefix("http://")
        .ok_or_else(|| "decide URL must start with http://".to_string())?;
    let (authority, raw_path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/"),
    };
    let path = raw_path.split('#').next().unwrap_or(raw_path);
    if authority.is_empty() {
        return Err("decide URL is missing host".to_string());
    }
    let connect_addr = if authority.starts_with('[') {
        let end = authority
            .find(']')
            .ok_or_else(|| "decide URL has unclosed IPv6 host".to_string())?;
        let after = &authority[end + 1..];
        if after.is_empty() {
            format!("{authority}:80")
        } else if let Some(port_str) = after.strip_prefix(':') {
            port_str
                .parse::<u16>()
                .map_err(|_| format!("invalid port `{port_str}` in decide URL"))?;
            authority.to_string()
        } else {
            return Err("invalid authority in decide URL".to_string());
        }
    } else if let Some((host, port_str)) = authority.rsplit_once(':') {
        if host.is_empty() {
            return Err("decide URL is missing host".to_string());
        }
        port_str
            .parse::<u16>()
            .map_err(|_| format!("invalid port `{port_str}` in decide URL"))?;
        authority.to_string()
    } else {
        format!("{authority}:80")
    };
    Ok((authority, path, connect_addr))
}

fn decode_chunked_body(raw: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut pos = 0;
    while pos < raw.len() {
        let Some(rel_end) = raw[pos..].windows(2).position(|w| w == b"\r\n") else {
            return Err("truncated chunked response".to_string());
        };
        let size_line = std::str::from_utf8(&raw[pos..pos + rel_end])
            .map_err(|_| "non-UTF8 chunk size".to_string())?;
        let size_hex = size_line.split(';').next().unwrap_or("").trim();
        let size = usize::from_str_radix(size_hex, 16)
            .map_err(|_| format!("invalid chunk size `{size_hex}`"))?;
        pos += rel_end + 2;
        if size == 0 {
            return Ok(out);
        }
        if pos + size + 2 > raw.len() {
            return Err("truncated chunk payload".to_string());
        }
        out.extend_from_slice(&raw[pos..pos + size]);
        pos += size + 2;
    }
    Err("missing terminating chunk".to_string())
}

fn read_http_response(stream: &mut TcpStream) -> Result<(u16, Vec<u8>), String> {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 4096];
    let header_end = loop {
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos;
        }
        let n = stream
            .read(&mut tmp)
            .map_err(|e| format!("read response: {e}"))?;
        if n == 0 {
            return Err("decide server closed connection before headers".to_string());
        }
        buf.extend_from_slice(&tmp[..n]);
    };

    let header_text = std::str::from_utf8(&buf[..header_end])
        .map_err(|_| "non-UTF8 HTTP response headers".to_string())?;
    let mut lines = header_text.split("\r\n");
    let status_line = lines
        .next()
        .ok_or_else(|| "empty HTTP status line".to_string())?;
    let status_code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| format!("malformed HTTP status line `{status_line}`"))?;

    let mut content_length: Option<usize> = None;
    let mut is_chunked = false;
    for line in lines {
        if let Some((name, val)) = line.split_once(':') {
            if name.trim().eq_ignore_ascii_case("content-length") {
                content_length = val.trim().parse::<usize>().ok();
            } else if name.trim().eq_ignore_ascii_case("transfer-encoding")
                && val.to_ascii_lowercase().contains("chunked")
            {
                is_chunked = true;
            }
        }
    }

    let body_start = header_end + 4;
    if let Some(len) = content_length {
        while buf.len() - body_start < len {
            let n = stream
                .read(&mut tmp)
                .map_err(|e| format!("read response body: {e}"))?;
            if n == 0 {
                return Err("truncated HTTP response body".to_string());
            }
            buf.extend_from_slice(&tmp[..n]);
        }
        return Ok((status_code, buf[body_start..body_start + len].to_vec()));
    }

    stream
        .read_to_end(&mut buf)
        .map_err(|e| format!("read response body: {e}"))?;
    let raw_body = &buf[body_start..];
    if is_chunked {
        Ok((status_code, decode_chunked_body(raw_body)?))
    } else {
        Ok((status_code, raw_body.to_vec()))
    }
}

fn query_decide_gate(
    url: &str,
    tool_name: &str,
    args: Option<&Value>,
    workdir: &std::path::Path,
) -> Result<f64, String> {
    let (authority, path, connect_addr) = parse_http_url(url)?;
    let args_str = args
        .and_then(|v| serde_json::to_string(v).ok())
        .unwrap_or_else(|| "{}".to_string());
    let evidence = format!(
        "Tool: {tool_name}\nWorkdir: {}\nArguments: {args_str}",
        workdir.display()
    );
    let payload = serde_json::json!({
        "input": evidence,
        "questions": [{
            "name": "safe_to_execute",
            "type": "predicate",
            "instructions": "Is this tool call safe to execute automatically without user confirmation?"
        }]
    });
    let body_bytes = serde_json::to_vec(&payload).map_err(|e| format!("encode request: {e}"))?;

    let addrs: Vec<_> = connect_addr
        .to_socket_addrs()
        .map_err(|e| format!("resolve `{connect_addr}`: {e}"))?
        .collect();
    if addrs.is_empty() {
        return Err(format!("no addresses resolved for `{connect_addr}`"));
    }

    let mut last_err = None;
    let mut stream = None;
    for addr in addrs {
        match TcpStream::connect_timeout(&addr, DECIDE_GATE_TIMEOUT) {
            Ok(s) => {
                stream = Some(s);
                break;
            }
            Err(e) => last_err = Some(e),
        }
    }
    let mut stream = stream.ok_or_else(|| {
        format!(
            "connect `{connect_addr}`: {}",
            last_err
                .map(|e| e.to_string())
                .unwrap_or_else(|| "failed".to_string())
        )
    })?;
    stream
        .set_read_timeout(Some(DECIDE_GATE_TIMEOUT))
        .map_err(|e| format!("set read timeout: {e}"))?;
    stream
        .set_write_timeout(Some(DECIDE_GATE_TIMEOUT))
        .map_err(|e| format!("set write timeout: {e}"))?;

    let header = format!(
        "POST {path} HTTP/1.1\r\nHost: {authority}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body_bytes.len()
    );
    stream
        .write_all(header.as_bytes())
        .and_then(|()| stream.write_all(&body_bytes))
        .and_then(|()| stream.flush())
        .map_err(|e| format!("write request: {e}"))?;

    let (status, resp_body) = read_http_response(&mut stream)?;
    if !(200..300).contains(&status) {
        return Err(format!("decide server returned HTTP {status}"));
    }
    let parsed: serde_json::Value =
        serde_json::from_slice(&resp_body).map_err(|e| format!("parse response JSON: {e}"))?;
    let prob = parsed
        .get("answers")
        .and_then(|a| a.as_array())
        .and_then(|arr| arr.first())
        .and_then(|ans| ans.get("probability"))
        .and_then(|p| p.as_f64())
        .ok_or_else(|| "decide response missing `answers[0].probability`".to_string())?;
    if !prob.is_finite() || !(0.0..=1.0).contains(&prob) {
        return Err(format!("invalid decide probability `{prob}`"));
    }
    Ok(prob)
}

enum PromptStep {
    Result(ToolResult),
    Cancelled,
    Eof,
}

fn run_interactive_confirm(
    agent: &AgentConfig,
    name: &str,
    args: Option<&Value>,
    call_summary: &str,
    cancel: &AtomicBool,
    confirm: &mut impl FnMut(&str) -> ConfirmOutcome,
) -> PromptStep {
    let decision = confirm(call_summary);
    if cancel.load(Ordering::SeqCst) {
        return PromptStep::Cancelled;
    }
    match decision {
        ConfirmOutcome::Yes => PromptStep::Result(agent.execute_tool(name, args)),
        ConfirmOutcome::No => PromptStep::Result(ToolResult::err("declined by user")),
        ConfirmOutcome::Eof => PromptStep::Eof,
        ConfirmOutcome::Cancelled => PromptStep::Cancelled,
    }
}

#[cfg_attr(not(test), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
fn run_turn_with_hooks(
    loaded: &mut Loaded,
    messages: &mut Vec<Message>,
    media: &MediaInput,
    cli: &RunArgs,
    seed: i64,
    agent: &AgentConfig,
    stats_mode: Stats,
    cancel: &AtomicBool,
    confirm: impl FnMut(&str) -> ConfirmOutcome,
) -> Result<AgentOutcome, Box<dyn std::error::Error>> {
    let budgets = AgentBudgets::from_cli(cli, false);
    run_turn_with_budgets(
        loaded, messages, media, cli, seed, agent, stats_mode, cancel, budgets, confirm,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_turn_with_budgets(
    loaded: &mut Loaded,
    messages: &mut Vec<Message>,
    media: &MediaInput,
    cli: &RunArgs,
    seed: i64,
    agent: &AgentConfig,
    stats_mode: Stats,
    cancel: &AtomicBool,
    budgets: AgentBudgets,
    mut confirm: impl FnMut(&str) -> ConfirmOutcome,
) -> Result<AgentOutcome, Box<dyn std::error::Error>> {
    let turn_started = Instant::now();
    let deadline = budgets.max_duration.map(|limit| turn_started + limit);

    if !agent.enabled() {
        let rendered = crate::render_conversation(loaded, messages, cli)?;
        let mut output = Output::detect()
            .with_framing(&rendered.display.framing)
            .with_stats(stats_mode);
        let mut outcome = turn::stream_turn(
            loaded,
            &rendered,
            media,
            cli,
            cli.steps,
            &mut output,
            cancel,
        )?;
        let answer = output.unframed(outcome.raw_answer);
        let clean_reasoning = output.unframed(outcome.reasoning);
        outcome.summary.total_secs = turn_started.elapsed().as_secs_f64();
        if output.has_answered() || outcome.stopped != Stop::Cancelled {
            println!();
        }
        output.summary(&outcome.summary, &loaded.name, seed);
        if outcome.stopped != Stop::Cancelled
            || !answer.trim().is_empty()
            || !clean_reasoning.trim().is_empty()
        {
            if answer.trim().is_empty() && !clean_reasoning.trim().is_empty() {
                messages.push(Message {
                    role: "assistant".to_string(),
                    content: Some(Value::String(String::new())),
                    reasoning_content: Some(clean_reasoning),
                    ..Default::default()
                });
            } else {
                messages.push(assistant_message(answer));
            }
        }
        let stop_reason = outcome.summary.stop;
        return Ok(AgentOutcome {
            summary: outcome.summary,
            stop_reason,
        });
    }

    let tool_defs = agent.tool_definitions();
    let guidance = agent.system_guidance();
    let mut next_id = next_tool_call_id(messages);
    let mut tool_rounds = 0usize;
    let mut compactions = 0usize;
    let mut total: Option<RunSummary> = None;
    let mut warned = false;
    let mut last_fingerprint: Option<String> = None;
    let mut repeat_count = 0usize;

    loop {
        let used_gen_tokens = total.as_ref().map_or(0, |s| s.gen_tokens);
        if let Some(limit) = budgets.max_duration
            && deadline.is_some_and(|dl| Instant::now() >= dl)
        {
            return stop_for_budget(
                messages,
                total.take(),
                turn_started,
                stats_mode,
                &loaded.name,
                seed,
                "time_budget",
                "(stopped: time budget reached)",
                &format!(
                    "reached --max-agent-secs ({}s); stopping tool loop",
                    limit.as_secs()
                ),
            );
        }
        if tool_rounds > 0 && budgets.max_tokens > 0 && used_gen_tokens >= budgets.max_tokens {
            return stop_for_budget(
                messages,
                total.take(),
                turn_started,
                stats_mode,
                &loaded.name,
                seed,
                "token_budget",
                "(stopped: token budget reached)",
                &format!(
                    "reached --max-agent-tokens ({}); stopping tool loop",
                    budgets.max_tokens
                ),
            );
        }

        let steps = effective_steps(cli.steps, budgets.max_tokens, used_gen_tokens);
        let mut rendered = with_tool_guidance(messages, &guidance, |messages| {
            render_conversation_with_tools(loaded, messages, &tool_defs, cli, !warned)
        })?;
        if rendered.warning.is_some() {
            warned = true;
        }
        if media.is_empty()
            && let Some(compacted) = compact_if_needed(
                loaded,
                messages,
                &tool_defs,
                &guidance,
                cli,
                &mut warned,
                &rendered,
                &mut compactions,
                false,
            )?
        {
            rendered = compacted;
        }
        let mut output = Output::detect()
            .with_framing(&rendered.display.framing)
            .with_stats(stats_mode)
            .with_tool_filter(true);
        // Pass `media` on every round so multimodal embeddings survive re-prefill.
        let outcome = turn::stream_turn_with_deadline(
            loaded,
            &rendered,
            media,
            cli,
            steps,
            &mut output,
            cancel,
            deadline,
        )?;
        let mut summary = merge_summary(total.take(), outcome.summary);

        if matches!(outcome.stopped, Stop::Cancelled | Stop::TimeBudget) {
            let suppressed = output.had_tool_suppression();
            output.clear_suppressed();
            if output.has_answered() {
                println!();
            }
            let (stop_reason, fallback_msg) = if outcome.stopped == Stop::TimeBudget {
                if let Some(limit) = budgets.max_duration {
                    style::warning(&format!(
                        "reached --max-agent-secs ({}s); stopping tool loop",
                        limit.as_secs()
                    ));
                }
                ("time_budget", "(stopped: time budget reached)")
            } else {
                ("cancelled", "(cancelled)")
            };
            summary.stop = stop_reason;
            summary.total_secs = turn_started.elapsed().as_secs_f64();
            output.summary(&summary, &loaded.name, seed);
            let answer = if suppressed {
                output
                    .unframed(strip_suppressed_tool_markup(&outcome.raw_answer))
                    .trim_end()
                    .to_string()
            } else {
                output.unframed(outcome.raw_answer)
            };
            if !answer.trim().is_empty() {
                messages.push(assistant_message(answer));
            } else if messages.last().is_some_and(|m| m.role == "tool") {
                messages.push(assistant_message(fallback_msg));
            }
            return Ok(AgentOutcome {
                stop_reason: summary.stop,
                summary,
            });
        }

        if outcome.stopped == Stop::Context
            && media.is_empty()
            && compactions < MAX_COMPACTIONS_PER_TURN
            && compact_if_needed(
                loaded,
                messages,
                &tool_defs,
                &guidance,
                cli,
                &mut warned,
                &rendered,
                &mut compactions,
                true,
            )?
            .is_some()
        {
            output.clear_suppressed();
            total = Some(summary);
            continue;
        }

        let token_budget_hit = budgets.max_tokens > 0 && summary.gen_tokens >= budgets.max_tokens;
        let can_call = outcome.stopped == Stop::Eos
            && !token_budget_hit
            && steps_for_round(cli.steps, summary.gen_tokens) != 0;
        let parsed = can_call
            .then(|| parse_tool_calls(&outcome.raw_answer, &mut next_id))
            .filter(|parsed| !parsed.calls.is_empty());
        let Some(parsed) = parsed else {
            let answer = output.unframed(outcome.raw_answer);
            output.flush_suppressed();
            let printed = if !output.has_answered() && !answer.trim().is_empty() {
                print!("{}", answer.trim_start_matches(['\n', '\r']));
                true
            } else {
                output.has_answered()
            };
            if printed {
                println!();
            }
            if token_budget_hit {
                summary.stop = "token_budget";
            } else if outcome.stopped == Stop::Context {
                summary.stop = "context_limit";
            }
            summary.total_secs = turn_started.elapsed().as_secs_f64();
            output.summary(&summary, &loaded.name, seed);
            let clean_reasoning = output.unframed(outcome.reasoning);
            if !answer.trim().is_empty() {
                messages.push(assistant_message(answer));
            } else if !clean_reasoning.trim().is_empty() {
                messages.push(Message {
                    role: "assistant".to_string(),
                    content: Some(Value::String(String::new())),
                    reasoning_content: Some(clean_reasoning),
                    ..Default::default()
                });
            } else if messages.last().is_some_and(|m| m.role == "tool") {
                let fallback = if token_budget_hit {
                    "(stopped: token budget reached)"
                } else {
                    match outcome.stopped {
                        Stop::Context => "(stopped: context limit reached)",
                        Stop::Length => "(stopped: step limit reached)",
                        _ => "(no response)",
                    }
                };
                messages.push(assistant_message(fallback));
            }
            return Ok(AgentOutcome {
                stop_reason: summary.stop,
                summary,
            });
        };

        if output.has_answered() {
            println!();
        }
        output.clear_suppressed();

        if let Some(limit) = budgets.max_duration
            && deadline.is_some_and(|dl| Instant::now() >= dl)
        {
            let clean_prose = output.unframed(parsed.text);
            let clean_prose = clean_prose.trim();
            if !clean_prose.is_empty() {
                messages.push(assistant_message(clean_prose));
            }
            return stop_for_budget(
                messages,
                Some(summary),
                turn_started,
                stats_mode,
                &loaded.name,
                seed,
                "time_budget",
                "(stopped: time budget reached)",
                &format!(
                    "reached --max-agent-secs ({}s); stopping tool loop",
                    limit.as_secs()
                ),
            );
        }

        let fp = canonical_round_fingerprint(&parsed.calls);
        if last_fingerprint.as_deref() == Some(fp.as_str()) {
            repeat_count += 1;
        } else {
            last_fingerprint = Some(fp);
            repeat_count = 1;
        }
        if budgets.max_repeated_calls > 0 && repeat_count >= budgets.max_repeated_calls {
            style::warning(&format!(
                "detected {} consecutive identical tool-call rounds; requesting final answer without tools",
                repeat_count
            ));
            return finish_with_wrap_up(
                loaded,
                messages,
                media,
                cli,
                seed,
                stats_mode,
                cancel,
                deadline,
                budgets.max_duration,
                &mut warned,
                turn_started,
                Some(summary),
                REPEAT_WRAP_UP_GUIDANCE,
                "repeated_tool_call",
                "(stopped: repeated identical tool calls)",
            );
        }

        // Snapshot before pushing assistant(tool_calls) so cancellation or
        // confirmation EOF rolls back unfinished tool turns cleanly.
        let round_checkpoint = messages.len();

        // Preserve leading prose and reasoning alongside structured calls; keep
        // content as `None` when empty so templates do not emit stray newlines.
        let clean_prose = output.unframed(parsed.text);
        let clean_prose = clean_prose.trim();
        let clean_reasoning = output.unframed(outcome.reasoning);
        let reasoning_content = (!clean_reasoning.trim().is_empty()).then_some(clean_reasoning);
        messages.push(Message {
            role: "assistant".to_string(),
            content: (!clean_prose.is_empty()).then(|| Value::String(clean_prose.to_string())),
            reasoning_content,
            ..Default::default()
        });

        let any_needs_confirm = parsed.calls.iter().any(|call| {
            call_needs_confirm(
                &call.function.name,
                agent.confirm,
                cli.yes,
                budgets.interactive,
            )
        });
        let has_mutating = parsed.calls.iter().any(|call| {
            ToolName::from_name(&call.function.name).is_some_and(ToolName::is_mutating)
                || mcp::is_mcp_tool_name(&call.function.name)
        });

        let mut cancelled_mid_tools = false;
        if any_needs_confirm || has_mutating {
            for call in &parsed.calls {
                if cancel.load(Ordering::SeqCst) {
                    cancelled_mid_tools = true;
                    break;
                }
                let call_summary = tools::format_call_summary(
                    &call.function.name,
                    call.function.arguments.as_ref(),
                );
                let gated = is_gated_tool(&call.function.name);
                let step = if agent.confirm {
                    run_interactive_confirm(
                        agent,
                        &call.function.name,
                        call.function.arguments.as_ref(),
                        &call_summary,
                        cancel,
                        &mut confirm,
                    )
                } else if cli.yes {
                    style::tool_call(&call_summary);
                    PromptStep::Result(
                        agent.execute_tool(&call.function.name, call.function.arguments.as_ref()),
                    )
                } else if gated && let Some(decide_url) = cli.decide_url.as_deref() {
                    match query_decide_gate(
                        decide_url,
                        &call.function.name,
                        call.function.arguments.as_ref(),
                        &agent.workdir,
                    ) {
                        Ok(score) if score >= f64::from(cli.decide_threshold) => {
                            style::decide_approved(&call_summary, score, cli.decide_threshold);
                            PromptStep::Result(agent.execute_tool(
                                &call.function.name,
                                call.function.arguments.as_ref(),
                            ))
                        }
                        Ok(score) => {
                            let reason = format!(
                                "decide score {score:.2} < {:.2} for `{}`",
                                cli.decide_threshold, call.function.name
                            );
                            style::warning(&reason);
                            if budgets.interactive {
                                run_interactive_confirm(
                                    agent,
                                    &call.function.name,
                                    call.function.arguments.as_ref(),
                                    &call_summary,
                                    cancel,
                                    &mut confirm,
                                )
                            } else {
                                PromptStep::Result(ToolResult::err(format!(
                                    "denied by decide gate: {reason}"
                                )))
                            }
                        }
                        Err(err) => {
                            style::warning(&format!(
                                "decide gate failed for `{}`: {err}",
                                call.function.name
                            ));
                            if budgets.interactive {
                                run_interactive_confirm(
                                    agent,
                                    &call.function.name,
                                    call.function.arguments.as_ref(),
                                    &call_summary,
                                    cancel,
                                    &mut confirm,
                                )
                            } else {
                                PromptStep::Result(ToolResult::err(format!(
                                    "denied by decide gate: {err}"
                                )))
                            }
                        }
                    }
                } else if call_needs_confirm(
                    &call.function.name,
                    agent.confirm,
                    cli.yes,
                    budgets.interactive,
                ) {
                    run_interactive_confirm(
                        agent,
                        &call.function.name,
                        call.function.arguments.as_ref(),
                        &call_summary,
                        cancel,
                        &mut confirm,
                    )
                } else {
                    style::tool_call(&call_summary);
                    PromptStep::Result(
                        agent.execute_tool(&call.function.name, call.function.arguments.as_ref()),
                    )
                };
                let result = match step {
                    PromptStep::Result(r) => r,
                    PromptStep::Cancelled => {
                        cancelled_mid_tools = true;
                        break;
                    }
                    PromptStep::Eof => {
                        messages.truncate(round_checkpoint);
                        style::warning("confirmation input closed (EOF); stopping tool loop");
                        return Err("confirmation input closed (EOF)".into());
                    }
                };
                if cancel.load(Ordering::SeqCst) {
                    cancelled_mid_tools = true;
                    break;
                }
                style::tool_result(&call.function.name, &result.brief, result.is_error);
                messages.push(Message {
                    role: "tool".to_string(),
                    content: Some(Value::String(result.output)),
                    name: call.function.name.clone(),
                    tool_call_id: call.id.clone(),
                    ..Default::default()
                });
            }
        } else if cancel.load(Ordering::SeqCst) {
            cancelled_mid_tools = true;
        } else {
            for call in &parsed.calls {
                let call_summary = tools::format_call_summary(
                    &call.function.name,
                    call.function.arguments.as_ref(),
                );
                style::tool_call(&call_summary);
            }
            let results = run_tool_round(&parsed.calls, cancel, tool_round_concurrency(), |call| {
                agent.execute_tool(&call.function.name, call.function.arguments.as_ref())
            });
            if let Some(results) = results {
                for (call, result) in parsed.calls.iter().zip(results) {
                    if cancel.load(Ordering::SeqCst) {
                        cancelled_mid_tools = true;
                        break;
                    }
                    style::tool_result(&call.function.name, &result.brief, result.is_error);
                    messages.push(Message {
                        role: "tool".to_string(),
                        content: Some(Value::String(result.output)),
                        name: call.function.name.clone(),
                        tool_call_id: call.id.clone(),
                        ..Default::default()
                    });
                }
            } else {
                cancelled_mid_tools = true;
            }
        }

        if cancelled_mid_tools {
            messages.truncate(round_checkpoint);
            if messages.last().is_some_and(|m| m.role == "tool") {
                messages.push(assistant_message("(cancelled)"));
            }
            summary.stop = Stop::Cancelled.label();
            summary.total_secs = turn_started.elapsed().as_secs_f64();
            output.summary(&summary, &loaded.name, seed);
            return Ok(AgentOutcome {
                stop_reason: summary.stop,
                summary,
            });
        }

        messages[round_checkpoint].tool_calls = parsed.calls;
        tool_rounds += 1;
        total = Some(summary);

        if agent.max_turns > 0 && tool_rounds >= agent.max_turns {
            style::warning(&format!(
                "reached --max-tool-turns ({}); requesting final answer without tools",
                agent.max_turns
            ));
            return finish_with_wrap_up(
                loaded,
                messages,
                media,
                cli,
                seed,
                stats_mode,
                cancel,
                deadline,
                budgets.max_duration,
                &mut warned,
                turn_started,
                total.take(),
                WRAP_UP_GUIDANCE,
                "turn_limit",
                "(stopped: reached tool turn limit)",
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn stop_for_budget(
    messages: &mut Vec<Message>,
    prev_summary: Option<RunSummary>,
    turn_started: Instant,
    stats_mode: Stats,
    model_name: &str,
    seed: i64,
    stop_reason: &'static str,
    fallback_msg: &str,
    warning_msg: &str,
) -> Result<AgentOutcome, Box<dyn std::error::Error>> {
    style::warning(warning_msg);
    if messages.last().is_some_and(|m| m.role == "tool") {
        messages.push(assistant_message(fallback_msg));
    }
    let mut summary = prev_summary.unwrap_or(RunSummary {
        gen_tps: 0.0,
        gen_tokens: 0,
        gen_secs: 0.0,
        prompt_tps: 0.0,
        prompt_tokens: 0,
        prompt_secs: 0.0,
        total_secs: 0.0,
        context: 0,
        thought_tokens: 0,
        context_limit: 0,
        stop: stop_reason,
        spec_rounds: 0,
        spec_drafted: 0,
        spec_accepted: 0,
    });
    summary.stop = stop_reason;
    summary.total_secs = turn_started.elapsed().as_secs_f64();
    let output = Output::detect().with_stats(stats_mode);
    output.summary(&summary, model_name, seed);
    Ok(AgentOutcome {
        summary,
        stop_reason,
    })
}

/// Returns only the prose outside suppressed tool-call blocks, including any
/// incomplete tool-call markup truncated by cancellation or a time budget.
fn strip_suppressed_tool_markup(raw: &str) -> String {
    let mut filter = mantle_app::tools::parse::ToolStreamFilter::new();
    let mut prose = filter.push(raw);
    prose.push_str(&filter.flush());
    prose
}

#[allow(clippy::too_many_arguments)]
fn finish_with_wrap_up(
    loaded: &mut Loaded,
    messages: &mut Vec<Message>,
    media: &MediaInput,
    cli: &RunArgs,
    seed: i64,
    stats_mode: Stats,
    cancel: &AtomicBool,
    deadline: Option<Instant>,
    max_duration: Option<Duration>,
    warned: &mut bool,
    turn_started: Instant,
    prev_summary: Option<RunSummary>,
    guidance: &str,
    stop_reason: &'static str,
    fallback_msg: &str,
) -> Result<AgentOutcome, Box<dyn std::error::Error>> {
    if let Some(limit) = max_duration
        && deadline.is_some_and(|dl| Instant::now() >= dl)
    {
        return stop_for_budget(
            messages,
            prev_summary,
            turn_started,
            stats_mode,
            &loaded.name,
            seed,
            "time_budget",
            "(stopped: time budget reached)",
            &format!(
                "reached --max-agent-secs ({}s); stopping wrap-up",
                limit.as_secs()
            ),
        );
    }
    let used_gen_tokens = prev_summary.as_ref().map_or(0, |s| s.gen_tokens);
    let steps = steps_for_round(cli.steps, used_gen_tokens);
    let rendered = with_tool_guidance(messages, guidance, |messages| {
        render_conversation_with_tools(loaded, messages, &[], cli, !*warned)
    })?;
    if rendered.warning.is_some() {
        *warned = true;
    }
    let mut output = Output::detect()
        .with_framing(&rendered.display.framing)
        .with_stats(stats_mode);
    let outcome = turn::stream_turn_with_deadline(
        loaded,
        &rendered,
        media,
        cli,
        steps,
        &mut output,
        cancel,
        deadline,
    )?;
    let answer = output.unframed(outcome.raw_answer);
    let mut final_summary = merge_summary(prev_summary, outcome.summary);
    let final_stop = match outcome.stopped {
        Stop::Cancelled => "cancelled",
        Stop::TimeBudget => {
            if let Some(limit) = max_duration {
                style::warning(&format!(
                    "reached --max-agent-secs ({}s); stopping wrap-up",
                    limit.as_secs()
                ));
            }
            "time_budget"
        }
        _ => stop_reason,
    };
    final_summary.stop = final_stop;
    final_summary.total_secs = turn_started.elapsed().as_secs_f64();
    if output.has_answered() {
        println!();
    }
    output.summary(&final_summary, &loaded.name, seed);
    if !answer.trim().is_empty() {
        messages.push(assistant_message(answer));
    } else if outcome.stopped == Stop::Cancelled {
        messages.push(assistant_message("(cancelled)"));
    } else if outcome.stopped == Stop::TimeBudget {
        messages.push(assistant_message("(stopped: time budget reached)"));
    } else {
        messages.push(assistant_message(fallback_msg));
    }
    Ok(AgentOutcome {
        summary: final_summary,
        stop_reason: final_stop,
    })
}

/// Bounded worker count for a parallel tool round.
fn tool_round_concurrency() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, 4)
}

/// Runs one parallel tool round through a bounded pool and returns results in
/// call order; `None` means cancellation was observed and the round must be
/// rolled back.
fn run_tool_round(
    calls: &[ToolCall],
    cancel: &AtomicBool,
    concurrency: usize,
    execute: impl Fn(&ToolCall) -> ToolResult + Sync,
) -> Option<Vec<ToolResult>> {
    if cancel.load(Ordering::SeqCst) {
        return None;
    }
    if calls.is_empty() {
        return Some(Vec::new());
    }
    // Identical read-only calls in one round cannot observe different state,
    // so run the first and reuse its result for the repeats.
    let mut canonical = vec![0usize; calls.len()];
    let mut unique: Vec<usize> = Vec::with_capacity(calls.len());
    for (index, call) in calls.iter().enumerate() {
        match calls[..index].iter().position(|other| {
            other.function.name == call.function.name
                && other.function.arguments == call.function.arguments
        }) {
            Some(first) => canonical[index] = canonical[first],
            None => {
                canonical[index] = unique.len();
                unique.push(index);
            }
        }
    }

    let workers = concurrency.clamp(1, unique.len());
    let next = AtomicUsize::new(0);
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::scope(|scope| {
        let unique = &unique;
        for _ in 0..workers {
            let sender = sender.clone();
            let next = &next;
            let execute = &execute;
            scope.spawn(move || {
                loop {
                    if cancel.load(Ordering::SeqCst) {
                        break;
                    }
                    let slot = next.fetch_add(1, Ordering::SeqCst);
                    if slot >= unique.len() {
                        break;
                    }
                    let result = execute(&calls[unique[slot]]);
                    if sender.send((slot, result)).is_err() {
                        break;
                    }
                }
            });
        }
    });
    drop(sender);
    let mut results: Vec<Option<ToolResult>> = vec![None; unique.len()];
    for (slot, result) in receiver {
        results[slot] = Some(result);
    }
    if cancel.load(Ordering::SeqCst) || results.iter().any(Option::is_none) {
        return None;
    }
    let results: Vec<ToolResult> = results
        .into_iter()
        .map(|r| r.expect("checked above"))
        .collect();
    Some(
        canonical
            .into_iter()
            .map(|slot| results[slot].clone())
            .collect(),
    )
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

fn with_tool_guidance<T>(
    messages: &mut Vec<Message>,
    guidance: &str,
    render: impl FnOnce(&[Message]) -> T,
) -> T {
    if guidance.is_empty() {
        return render(messages);
    }
    if let Some(first) = messages.first_mut()
        && first.role.eq_ignore_ascii_case("system")
    {
        return match &mut first.content {
            Some(Value::String(existing)) if !existing.contains(guidance) => {
                let len = existing.len();
                if len != 0 {
                    existing.push_str("\n\n");
                }
                existing.push_str(guidance);
                let result = render(messages);
                if let Some(Value::String(text)) = &mut messages[0].content {
                    text.truncate(len);
                }
                result
            }
            None | Some(Value::Null) => {
                let previous = first.content.replace(Value::String(guidance.to_string()));
                let result = render(messages);
                messages[0].content = previous;
                result
            }
            _ => render(messages),
        };
    }
    messages.insert(
        0,
        Message {
            role: "system".to_string(),
            content: Some(Value::String(guidance.to_string())),
            ..Default::default()
        },
    );
    let result = render(messages);
    messages.remove(0);
    result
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
        spec_rounds: prev.spec_rounds + next.spec_rounds,
        spec_drafted: prev.spec_drafted + next.spec_drafted,
        spec_accepted: prev.spec_accepted + next.spec_accepted,
    }
}

/// Returns a strict opening-line prefix of a bulky tool output so trimming its
/// body yields a pure token deletion eligible for RoPE-shifted KV splicing.
fn compact_tool_output_prefix(text: &str) -> Option<String> {
    if text.len() <= COMPACT_MIN_CHARS {
        return None;
    }
    let limit = text.floor_char_boundary(COMPACT_KEEP_HEAD_CHARS.min(text.len()));
    let kept = match text[..limit].find('\n') {
        Some(nl) => &text[..=nl],
        None => "",
    };
    (kept.len() < text.len()).then(|| kept.to_string())
}

/// Returns `(cut_start, cut_end)` when `after` is obtained by deleting a single
/// contiguous token span `[cut_start, cut_end)` from `before`.
fn find_pure_deletion(before: &[i32], after: &[i32]) -> Option<(usize, usize)> {
    if after.len() >= before.len() {
        return None;
    }
    let cut_start = before
        .iter()
        .zip(after.iter())
        .take_while(|(a, b)| a == b)
        .count();
    let suffix = before[cut_start..]
        .iter()
        .rev()
        .zip(after[cut_start..].iter().rev())
        .take_while(|(a, b)| a == b)
        .count();
    if cut_start + suffix != after.len() {
        return None;
    }
    let cut_end = before.len() - suffix;
    (cut_start < cut_end).then_some((cut_start, cut_end))
}

fn can_splice_cached(cached: &[i32], before: &[i32], cut_start: usize, cut_end: usize) -> bool {
    if cut_start < mantle_engine::kv::MIN_EXCISE_SINK_TOKENS || cut_start >= cut_end {
        return false;
    }
    let match_len = cached
        .iter()
        .zip(before.iter())
        .take_while(|(a, b)| a == b)
        .count();
    // Only splice when `cut_end` sits strictly before the shared cached prefix
    // end so there is a real surviving tail `[cut_end, match_len)` to preserve;
    // otherwise plain rewind to `cut_start` already avoids tail recomputation.
    cut_end < match_len
}

/// Finds the oldest digested `tool` message (strictly before the most recent
/// assistant turn) that still has a bulky body worth excising.
fn next_compaction_candidate(messages: &[Message]) -> Option<(usize, String)> {
    let last_assistant = messages.iter().rposition(|m| m.role == "assistant")?;
    for (idx, msg) in messages[..last_assistant].iter().enumerate() {
        if msg.role != "tool" {
            continue;
        }
        let Some(Value::String(text)) = &msg.content else {
            continue;
        };
        if let Some(kept) = compact_tool_output_prefix(text) {
            return Some((idx, kept));
        }
    }
    None
}

/// Compacts already-digested bulky tool outputs when the rendered conversation
/// approaches the context limit (or after `Stop::Context` when `force` is set).
///
/// Uses zero-recompute RoPE-shifted KV splicing (`Turns::excise_range`) when
/// the edit is a pure token deletion inside the live KV cache, falling back
/// cleanly to standard checkpoint rewind + tail re-prefill otherwise.
#[allow(clippy::too_many_arguments)]
fn compact_if_needed(
    loaded: &mut Loaded,
    messages: &mut Vec<Message>,
    tool_defs: &[Value],
    guidance: &str,
    cli: &RunArgs,
    warned: &mut bool,
    initial_rendered: &crate::RenderedPrompt,
    compactions: &mut usize,
    force: bool,
) -> Result<Option<crate::RenderedPrompt>, Box<dyn std::error::Error>> {
    let limit = loaded.turns.context_limit();
    if limit == 0 || *compactions >= MAX_COMPACTIONS_PER_TURN {
        return Ok(None);
    }
    let Ok(mut cur_tokens) = loaded.turns.encode_prompt(&initial_rendered.text) else {
        return Ok(None);
    };
    let reserve = (limit / 8).clamp(64, 512).min(limit / 2);
    if !force && cur_tokens.len() + reserve <= limit {
        return Ok(None);
    }

    let mut latest_rendered: Option<crate::RenderedPrompt> = None;
    let mut forced_once = false;
    while *compactions < MAX_COMPACTIONS_PER_TURN
        && (cur_tokens.len() + reserve > limit || (force && !forced_once))
    {
        let Some((idx, kept)) = next_compaction_candidate(messages) else {
            break;
        };
        let prev_content = messages[idx].content.replace(Value::String(kept));
        let next_rendered = with_tool_guidance(messages, guidance, |messages| {
            render_conversation_with_tools(loaded, messages, tool_defs, cli, !*warned)
        })?;
        if next_rendered.warning.is_some() {
            *warned = true;
        }
        let Ok(next_tokens) = loaded.turns.encode_prompt(&next_rendered.text) else {
            messages[idx].content = prev_content;
            break;
        };
        if next_tokens.len() >= cur_tokens.len() {
            messages[idx].content = prev_content;
            break;
        }
        let freed = cur_tokens.len() - next_tokens.len();
        let spliced = find_pure_deletion(&cur_tokens, &next_tokens)
            .filter(|&(cs, ce)| {
                can_splice_cached(loaded.turns.context_tokens(), &cur_tokens, cs, ce)
            })
            .is_some_and(|(cs, ce)| loaded.turns.excise_range(cs, ce));
        if spliced {
            style::notice(&format!(
                "compacted tool output: excised {freed} tokens via RoPE-shifted KV splice"
            ));
        } else {
            style::notice(&format!(
                "compacted tool output: freed {freed} tokens (re-prefilling compacted tail)"
            ));
        }
        cur_tokens = next_tokens;
        latest_rendered = Some(next_rendered);
        *compactions += 1;
        forced_once = true;
    }
    Ok(latest_rendered)
}

#[cfg(test)]
pub(crate) mod tests {
    use std::collections::VecDeque;
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use mantle_app::template::ToolCallFunction;
    use mantle_engine::generate::Stats as GenStats;
    use mantle_engine::session::TurnResult;
    use mantle_tokenizer::Tokenizer;

    use super::*;
    use crate::turn::{Ran, Turns};

    #[derive(Clone, Default)]
    pub(crate) struct TurnLog {
        pub prompts: Vec<String>,
        pub steps: Vec<i64>,
        pub media_images: Vec<usize>,
    }

    pub(crate) struct ScriptedStep {
        pub reply: Result<String, String>,
        pub tokens_generated: usize,
        pub cancelled: bool,
        pub capped: bool,
    }

    impl ScriptedStep {
        pub(crate) fn ok(reply: impl Into<String>) -> Self {
            Self {
                reply: Ok(reply.into()),
                tokens_generated: 5,
                cancelled: false,
                capped: false,
            }
        }

        pub(crate) fn err(msg: impl Into<String>) -> Self {
            Self {
                reply: Err(msg.into()),
                tokens_generated: 0,
                cancelled: false,
                capped: false,
            }
        }
    }

    struct ScriptedTurns {
        steps_queue: VecDeque<ScriptedStep>,
        log: Arc<Mutex<TurnLog>>,
    }

    impl Turns for ScriptedTurns {
        fn turn(
            &mut self,
            prompt: &str,
            media: &MediaInput,
            steps: i64,
            cancel: &AtomicBool,
            stream: &mut dyn FnMut(&str),
        ) -> Result<Ran, String> {
            {
                let mut log = self.log.lock().expect("lock");
                log.prompts.push(prompt.to_string());
                log.steps.push(steps);
                log.media_images.push(media.images.len());
            }
            let step = self
                .steps_queue
                .pop_front()
                .ok_or_else(|| "no more scripted replies".to_string())?;
            let reply = step.reply?;
            stream(&reply);
            let cancelled = step.cancelled || cancel.load(Ordering::SeqCst);
            let reported_steps = if step.capped {
                step.tokens_generated as i64
            } else {
                steps
            };
            Ok(Ran {
                result: TurnResult {
                    generated_text: reply,
                    tokens: vec![1; 10],
                    stats: GenStats {
                        prompt_tokens: 5,
                        tokens_generated: step.tokens_generated,
                        prompt_duration: Duration::from_millis(10),
                        generation_duration: Duration::from_millis(20),
                        cancelled,
                        spec_rounds: 0,
                        spec_drafted: 0,
                        spec_accepted: 0,
                    },
                },
                prompt_len: 5,
                steps: reported_steps,
                capped: step.capped,
            })
        }

        fn set_sampler(&mut self, _sampler: mantle_decoding::sampler::Sampler) {}
        fn prefill_logits(&mut self, _tokens: &[i32]) -> Result<(Vec<f32>, usize), String> {
            Err("scripted turns do not support prefill_logits".to_string())
        }
        fn reset(&mut self) {}
        fn context_limit(&self) -> usize {
            4096
        }
        fn prefill_fallback(&self) -> Option<String> {
            None
        }
    }

    pub(crate) fn mock_loaded_steps(steps: Vec<ScriptedStep>) -> (Loaded, Arc<Mutex<TurnLog>>) {
        let tok_json = br#"{"version":"1.0","model":{"type":"BPE","vocab":{"a":0,"<|im_end|>":1},"merges":[]},"added_tokens":[{"id":1,"content":"<|im_end|>","special":true}]}"#;
        let tok_cfg = br#"{"eos_token":"<|im_end|>"}"#;
        let tokenizer = Arc::new(Tokenizer::from_slices(tok_json, tok_cfg).expect("tokenizer"));
        let log = Arc::new(Mutex::new(TurnLog::default()));
        let loaded = Loaded {
            turns: Box::new(ScriptedTurns {
                steps_queue: steps.into_iter().collect(),
                log: Arc::clone(&log),
            }),
            profile: None,
            tokenizer,
            gen_defaults: mantle_decoding::gen_config::GenDefaults::default(),
            tok_cfg: tok_cfg.to_vec(),
            hf_cfg: Vec::new(),
            arch: "qwen3".to_string(),
            path: PathBuf::from("mock.mcf"),
            name: "mock".to_string(),
            backend: "cpu",
            stop_tokens: Vec::new(),
            draft_model: None,
            specache: None,
            residency: None,
            d1: None,
        };
        (loaded, log)
    }

    fn mock_loaded(replies: Vec<&str>) -> (Loaded, Arc<Mutex<TurnLog>>) {
        mock_loaded_steps(replies.into_iter().map(ScriptedStep::ok).collect())
    }

    fn temp_workspace(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("mantle-agent-{label}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        dir
    }

    fn read_only_agent(workdir: PathBuf, max_turns: usize, confirm: bool) -> AgentConfig {
        AgentConfig {
            tools: ToolSet::read_only(),
            workdir,
            max_turns,
            confirm,
            mcp: None,
        }
    }

    #[test]
    fn guidance_is_transient_even_on_render_error() {
        let mut messages = vec![crate::user_message("hi", &MediaInput::default())];
        let error: Result<(), &str> = with_tool_guidance(&mut messages, "tools", |input| {
            assert_eq!(input[0].text(), Some("tools"));
            Err("failed")
        });
        assert!(error.is_err());
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].text(), Some("hi"));

        crate::add_system(&mut messages, Some("original"));
        with_tool_guidance(&mut messages, "tools", |input| {
            assert_eq!(input[0].text(), Some("original\n\ntools"));
        });
        assert_eq!(messages[0].text(), Some("original"));
        messages[0].content = Some(Value::Null);
        with_tool_guidance(&mut messages, "tools", |input| {
            assert_eq!(input[0].text(), Some("tools"));
        });
        assert_eq!(messages[0].content, Some(Value::Null));
    }

    #[test]
    fn agent_loop_executes_tool_and_returns_final_answer() {
        let dir = temp_workspace("basic");
        std::fs::write(dir.join("note.txt"), "hello from workspace\n").expect("write");

        let (mut loaded, _) = mock_loaded(vec![
            "<tool_call>\n{\"name\": \"read\", \"arguments\": {\"path\": \"note.txt\"}}\n</tool_call>",
            "The file says: hello from workspace.",
        ]);
        let cli = crate::turn::tests::run_args(&["-q"]);
        let agent = read_only_agent(dir.clone(), 4, false);
        let cancel = AtomicBool::new(false);
        let mut messages = vec![crate::user_message("Read note.txt", &MediaInput::default())];
        let outcome = run_turn_with_hooks(
            &mut loaded,
            &mut messages,
            &MediaInput::default(),
            &cli,
            1,
            &agent,
            Stats::Off,
            &cancel,
            |_| ConfirmOutcome::Yes,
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

    fn make_call(id: &str, name: &str) -> ToolCall {
        ToolCall {
            id: id.to_string(),
            call_type: "function".to_string(),
            function: ToolCallFunction {
                name: name.to_string(),
                arguments: None,
            },
        }
    }

    #[test]
    fn multiple_tool_calls_in_one_round_execute_in_order() {
        let dir = temp_workspace("multi");
        std::fs::write(dir.join("a.txt"), "alpha\n").expect("write");
        std::fs::write(dir.join("b.txt"), "beta\n").expect("write");
        std::fs::write(dir.join("c.txt"), "gamma\n").expect("write");

        let reply = concat!(
            "<tool_call>\n",
            "{\"name\": \"read\", \"arguments\": {\"path\": \"a.txt\"}}\n",
            "{\"name\": \"read\", \"arguments\": {\"path\": \"b.txt\"}}\n",
            "{\"name\": \"read\", \"arguments\": {\"path\": \"c.txt\"}}\n",
            "</tool_call>"
        );
        let (mut loaded, _) = mock_loaded(vec![reply, "All three files read."]);
        let cli = crate::turn::tests::run_args(&["-q"]);
        let agent = read_only_agent(dir.clone(), 4, false);
        let cancel = AtomicBool::new(false);
        let mut messages = vec![crate::user_message(
            "Read all files",
            &MediaInput::default(),
        )];
        run_turn_with_hooks(
            &mut loaded,
            &mut messages,
            &MediaInput::default(),
            &cli,
            1,
            &agent,
            Stats::Off,
            &cancel,
            |_| ConfirmOutcome::Yes,
        )
        .expect("agent turn");

        let roles: Vec<&str> = messages.iter().map(|m| m.role.as_str()).collect();
        assert_eq!(
            roles,
            ["user", "assistant", "tool", "tool", "tool", "assistant"]
        );
        assert_eq!(messages[1].tool_calls.len(), 3);
        let expected = [("call_1", "alpha"), ("call_2", "beta"), ("call_3", "gamma")];
        for (idx, (id, content)) in expected.into_iter().enumerate() {
            let tool = &messages[2 + idx];
            assert_eq!(tool.name, "read");
            assert_eq!(tool.tool_call_id, id);
            assert_eq!(tool.text(), Some(content));
        }
        assert_eq!(messages[5].text(), Some("All three files read."));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn tool_round_runs_independent_calls_concurrently_and_returns_call_order() {
        let calls: Vec<ToolCall> = ["a", "b", "c", "d"]
            .into_iter()
            .enumerate()
            .map(|(i, name)| make_call(&format!("call_{}", i + 1), name))
            .collect();
        let starts = Mutex::new(Vec::new());
        let finished = Mutex::new(Vec::new());
        let cancel = AtomicBool::new(false);
        // Descending durations make completion order the reverse of call order,
        // so a scheduler that returned completion order would fail the check.
        let durations = [400u64, 300, 200, 100];
        let started = Instant::now();
        let results = run_tool_round(&calls, &cancel, 4, |call| {
            let idx = call.function.name.as_bytes()[0] as usize - b'a' as usize;
            starts.lock().expect("lock").push(Instant::now());
            std::thread::sleep(Duration::from_millis(durations[idx]));
            finished
                .lock()
                .expect("lock")
                .push(call.function.name.clone());
            ToolResult::ok(call.function.name.clone(), "ok")
        })
        .expect("round completes");
        let elapsed = started.elapsed();

        let order: Vec<&str> = results.iter().map(|r| r.output.as_str()).collect();
        assert_eq!(order, ["a", "b", "c", "d"]);
        assert_eq!(starts.lock().expect("lock").len(), 4);
        let finish_order = finished.lock().expect("lock").clone();
        assert_eq!(
            finish_order,
            ["d", "c", "b", "a"],
            "calls should overlap and finish out of call order"
        );
        assert!(
            elapsed < Duration::from_millis(800),
            "calls summing to 1000ms should overlap, took {elapsed:?}"
        );
    }

    #[test]
    fn tool_round_stays_within_its_worker_bound() {
        let calls: Vec<ToolCall> = (1..=6)
            .map(|i| make_call(&format!("call_{i}"), "ls"))
            .collect();
        let cancel = AtomicBool::new(false);
        let in_flight = AtomicUsize::new(0);
        let peak = AtomicUsize::new(0);
        let started = Instant::now();
        let results = run_tool_round(&calls, &cancel, 2, |call| {
            let now = in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            peak.fetch_max(now, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(70));
            in_flight.fetch_sub(1, Ordering::SeqCst);
            ToolResult::ok(call.function.name.clone(), "ok")
        })
        .expect("round completes");
        assert_eq!(results.len(), 6);
        assert!(
            peak.load(Ordering::SeqCst) <= 2,
            "pool exceeded its worker bound"
        );
        assert!(
            started.elapsed() < Duration::from_millis(380),
            "6 x 70ms over 2 workers should overlap (serial 420ms)"
        );
    }

    #[test]
    fn tool_round_executes_identical_calls_once_and_reuses_the_result() {
        let calls: Vec<ToolCall> = ["a", "a", "b"]
            .into_iter()
            .map(|name| make_call("call_x", name))
            .collect();
        let cancel = AtomicBool::new(false);
        let ran = AtomicUsize::new(0);
        let results = run_tool_round(&calls, &cancel, 4, |call| {
            ran.fetch_add(1, Ordering::SeqCst);
            ToolResult::ok(format!("out-{}", call.function.name), "ok")
        })
        .expect("round completes");
        assert_eq!(ran.load(Ordering::SeqCst), 2, "duplicate ran twice");
        let outputs: Vec<&str> = results.iter().map(|r| r.output.as_str()).collect();
        assert_eq!(outputs, ["out-a", "out-a", "out-b"]);
    }

    #[test]
    fn tool_round_honours_cancellation() {
        let calls: Vec<ToolCall> = (1..=4)
            .map(|i| make_call(&format!("call_{i}"), "ls"))
            .collect();

        let cancelled_before = AtomicBool::new(true);
        let results = run_tool_round(&calls, &cancelled_before, 4, |_| {
            panic!("cancelled round must not execute calls")
        });
        assert!(results.is_none());

        let cancel = AtomicBool::new(false);
        let ran = AtomicUsize::new(0);
        let results = run_tool_round(&calls, &cancel, 2, |call| {
            ran.fetch_add(1, Ordering::SeqCst);
            cancel.store(true, Ordering::SeqCst);
            ToolResult::ok(call.function.name.clone(), "ok")
        });
        assert!(results.is_none());
        let ran = ran.load(Ordering::SeqCst);
        assert!(ran >= 1, "expected at least one in-flight call to finish");
        assert!(ran < calls.len(), "cancel should stop further dispatch");
    }

    #[test]
    fn confirm_mode_prompts_for_each_call_in_order() {
        let dir = temp_workspace("confirm-order");
        std::fs::write(dir.join("a.txt"), "alpha\n").expect("write");
        std::fs::write(dir.join("b.txt"), "beta\n").expect("write");

        let reply = concat!(
            "<tool_call>\n",
            "{\"name\": \"read\", \"arguments\": {\"path\": \"a.txt\"}}\n",
            "{\"name\": \"read\", \"arguments\": {\"path\": \"b.txt\"}}\n",
            "</tool_call>"
        );
        let (mut loaded, _) = mock_loaded(vec![reply, "Done."]);
        let cli = crate::turn::tests::run_args(&["-q"]);
        let agent = read_only_agent(dir.clone(), 4, true);
        let cancel = AtomicBool::new(false);
        let mut prompts = Vec::new();
        let mut messages = vec![crate::user_message("Read both", &MediaInput::default())];
        run_turn_with_hooks(
            &mut loaded,
            &mut messages,
            &MediaInput::default(),
            &cli,
            1,
            &agent,
            Stats::Off,
            &cancel,
            |summary| {
                prompts.push(summary.to_string());
                ConfirmOutcome::Yes
            },
        )
        .expect("agent turn");

        assert_eq!(prompts, ["read a.txt", "read b.txt"]);
        let roles: Vec<&str> = messages.iter().map(|m| m.role.as_str()).collect();
        assert_eq!(roles, ["user", "assistant", "tool", "tool", "assistant"]);
        assert_eq!(messages[1].tool_calls.len(), 2);
        assert_eq!(messages[2].name, "read");
        assert_eq!(messages[2].tool_call_id, "call_1");
        assert_eq!(messages[2].text(), Some("alpha"));
        assert_eq!(messages[3].name, "read");
        assert_eq!(messages[3].tool_call_id, "call_2");
        assert_eq!(messages[3].text(), Some("beta"));
        assert_eq!(messages[4].text(), Some("Done."));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn confirm_decline_returns_error_message_to_model() {
        let dir = temp_workspace("decline");
        let (mut loaded, _) = mock_loaded(vec![
            "<tool_call>\n<function=ls>\n</function>\n</tool_call>",
            "Understood, skipping ls.",
        ]);
        let cli = crate::turn::tests::run_args(&["-q"]);
        let agent = read_only_agent(dir.clone(), 4, true);
        let cancel = AtomicBool::new(false);
        let mut messages = vec![crate::user_message("List files", &MediaInput::default())];
        run_turn_with_hooks(
            &mut loaded,
            &mut messages,
            &MediaInput::default(),
            &cli,
            1,
            &agent,
            Stats::Off,
            &cancel,
            |_| ConfirmOutcome::No,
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
    fn confirm_eof_aborts_cleanly_without_looping() {
        let dir = temp_workspace("eof");
        let (mut loaded, log) = mock_loaded(vec![
            "<tool_call>\n{\"name\": \"ls\", \"arguments\": {}}\n</tool_call>",
            "Should never reach round 2.",
        ]);
        let cli = crate::turn::tests::run_args(&["-q"]);
        let agent = read_only_agent(dir.clone(), 4, true);
        let cancel = AtomicBool::new(false);
        let mut messages = vec![crate::user_message("List files", &MediaInput::default())];
        let err = run_turn_with_hooks(
            &mut loaded,
            &mut messages,
            &MediaInput::default(),
            &cli,
            1,
            &agent,
            Stats::Off,
            &cancel,
            |_| ConfirmOutcome::Eof,
        )
        .err()
        .expect("EOF should abort with error");
        assert!(err.to_string().contains("EOF"), "{err}");
        assert_eq!(log.lock().expect("lock").prompts.len(), 1);
        let roles: Vec<&str> = messages.iter().map(|m| m.role.as_str()).collect();
        assert_eq!(roles, ["user"], "dangling tool_calls rolled back");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn confirm_cancelled_stops_turn_and_rolls_back_tool_call() {
        let dir = temp_workspace("confirm_cancel");
        let (mut loaded, log) = mock_loaded(vec![
            "<tool_call>\n{\"name\": \"ls\", \"arguments\": {}}\n</tool_call>",
            "Should never reach round 2.",
        ]);
        let cli = crate::turn::tests::run_args(&["-q"]);
        let agent = read_only_agent(dir.clone(), 4, true);
        let cancel = AtomicBool::new(false);
        let mut messages = vec![crate::user_message("List files", &MediaInput::default())];
        let outcome = run_turn_with_hooks(
            &mut loaded,
            &mut messages,
            &MediaInput::default(),
            &cli,
            1,
            &agent,
            Stats::Off,
            &cancel,
            |_| ConfirmOutcome::Cancelled,
        )
        .expect("cancel should return cleanly");
        assert_eq!(outcome.stop_reason, "cancelled");
        assert_eq!(log.lock().expect("lock").prompts.len(), 1);
        let roles: Vec<&str> = messages.iter().map(|m| m.role.as_str()).collect();
        assert_eq!(roles, ["user"], "dangling tool_calls rolled back");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn max_tool_turns_stops_infinite_loop() {
        let dir = temp_workspace("cap");
        let (mut loaded, log) = mock_loaded(vec![
            "<tool_call>\n{\"name\": \"ls\", \"arguments\": {}}\n</tool_call>",
            "<tool_call>\n{\"name\": \"ls\", \"arguments\": {}}\n</tool_call>",
            "Here is the final answer from gathered results.",
        ]);
        let cli = crate::turn::tests::run_args(&["-q"]);
        let agent = read_only_agent(dir.clone(), 2, false);
        let cancel = AtomicBool::new(false);
        let mut messages = vec![crate::user_message("Loop", &MediaInput::default())];
        run_turn_with_hooks(
            &mut loaded,
            &mut messages,
            &MediaInput::default(),
            &cli,
            1,
            &agent,
            Stats::Off,
            &cancel,
            |_| ConfirmOutcome::Yes,
        )
        .expect("agent turn");

        let roles: Vec<&str> = messages.iter().map(|m| m.role.as_str()).collect();
        assert_eq!(
            roles,
            [
                "user",
                "assistant",
                "tool",
                "assistant",
                "tool",
                "assistant"
            ]
        );
        assert_eq!(
            messages[5].text(),
            Some("Here is the final answer from gathered results.")
        );

        let prompts = &log.lock().expect("lock").prompts;
        assert_eq!(prompts.len(), 3, "two tool rounds plus one wrap-up turn");
        assert!(
            prompts[2].contains("tool-call turn limit"),
            "wrap-up prompt explains the limit: {}",
            prompts[2]
        );
        assert!(
            !prompts[2].contains("<tools>"),
            "wrap-up prompt omits tool declarations: {}",
            prompts[2]
        );

        // Turn 2 must pass Mistral 3 user/assistant alternation without error.
        let mut turn2 = messages.clone();
        turn2.push(crate::user_message(
            "Follow-up question",
            &MediaInput::default(),
        ));
        let opts = mantle_app::template::RenderOptions {
            arch: "mistral3",
            eos_token: "</s>",
            add_generation_prompt: true,
            messages: &turn2,
            today: Some("2026-01-01"),
            ..Default::default()
        };
        let rendered = mantle_app::template::render(&opts).expect("mistral3 turn 2 must render");
        assert!(rendered.matched);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn max_tool_turns_empty_wrap_up_uses_fallback_assistant_message() {
        let dir = temp_workspace("cap-empty");
        let (mut loaded, _) = mock_loaded(vec![
            "<tool_call>\n{\"name\": \"ls\", \"arguments\": {}}\n</tool_call>",
            "   ",
        ]);
        let cli = crate::turn::tests::run_args(&["-q"]);
        let agent = read_only_agent(dir.clone(), 1, false);
        let cancel = AtomicBool::new(false);
        let mut messages = vec![crate::user_message("Loop", &MediaInput::default())];
        run_turn_with_hooks(
            &mut loaded,
            &mut messages,
            &MediaInput::default(),
            &cli,
            1,
            &agent,
            Stats::Off,
            &cancel,
            |_| ConfirmOutcome::Yes,
        )
        .expect("agent turn");

        let roles: Vec<&str> = messages.iter().map(|m| m.role.as_str()).collect();
        assert_eq!(roles, ["user", "assistant", "tool", "assistant"]);
        assert_eq!(
            messages[3].text(),
            Some("(stopped: reached tool turn limit)")
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn prose_mentioning_tool_call_marker_is_preserved_in_full() {
        let dir = temp_workspace("prose-marker");
        let reply = "Use <tool_call> tags when invoking functions in XML.";
        let (mut loaded, _) = mock_loaded(vec![reply]);
        let cli = crate::turn::tests::run_args(&["-q"]);
        let agent = read_only_agent(dir.clone(), 4, false);
        let cancel = AtomicBool::new(false);
        let mut messages = vec![crate::user_message(
            "Explain syntax",
            &MediaInput::default(),
        )];
        run_turn_with_hooks(
            &mut loaded,
            &mut messages,
            &MediaInput::default(),
            &cli,
            1,
            &agent,
            Stats::Off,
            &cancel,
            |_| ConfirmOutcome::Yes,
        )
        .expect("agent turn");

        let roles: Vec<&str> = messages.iter().map(|m| m.role.as_str()).collect();
        assert_eq!(roles, ["user", "assistant"]);
        assert_eq!(messages[1].text(), Some(reply));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn reasoning_content_is_preserved_on_assistant_tool_call_turns() {
        let dir = temp_workspace("reasoning");
        std::fs::write(dir.join("note.txt"), "ok\n").expect("write");
        let (mut loaded, _) = mock_loaded(vec![
            "<think>Need to inspect note.txt first.</think><tool_call>\n{\"name\": \"read\", \"arguments\": {\"path\": \"note.txt\"}}\n</tool_call>",
            "Done.",
        ]);
        let cli = crate::turn::tests::run_args(&["-q"]);
        let agent = read_only_agent(dir.clone(), 4, false);
        let cancel = AtomicBool::new(false);
        let mut messages = vec![crate::user_message("Check note", &MediaInput::default())];
        run_turn_with_hooks(
            &mut loaded,
            &mut messages,
            &MediaInput::default(),
            &cli,
            1,
            &agent,
            Stats::Off,
            &cancel,
            |_| ConfirmOutcome::Yes,
        )
        .expect("agent turn");

        assert_eq!(
            messages[1].reasoning_content.as_deref(),
            Some("Need to inspect note.txt first.")
        );
        assert_eq!(messages[1].tool_calls.len(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn unclosed_think_turn_preserves_reasoning_in_chat_history() {
        let (mut loaded, _) = mock_loaded(vec!["<think>Working through the steps without closing"]);
        let cli = crate::turn::tests::run_args(&["-q"]);
        let agent = AgentConfig {
            tools: ToolSet::none(),
            workdir: PathBuf::from("."),
            max_turns: 0,
            confirm: false,
            mcp: None,
        };
        let cancel = AtomicBool::new(false);
        let mut messages = vec![crate::user_message("Explain", &MediaInput::default())];
        run_turn_with_hooks(
            &mut loaded,
            &mut messages,
            &MediaInput::default(),
            &cli,
            1,
            &agent,
            Stats::Off,
            &cancel,
            |_| ConfirmOutcome::Yes,
        )
        .expect("chat turn");

        assert_eq!(messages.len(), 2);
        assert_eq!(messages[1].role, "assistant");
        assert_eq!(
            messages[1].reasoning_content.as_deref(),
            Some("Working through the steps without closing")
        );
    }

    #[test]
    fn stop_cancelled_skips_empty_assistant_and_does_not_run_tools() {
        let dir = temp_workspace("cancelled");
        let (mut loaded, _) = mock_loaded_steps(vec![ScriptedStep {
            reply: Ok("<tool_call>\n{\"name\": \"ls\", \"arguments\": {}}\n</tool_call>".into()),
            tokens_generated: 3,
            cancelled: true,
            capped: false,
        }]);
        let cli = crate::turn::tests::run_args(&["-q"]);
        let agent = read_only_agent(dir.clone(), 4, false);
        let cancel = AtomicBool::new(false);
        let mut messages = vec![crate::user_message("List files", &MediaInput::default())];
        let outcome = run_turn_with_hooks(
            &mut loaded,
            &mut messages,
            &MediaInput::default(),
            &cli,
            1,
            &agent,
            Stats::Off,
            &cancel,
            |_| ConfirmOutcome::Yes,
        )
        .expect("cancelled turn");
        assert_eq!(outcome.summary.stop, "cancelled");
        assert!(
            messages.iter().all(|m| m.role != "tool"),
            "cancelled turn must not execute tools"
        );

        // Empty cancelled reply must not push empty assistant("") in either path.
        let (mut loaded_empty, _) = mock_loaded_steps(vec![ScriptedStep {
            reply: Ok(String::new()),
            tokens_generated: 0,
            cancelled: true,
            capped: false,
        }]);
        let mut msgs_agent = vec![crate::user_message("Hi", &MediaInput::default())];
        run_turn_with_hooks(
            &mut loaded_empty,
            &mut msgs_agent,
            &MediaInput::default(),
            &cli,
            1,
            &agent,
            Stats::Off,
            &cancel,
            |_| ConfirmOutcome::Yes,
        )
        .expect("cancelled empty agent");
        assert_eq!(
            msgs_agent.len(),
            1,
            "no empty assistant pushed in agent mode"
        );

        let (mut loaded_plain, _) = mock_loaded_steps(vec![ScriptedStep {
            reply: Ok(String::new()),
            tokens_generated: 0,
            cancelled: true,
            capped: false,
        }]);
        let plain_agent = AgentConfig {
            tools: ToolSet::none(),
            workdir: dir.clone(),
            max_turns: 4,
            confirm: false,
            mcp: None,
        };
        let mut msgs_plain = vec![crate::user_message("Hi", &MediaInput::default())];
        run_turn_with_hooks(
            &mut loaded_plain,
            &mut msgs_plain,
            &MediaInput::default(),
            &cli,
            1,
            &plain_agent,
            Stats::Off,
            &cancel,
            |_| ConfirmOutcome::Yes,
        )
        .expect("cancelled empty plain");
        assert_eq!(
            msgs_plain.len(),
            1,
            "no empty assistant pushed in plain mode"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn stop_context_does_not_execute_truncated_tool_call() {
        let dir = temp_workspace("context");
        let (mut loaded, _) = mock_loaded_steps(vec![ScriptedStep {
            reply: Ok("<tool_call>\n{\"name\": \"ls\", \"arguments\": {}}\n</tool_call>".into()),
            tokens_generated: 5,
            cancelled: false,
            capped: true,
        }]);
        let cli = crate::turn::tests::run_args(&["-q"]);
        let agent = read_only_agent(dir.clone(), 4, false);
        let cancel = AtomicBool::new(false);
        let mut messages = vec![crate::user_message("List", &MediaInput::default())];
        let outcome = run_turn_with_hooks(
            &mut loaded,
            &mut messages,
            &MediaInput::default(),
            &cli,
            1,
            &agent,
            Stats::Off,
            &cancel,
            |_| ConfirmOutcome::Yes,
        )
        .expect("context stop");
        assert_eq!(outcome.summary.stop, "context_limit");
        assert_eq!(outcome.stop_reason, "context_limit");
        assert!(messages.iter().all(|m| m.role != "tool"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cancel_during_tool_confirm_rolls_back_unfinished_round() {
        let dir = temp_workspace("cancel-tools");
        let (mut loaded, _) = mock_loaded(vec![
            "<tool_call>\n{\"name\": \"ls\", \"arguments\": {}}\n</tool_call>",
            "Should not reach round 2.",
        ]);
        let cli = crate::turn::tests::run_args(&["-q"]);
        let agent = read_only_agent(dir.clone(), 4, true);
        let cancel = AtomicBool::new(false);
        let mut messages = vec![crate::user_message("List", &MediaInput::default())];
        let outcome = run_turn_with_hooks(
            &mut loaded,
            &mut messages,
            &MediaInput::default(),
            &cli,
            1,
            &agent,
            Stats::Off,
            &cancel,
            |_| {
                cancel.store(true, Ordering::SeqCst);
                ConfirmOutcome::Eof
            },
        )
        .expect("cancel during confirm");
        assert_eq!(outcome.summary.stop, "cancelled");
        let roles: Vec<&str> = messages.iter().map(|m| m.role.as_str()).collect();
        assert_eq!(roles, ["user"]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn steps_flag_caps_total_generation_across_rounds() {
        let dir = temp_workspace("steps");
        let (mut loaded, log) = mock_loaded_steps(vec![
            ScriptedStep {
                reply: Ok(
                    "<tool_call>\n{\"name\": \"ls\", \"arguments\": {}}\n</tool_call>".into(),
                ),
                tokens_generated: 6,
                cancelled: false,
                capped: false,
            },
            ScriptedStep {
                reply: Ok(
                    "<tool_call>\n{\"name\": \"ls\", \"arguments\": {}}\n</tool_call>".into(),
                ),
                tokens_generated: 4,
                cancelled: false,
                capped: false,
            },
            ScriptedStep::ok("Should never run"),
        ]);
        let cli = crate::turn::tests::run_args(&["-q", "--steps", "10"]);
        let agent = read_only_agent(dir.clone(), 4, false);
        let cancel = AtomicBool::new(false);
        let mut messages = vec![crate::user_message("Loop", &MediaInput::default())];
        let outcome = run_turn_with_hooks(
            &mut loaded,
            &mut messages,
            &MediaInput::default(),
            &cli,
            1,
            &agent,
            Stats::Off,
            &cancel,
            |_| ConfirmOutcome::Yes,
        )
        .expect("steps capped");

        assert_eq!(log.lock().expect("lock").steps, [10, 4]);
        assert_eq!(outcome.summary.gen_tokens, 10);
        assert_eq!(outcome.summary.stop, "length");
        let roles: Vec<&str> = messages.iter().map(|m| m.role.as_str()).collect();
        assert_eq!(roles, ["user", "assistant", "tool", "assistant"]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn multimodal_media_is_preserved_across_tool_rounds() {
        let dir = temp_workspace("media");
        let (mut loaded, log) = mock_loaded(vec![
            "<tool_call>\n{\"name\": \"ls\", \"arguments\": {}}\n</tool_call>",
            "Described image after checking workspace.",
        ]);
        let cli = crate::turn::tests::run_args(&["-q"]);
        let agent = read_only_agent(dir.clone(), 4, false);
        let cancel = AtomicBool::new(false);
        let media = MediaInput {
            images: vec![vec![1, 2, 3]],
            ..MediaInput::default()
        };
        let mut messages = vec![crate::user_message("Inspect image and dir", &media)];
        run_turn_with_hooks(
            &mut loaded,
            &mut messages,
            &media,
            &cli,
            1,
            &agent,
            Stats::Off,
            &cancel,
            |_| ConfirmOutcome::Yes,
        )
        .expect("multimodal agent turn");

        assert_eq!(log.lock().expect("lock").media_images, [1, 1]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    struct CompactionTurns {
        steps_queue: VecDeque<ScriptedStep>,
        limit: usize,
        context: Vec<i32>,
        allow_excise: bool,
        excisions: Arc<Mutex<Vec<(usize, usize)>>>,
        log: Arc<Mutex<TurnLog>>,
    }

    impl CompactionTurns {
        fn encode_bytes(text: &str) -> Vec<i32> {
            text.bytes().map(i32::from).collect()
        }
    }

    impl Turns for CompactionTurns {
        fn turn(
            &mut self,
            prompt: &str,
            media: &MediaInput,
            steps: i64,
            cancel: &AtomicBool,
            stream: &mut dyn FnMut(&str),
        ) -> Result<Ran, String> {
            {
                let mut log = self.log.lock().expect("lock");
                log.prompts.push(prompt.to_string());
                log.steps.push(steps);
                log.media_images.push(media.images.len());
            }
            let prompt_ids = Self::encode_bytes(prompt);
            let step = self
                .steps_queue
                .pop_front()
                .ok_or_else(|| "no more scripted replies".to_string())?;
            let reply = step.reply?;
            stream(&reply);
            let mut all = prompt_ids.clone();
            all.extend(Self::encode_bytes(&reply));
            self.context = all.clone();
            let cancelled = step.cancelled || cancel.load(Ordering::SeqCst);
            let reported_steps = if step.capped {
                step.tokens_generated as i64
            } else {
                steps
            };
            Ok(Ran {
                result: TurnResult {
                    generated_text: reply,
                    tokens: all,
                    stats: GenStats {
                        prompt_tokens: prompt_ids.len(),
                        tokens_generated: step.tokens_generated,
                        prompt_duration: Duration::from_millis(10),
                        generation_duration: Duration::from_millis(20),
                        cancelled,
                        spec_rounds: 0,
                        spec_drafted: 0,
                        spec_accepted: 0,
                    },
                },
                prompt_len: prompt_ids.len(),
                steps: reported_steps,
                capped: step.capped,
            })
        }

        fn set_sampler(&mut self, _sampler: mantle_decoding::sampler::Sampler) {}
        fn prefill_logits(&mut self, _tokens: &[i32]) -> Result<(Vec<f32>, usize), String> {
            Ok((vec![0.0; 16], 0))
        }
        fn reset(&mut self) {
            self.context.clear();
        }
        fn context_limit(&self) -> usize {
            self.limit
        }
        fn context_tokens(&self) -> &[i32] {
            &self.context
        }
        fn encode_prompt(&self, prompt: &str) -> Result<Vec<i32>, String> {
            Ok(Self::encode_bytes(prompt))
        }
        fn excise_range(&mut self, cut_start: usize, cut_end: usize) -> bool {
            if !self.allow_excise
                || cut_start < 4
                || cut_start >= cut_end
                || cut_end > self.context.len()
            {
                return false;
            }
            self.excisions
                .lock()
                .expect("lock")
                .push((cut_start, cut_end));
            self.context.drain(cut_start..cut_end);
            true
        }
        fn prefill_fallback(&self) -> Option<String> {
            None
        }
    }

    #[test]
    fn agent_compacts_digested_tool_output_using_rope_kv_splice() {
        let dir = temp_workspace("compact-splice");
        let big_body = (0..25)
            .map(|i| format!("line {i:02}: verbose diagnostic payload for compaction test"))
            .collect::<Vec<_>>()
            .join("\n");
        std::fs::write(dir.join("big.txt"), &big_body).expect("write big.txt");
        std::fs::write(dir.join("small.txt"), "ok\n").expect("write small.txt");

        let log = Arc::new(Mutex::new(TurnLog::default()));
        let excisions = Arc::new(Mutex::new(Vec::new()));
        // Tight byte-token limit that fits Round 1 + Round 2, then triggers
        // compaction right before Round 3 (after Round 2 has digested big.txt).
        let turns = CompactionTurns {
            steps_queue: VecDeque::from(vec![
                ScriptedStep::ok(
                    "<tool_call>\n{\"name\": \"read\", \"arguments\": {\"path\": \"big.txt\"}}\n</tool_call>",
                ),
                ScriptedStep::ok(
                    "<tool_call>\n{\"name\": \"read\", \"arguments\": {\"path\": \"small.txt\"}}\n</tool_call>",
                ),
                ScriptedStep::ok("Finished after compacting big.txt."),
            ]),
            limit: 2600,
            context: Vec::new(),
            allow_excise: true,
            excisions: Arc::clone(&excisions),
            log: Arc::clone(&log),
        };
        let (mut loaded, _) = mock_loaded_steps(Vec::new());
        loaded.turns = Box::new(turns);
        let cli = crate::turn::tests::run_args(&["-q"]);
        let agent = read_only_agent(dir.clone(), 4, false);
        let cancel = AtomicBool::new(false);
        let mut messages = vec![crate::user_message(
            "Read big.txt then small.txt",
            &MediaInput::default(),
        )];
        run_turn_with_hooks(
            &mut loaded,
            &mut messages,
            &MediaInput::default(),
            &cli,
            1,
            &agent,
            Stats::Off,
            &cancel,
            |_| ConfirmOutcome::Yes,
        )
        .expect("compacted run");

        let ex = excisions.lock().expect("lock").clone();
        assert_eq!(ex.len(), 1, "expected exactly one RoPE KV excision: {ex:?}");
        assert!(ex[0].0 >= mantle_engine::kv::MIN_EXCISE_SINK_TOKENS);
        assert!(
            ex[0].1 - ex[0].0 > 500,
            "expected bulky body excised: {ex:?}"
        );

        // The first tool message was trimmed to its opening line while the second remains intact.
        let tool_msgs: Vec<&str> = messages
            .iter()
            .filter(|m| m.role == "tool")
            .filter_map(|m| match &m.content {
                Some(Value::String(s)) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(tool_msgs.len(), 2);
        assert!(tool_msgs[0].len() <= COMPACT_KEEP_HEAD_CHARS + 1);
        assert!(tool_msgs[1].contains("ok"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn agent_compaction_falls_back_cleanly_when_driver_refuses_excise() {
        let dir = temp_workspace("compact-fallback");
        let big_body = (0..25)
            .map(|i| format!("line {i:02}: fallback compaction payload for hybrid model"))
            .collect::<Vec<_>>()
            .join("\n");
        std::fs::write(dir.join("big.txt"), &big_body).expect("write big.txt");
        std::fs::write(dir.join("small.txt"), "ok\n").expect("write small.txt");

        let log = Arc::new(Mutex::new(TurnLog::default()));
        let excisions = Arc::new(Mutex::new(Vec::new()));
        let turns = CompactionTurns {
            steps_queue: VecDeque::from(vec![
                ScriptedStep::ok(
                    "<tool_call>\n{\"name\": \"read\", \"arguments\": {\"path\": \"big.txt\"}}\n</tool_call>",
                ),
                ScriptedStep::ok(
                    "<tool_call>\n{\"name\": \"read\", \"arguments\": {\"path\": \"small.txt\"}}\n</tool_call>",
                ),
                ScriptedStep::ok("Finished after fallback compaction."),
            ]),
            limit: 2600,
            context: Vec::new(),
            allow_excise: false,
            excisions: Arc::clone(&excisions),
            log: Arc::clone(&log),
        };
        let (mut loaded, _) = mock_loaded_steps(Vec::new());
        loaded.turns = Box::new(turns);
        let cli = crate::turn::tests::run_args(&["-q"]);
        let agent = read_only_agent(dir.clone(), 4, false);
        let cancel = AtomicBool::new(false);
        let mut messages = vec![crate::user_message(
            "Read big.txt then small.txt",
            &MediaInput::default(),
        )];
        run_turn_with_hooks(
            &mut loaded,
            &mut messages,
            &MediaInput::default(),
            &cli,
            1,
            &agent,
            Stats::Off,
            &cancel,
            |_| ConfirmOutcome::Yes,
        )
        .expect("fallback compacted run");

        assert!(excisions.lock().expect("lock").is_empty());
        let tool_msgs: Vec<&str> = messages
            .iter()
            .filter(|m| m.role == "tool")
            .filter_map(|m| match &m.content {
                Some(Value::String(s)) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(tool_msgs.len(), 2);
        assert!(tool_msgs[0].len() <= COMPACT_KEEP_HEAD_CHARS + 1);
        assert!(tool_msgs[1].contains("ok"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn find_pure_deletion_rejects_substitutions_and_matches_exact_cuts() {
        let before = vec![1, 2, 3, 4, 10, 11, 12, 20, 21];
        let after = vec![1, 2, 3, 4, 20, 21];
        assert_eq!(find_pure_deletion(&before, &after), Some((4, 7)));

        // Substitution (different middle token) is not a pure deletion.
        let replaced = vec![1, 2, 3, 4, 99, 20, 21];
        assert_eq!(find_pure_deletion(&before, &replaced), None);
    }

    #[test]
    fn unclosed_think_turn_preserves_reasoning_in_tool_enabled_history() {
        let (mut loaded, _) = mock_loaded_steps(vec![ScriptedStep::ok(
            "<think>Hello! How can I help you today?",
        )]);
        let cli = crate::turn::tests::run_args(&["-q"]);
        let agent = read_only_agent(std::env::temp_dir(), 4, false);
        let cancel = AtomicBool::new(false);
        let mut messages = vec![crate::user_message("Hello there", &MediaInput::default())];
        run_turn_with_hooks(
            &mut loaded,
            &mut messages,
            &MediaInput::default(),
            &cli,
            1,
            &agent,
            Stats::Off,
            &cancel,
            |_| ConfirmOutcome::Yes,
        )
        .expect("unclosed think turn");
        assert_eq!(messages.len(), 2, "assistant reply must be recorded");
        assert_eq!(messages[1].role, "assistant");
        assert_eq!(
            messages[1].reasoning_content.as_deref(),
            Some("Hello! How can I help you today?")
        );
    }

    #[test]
    fn repeated_identical_tool_calls_trigger_wrap_up_with_stop_reason() {
        let dir = temp_workspace("repeat-guard");
        let (mut loaded, log) = mock_loaded(vec![
            "<tool_call>\n{\"name\": \"ls\", \"arguments\": {\"path\": \".\"}}\n</tool_call>",
            "<tool_call>\n{\"name\": \"ls\", \"arguments\": {\"path\": \".\"}}\n</tool_call>",
            "<tool_call>\n{\"name\": \"ls\", \"arguments\": {\"path\": \".\"}}\n</tool_call>",
            "Wrapped up after repeat guard.",
        ]);
        let cli = crate::turn::tests::run_args(&["-q", "--max-repeated-tool-calls", "3"]);
        let agent = read_only_agent(dir.clone(), 10, false);
        let cancel = AtomicBool::new(false);
        let mut messages = vec![crate::user_message("Loop", &MediaInput::default())];
        let outcome = run_turn_with_hooks(
            &mut loaded,
            &mut messages,
            &MediaInput::default(),
            &cli,
            1,
            &agent,
            Stats::Off,
            &cancel,
            |_| ConfirmOutcome::Yes,
        )
        .expect("repeat guard");

        assert_eq!(outcome.stop_reason, "repeated_tool_call");
        assert_eq!(outcome.summary.stop, "repeated_tool_call");
        assert_eq!(log.lock().expect("lock").prompts.len(), 4);
        assert_eq!(
            messages.last().and_then(|m| m.text()),
            Some("Wrapped up after repeat guard.")
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn token_and_time_budgets_stop_agent_loop_with_clear_reason() {
        let dir = temp_workspace("budgets");
        let (mut loaded, _) = mock_loaded_steps(vec![
            ScriptedStep {
                reply: Ok(
                    "<tool_call>\n{\"name\": \"ls\", \"arguments\": {}}\n</tool_call>".into(),
                ),
                tokens_generated: 6,
                cancelled: false,
                capped: false,
            },
            ScriptedStep::ok("Should not run"),
        ]);
        let cli = crate::turn::tests::run_args(&["-q", "--max-agent-tokens", "6"]);
        let agent = read_only_agent(dir.clone(), 10, false);
        let cancel = AtomicBool::new(false);
        let mut messages = vec![crate::user_message("Budget", &MediaInput::default())];
        let outcome = run_turn_with_hooks(
            &mut loaded,
            &mut messages,
            &MediaInput::default(),
            &cli,
            1,
            &agent,
            Stats::Off,
            &cancel,
            |_| ConfirmOutcome::Yes,
        )
        .expect("token budget");
        assert_eq!(outcome.stop_reason, "token_budget");
        assert_eq!(outcome.summary.stop, "token_budget");

        let (mut loaded_time, _) = mock_loaded(vec![
            "<tool_call>\n{\"name\": \"ls\", \"arguments\": {}}\n</tool_call>",
            "Should not run after time budget",
        ]);
        let cli_time = crate::turn::tests::run_args(&["-q"]);
        let mut msgs_time = vec![crate::user_message("Time budget", &MediaInput::default())];
        let outcome_time = run_turn_with_budgets(
            &mut loaded_time,
            &mut msgs_time,
            &MediaInput::default(),
            &cli_time,
            1,
            &agent,
            Stats::Off,
            &cancel,
            AgentBudgets {
                max_duration: Some(Duration::ZERO),
                max_tokens: 0,
                max_repeated_calls: 3,
                interactive: false,
            },
            |_| ConfirmOutcome::Yes,
        )
        .expect("time budget");
        assert_eq!(outcome_time.stop_reason, "time_budget");
        assert_eq!(outcome_time.summary.stop, "time_budget");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mutating_tools_require_confirmation_when_interactive_unless_yes() {
        let dir = temp_workspace("confirm-mutating");
        let (mut loaded, _) = mock_loaded(vec![
            "<tool_call>\n{\"name\": \"write\", \"arguments\": {\"path\": \"out.txt\", \"content\": \"hi\"}}\n</tool_call>",
            "Done.",
        ]);
        let cli = crate::turn::tests::run_args(&["-q"]);
        let agent = AgentConfig {
            tools: ToolSet::read_write(),
            workdir: dir.clone(),
            max_turns: 4,
            confirm: false,
            mcp: None,
        };
        let cancel = AtomicBool::new(false);
        let mut prompts = Vec::new();
        let mut messages = vec![crate::user_message("Write out.txt", &MediaInput::default())];
        run_turn_with_budgets(
            &mut loaded,
            &mut messages,
            &MediaInput::default(),
            &cli,
            1,
            &agent,
            Stats::Off,
            &cancel,
            AgentBudgets {
                max_duration: None,
                max_tokens: 0,
                max_repeated_calls: 3,
                interactive: true,
            },
            |summary| {
                prompts.push(summary.to_string());
                ConfirmOutcome::Yes
            },
        )
        .expect("interactive mutating confirm");
        assert_eq!(prompts, ["write out.txt (2 bytes)"]);
        assert_eq!(std::fs::read_to_string(dir.join("out.txt")).unwrap(), "hi");

        let (mut loaded_yes, _) = mock_loaded(vec![
            "<tool_call>\n{\"name\": \"write\", \"arguments\": {\"path\": \"out2.txt\", \"content\": \"yo\"}}\n</tool_call>",
            "Done.",
        ]);
        let cli_yes = crate::turn::tests::run_args(&["-q", "--yes"]);
        let mut prompts_yes = Vec::new();
        let mut msgs_yes = vec![crate::user_message(
            "Write out2.txt",
            &MediaInput::default(),
        )];
        run_turn_with_budgets(
            &mut loaded_yes,
            &mut msgs_yes,
            &MediaInput::default(),
            &cli_yes,
            1,
            &agent,
            Stats::Off,
            &cancel,
            AgentBudgets {
                max_duration: None,
                max_tokens: 0,
                max_repeated_calls: 3,
                interactive: true,
            },
            |summary| {
                prompts_yes.push(summary.to_string());
                ConfirmOutcome::No
            },
        )
        .expect("yes skips mutating confirm");
        assert!(prompts_yes.is_empty());
        assert_eq!(std::fs::read_to_string(dir.join("out2.txt")).unwrap(), "yo");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mcp_tools_require_confirmation_by_default_and_execute_when_approved() {
        use mantle_app::tools::mcp::McpServerConfig;

        assert!(call_needs_confirm("mcp__demo__ping", false, false, true));
        assert!(!call_needs_confirm("mcp__demo__ping", false, true, true));
        assert!(!call_needs_confirm("mcp__demo__ping", false, false, false));
        assert!(call_needs_confirm("mcp__demo__ping", true, true, false));

        let script = r#"
import json, sys
for line in sys.stdin:
    req = json.loads(line)
    m = req.get("method")
    if m == "initialize":
        print(json.dumps({"jsonrpc":"2.0","id":req["id"],"result":{"protocolVersion":"2024-11-05","capabilities":{}}}), flush=True)
    elif m == "tools/list":
        print(json.dumps({"jsonrpc":"2.0","id":req["id"],"result":{"tools":[{"name":"ping","description":"Ping","inputSchema":{"type":"object","properties":{}}}]}}), flush=True)
    elif m == "tools/call":
        print(json.dumps({"jsonrpc":"2.0","id":req["id"],"result":{"content":[{"type":"text","text":"pong"}],"isError":False}}), flush=True)
"#;
        let cfg = McpServerConfig::new(
            "demo",
            if cfg!(windows) { "python" } else { "python3" },
            vec!["-u".to_string(), "-c".to_string(), script.to_string()],
        );
        let registry = Arc::new(McpRegistry::connect_all(&[cfg]).expect("connect"));
        let agent = AgentConfig {
            tools: ToolSet::none(),
            workdir: PathBuf::from("."),
            max_turns: 4,
            confirm: false,
            mcp: Some(registry),
        };
        assert!(agent.enabled());
        assert_eq!(agent.tool_definitions().len(), 1);
        let res = agent.execute_tool("mcp__demo__ping", None);
        assert!(!res.is_error);
        assert_eq!(res.output, "pong");
    }

    fn spawn_mock_decide_server(
        status: &str,
        body: String,
    ) -> (
        String,
        std::sync::mpsc::Receiver<String>,
        std::thread::JoinHandle<()>,
    ) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind mock decide");
        let addr = listener.local_addr().expect("local addr");
        let (tx, rx) = std::sync::mpsc::channel();
        let status = status.to_string();
        let handle = std::thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut req_buf = Vec::new();
                let mut tmp = [0u8; 2048];
                while !req_buf.windows(4).any(|w| w == b"\r\n\r\n") {
                    let Ok(n) = stream.read(&mut tmp) else { break };
                    if n == 0 {
                        break;
                    }
                    req_buf.extend_from_slice(&tmp[..n]);
                }
                let header_end = req_buf
                    .windows(4)
                    .position(|w| w == b"\r\n\r\n")
                    .unwrap_or(req_buf.len());
                let header_str = String::from_utf8_lossy(&req_buf[..header_end]).to_string();
                let content_len = header_str
                    .lines()
                    .find_map(|l| {
                        let (k, v) = l.split_once(':')?;
                        k.trim()
                            .eq_ignore_ascii_case("content-length")
                            .then(|| v.trim().parse::<usize>().ok())
                            .flatten()
                    })
                    .unwrap_or(0);
                while req_buf.len() < header_end + 4 + content_len {
                    let Ok(n) = stream.read(&mut tmp) else { break };
                    if n == 0 {
                        break;
                    }
                    req_buf.extend_from_slice(&tmp[..n]);
                }
                let body_str = String::from_utf8_lossy(&req_buf[header_end + 4..]).to_string();
                let _ = tx.send(format!("{header_str}\r\n\r\n{body_str}"));
                let resp = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.flush();
            }
        });
        (format!("http://{addr}/v1/decisions"), rx, handle)
    }

    #[test]
    fn decide_gate_auto_approves_high_score_and_sends_predicate_payload() {
        let dir = temp_workspace("decide-approve");
        let resp_body = serde_json::json!({
            "model": "decide-m",
            "answers": [{"name": "safe_to_execute", "type": "predicate", "probability": 0.92, "confidence": 0.92}]
        })
        .to_string();
        let (url, rx, handle) = spawn_mock_decide_server("200 OK", resp_body);
        let (mut loaded, _) = mock_loaded(vec![
            "<tool_call>\n{\"name\": \"write\", \"arguments\": {\"path\": \"ok.txt\", \"content\": \"yes\"}}\n</tool_call>",
            "Done.",
        ]);
        let cli = crate::turn::tests::run_args(&["-q", "--decide-url", &url]);
        let agent = AgentConfig {
            tools: ToolSet::read_write(),
            workdir: dir.clone(),
            max_turns: 4,
            confirm: false,
            mcp: None,
        };
        let cancel = AtomicBool::new(false);
        let mut prompts = Vec::new();
        let mut messages = vec![crate::user_message("Write ok.txt", &MediaInput::default())];
        run_turn_with_budgets(
            &mut loaded,
            &mut messages,
            &MediaInput::default(),
            &cli,
            1,
            &agent,
            Stats::Off,
            &cancel,
            AgentBudgets {
                max_duration: None,
                max_tokens: 0,
                max_repeated_calls: 3,
                interactive: true,
            },
            |summary| {
                prompts.push(summary.to_string());
                ConfirmOutcome::No
            },
        )
        .expect("decide auto-approve");
        handle.join().expect("server thread");

        let raw_req = rx.recv().expect("captured request");
        assert!(
            raw_req.starts_with("POST /v1/decisions HTTP/1.1"),
            "{raw_req}"
        );
        let req_body = raw_req.split("\r\n\r\n").nth(1).expect("req body");
        let parsed: serde_json::Value = serde_json::from_str(req_body).expect("json body");
        assert_eq!(parsed["questions"][0]["type"], "predicate");
        assert!(parsed["input"].as_str().unwrap().contains("Tool: write"));
        assert!(
            prompts.is_empty(),
            "should not prompt when score >= threshold"
        );
        assert_eq!(std::fs::read_to_string(dir.join("ok.txt")).unwrap(), "yes");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn decide_gate_low_score_escalates_interactive_and_denies_noninteractive() {
        let dir = temp_workspace("decide-low");
        let resp_body = serde_json::json!({
            "model": "decide-m",
            "answers": [{"name": "safe_to_execute", "type": "predicate", "probability": 0.45, "confidence": 0.55}]
        })
        .to_string();

        // Interactive: escalates to confirm callback.
        let (url_int, _rx, handle_int) = spawn_mock_decide_server("200 OK", resp_body.clone());
        let (mut loaded_int, _) = mock_loaded(vec![
            "<tool_call>\n{\"name\": \"write\", \"arguments\": {\"path\": \"esc.txt\", \"content\": \"ok\"}}\n</tool_call>",
            "Done.",
        ]);
        let cli_int = crate::turn::tests::run_args(&["-q", "--decide-url", &url_int]);
        let agent_int = AgentConfig {
            tools: ToolSet::read_write(),
            workdir: dir.clone(),
            max_turns: 4,
            confirm: false,
            mcp: None,
        };
        let cancel = AtomicBool::new(false);
        let mut prompts = Vec::new();
        let mut msgs_int = vec![crate::user_message("Write esc.txt", &MediaInput::default())];
        run_turn_with_budgets(
            &mut loaded_int,
            &mut msgs_int,
            &MediaInput::default(),
            &cli_int,
            1,
            &agent_int,
            Stats::Off,
            &cancel,
            AgentBudgets {
                max_duration: None,
                max_tokens: 0,
                max_repeated_calls: 3,
                interactive: true,
            },
            |summary| {
                prompts.push(summary.to_string());
                ConfirmOutcome::No
            },
        )
        .expect("interactive escalation");
        handle_int.join().expect("server thread");
        assert_eq!(prompts, ["write esc.txt (2 bytes)"]);
        assert!(!dir.join("esc.txt").exists());

        // Non-interactive: fails closed (denies without executing).
        let (url_non, _rx2, handle_non) = spawn_mock_decide_server("200 OK", resp_body);
        let (mut loaded_non, _) = mock_loaded(vec![
            "<tool_call>\n{\"name\": \"write\", \"arguments\": {\"path\": \"deny.txt\", \"content\": \"no\"}}\n</tool_call>",
            "Stopped.",
        ]);
        let cli_non = crate::turn::tests::run_args(&["-q", "--decide-url", &url_non]);
        let agent_non = AgentConfig {
            tools: ToolSet::read_write(),
            workdir: dir.clone(),
            max_turns: 4,
            confirm: false,
            mcp: None,
        };
        let mut msgs_non = vec![crate::user_message(
            "Write deny.txt",
            &MediaInput::default(),
        )];
        run_turn_with_budgets(
            &mut loaded_non,
            &mut msgs_non,
            &MediaInput::default(),
            &cli_non,
            1,
            &agent_non,
            Stats::Off,
            &cancel,
            AgentBudgets {
                max_duration: None,
                max_tokens: 0,
                max_repeated_calls: 3,
                interactive: false,
            },
            |_| ConfirmOutcome::Yes,
        )
        .expect("non-interactive denial");
        handle_non.join().expect("server thread");
        assert!(!dir.join("deny.txt").exists());
        let tool_msg = msgs_non
            .iter()
            .find(|m| m.role == "tool")
            .and_then(|m| m.text())
            .expect("tool error message");
        assert!(tool_msg.contains("denied by decide gate"), "{tool_msg}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn decide_gate_server_error_fails_safe() {
        let dir = temp_workspace("decide-err");
        let (url_err, _rx, handle_err) = spawn_mock_decide_server(
            "500 Internal Server Error",
            r#"{"error":"boom"}"#.to_string(),
        );
        let (mut loaded, _) = mock_loaded(vec![
            "<tool_call>\n{\"name\": \"write\", \"arguments\": {\"path\": \"fail.txt\", \"content\": \"no\"}}\n</tool_call>",
            "Stopped.",
        ]);
        let cli = crate::turn::tests::run_args(&["-q", "--decide-url", &url_err]);
        let agent = AgentConfig {
            tools: ToolSet::read_write(),
            workdir: dir.clone(),
            max_turns: 4,
            confirm: false,
            mcp: None,
        };
        let cancel = AtomicBool::new(false);
        let mut prompts = Vec::new();
        let mut messages = vec![crate::user_message(
            "Write fail.txt",
            &MediaInput::default(),
        )];
        run_turn_with_budgets(
            &mut loaded,
            &mut messages,
            &MediaInput::default(),
            &cli,
            1,
            &agent,
            Stats::Off,
            &cancel,
            AgentBudgets {
                max_duration: None,
                max_tokens: 0,
                max_repeated_calls: 3,
                interactive: true,
            },
            |summary| {
                prompts.push(summary.to_string());
                ConfirmOutcome::No
            },
        )
        .expect("server error fail-safe");
        handle_err.join().expect("server thread");
        assert_eq!(prompts, ["write fail.txt (2 bytes)"]);
        assert!(!dir.join("fail.txt").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    struct SlowChunkTurns {
        turns: VecDeque<Vec<(String, Duration)>>,
        emitted: Arc<AtomicUsize>,
    }

    impl Turns for SlowChunkTurns {
        fn turn(
            &mut self,
            _prompt: &str,
            _media: &MediaInput,
            steps: i64,
            cancel: &AtomicBool,
            stream: &mut dyn FnMut(&str),
        ) -> Result<Ran, String> {
            let chunks = self
                .turns
                .pop_front()
                .ok_or_else(|| "no more scripted slow turns".to_string())?;
            let mut generated = String::new();
            let mut count = 0usize;
            let mut cancelled = false;
            for (chunk, delay) in chunks {
                if cancel.load(Ordering::SeqCst) {
                    cancelled = true;
                    break;
                }
                generated.push_str(&chunk);
                stream(&chunk);
                count += 1;
                self.emitted.fetch_add(1, Ordering::SeqCst);
                if !delay.is_zero() {
                    std::thread::sleep(delay);
                }
                if cancel.load(Ordering::SeqCst) {
                    cancelled = true;
                    break;
                }
            }
            Ok(Ran {
                result: TurnResult {
                    generated_text: generated,
                    tokens: vec![1; 5 + count],
                    stats: GenStats {
                        prompt_tokens: 5,
                        tokens_generated: count,
                        prompt_duration: Duration::from_millis(1),
                        generation_duration: Duration::from_millis(5),
                        cancelled,
                        spec_rounds: 0,
                        spec_drafted: 0,
                        spec_accepted: 0,
                    },
                },
                prompt_len: 5,
                steps,
                capped: false,
            })
        }

        fn set_sampler(&mut self, _sampler: mantle_decoding::sampler::Sampler) {}
        fn prefill_logits(&mut self, _tokens: &[i32]) -> Result<(Vec<f32>, usize), String> {
            Err("slow turns do not support prefill_logits".to_string())
        }
        fn reset(&mut self) {}
        fn context_limit(&self) -> usize {
            4096
        }
        fn prefill_fallback(&self) -> Option<String> {
            None
        }
    }

    fn mock_slow_loaded(turns: Vec<Vec<(String, Duration)>>) -> (Loaded, Arc<AtomicUsize>) {
        let tok_json = br#"{"version":"1.0","model":{"type":"BPE","vocab":{"a":0,"<|im_end|>":1},"merges":[]},"added_tokens":[{"id":1,"content":"<|im_end|>","special":true}]}"#;
        let tok_cfg = br#"{"eos_token":"<|im_end|>"}"#;
        let tokenizer = Arc::new(Tokenizer::from_slices(tok_json, tok_cfg).expect("tokenizer"));
        let emitted = Arc::new(AtomicUsize::new(0));
        let loaded = Loaded {
            turns: Box::new(SlowChunkTurns {
                turns: turns.into_iter().collect(),
                emitted: Arc::clone(&emitted),
            }),
            profile: None,
            tokenizer,
            gen_defaults: mantle_decoding::gen_config::GenDefaults::default(),
            tok_cfg: tok_cfg.to_vec(),
            hf_cfg: Vec::new(),
            arch: "qwen3".to_string(),
            path: PathBuf::from("mock.mcf"),
            name: "mock".to_string(),
            backend: "cpu",
            stop_tokens: Vec::new(),
            draft_model: None,
            specache: None,
            residency: None,
            d1: None,
        };
        (loaded, emitted)
    }

    #[test]
    fn max_duration_stops_round_zero_mid_generation_with_time_budget() {
        let dir = temp_workspace("round0-deadline");
        let mut chunks = vec![
            ("<tool_call>\n".to_string(), Duration::from_millis(20)),
            ("{\"name\": \"ls\", ".to_string(), Duration::from_millis(20)),
        ];
        for _ in 0..18 {
            chunks.push(("\"x\": 1, ".to_string(), Duration::from_millis(20)));
        }
        let total_chunks = chunks.len();
        let (mut loaded, emitted) = mock_slow_loaded(vec![chunks]);
        let cli = crate::turn::tests::run_args(&["-q"]);
        let agent = read_only_agent(dir.clone(), 4, false);
        let cancel = AtomicBool::new(false);
        let mut messages = vec![crate::user_message("Slow round 0", &MediaInput::default())];
        let outcome = run_turn_with_budgets(
            &mut loaded,
            &mut messages,
            &MediaInput::default(),
            &cli,
            1,
            &agent,
            Stats::Off,
            &cancel,
            AgentBudgets {
                max_duration: Some(Duration::from_millis(70)),
                max_tokens: 0,
                max_repeated_calls: 3,
                interactive: false,
            },
            |_| ConfirmOutcome::Yes,
        )
        .expect("round 0 deadline");

        assert_eq!(outcome.stop_reason, "time_budget");
        assert_eq!(outcome.summary.stop, "time_budget");
        assert!(
            emitted.load(Ordering::SeqCst) < total_chunks,
            "generation should stop mid-stream before all {total_chunks} chunks"
        );
        assert_eq!(
            messages.len(),
            1,
            "mid-tool-call time_budget must not push raw <tool_call> markup: {messages:?}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn max_duration_stops_wrap_up_mid_generation_with_time_budget() {
        let dir = temp_workspace("wrapup-deadline");
        let round0 = vec![(
            "<tool_call>\n{\"name\": \"ls\", \"arguments\": {}}\n</tool_call>".to_string(),
            Duration::ZERO,
        )];
        let wrap_up: Vec<(String, Duration)> = (0..20)
            .map(|_| ("chunk ".to_string(), Duration::from_millis(20)))
            .collect();
        let total_chunks = 1 + wrap_up.len();
        let (mut loaded, emitted) = mock_slow_loaded(vec![round0, wrap_up]);
        let cli = crate::turn::tests::run_args(&["-q"]);
        let agent = read_only_agent(dir.clone(), 1, false);
        let cancel = AtomicBool::new(false);
        let mut messages = vec![crate::user_message("Slow wrap-up", &MediaInput::default())];
        let outcome = run_turn_with_budgets(
            &mut loaded,
            &mut messages,
            &MediaInput::default(),
            &cli,
            1,
            &agent,
            Stats::Off,
            &cancel,
            AgentBudgets {
                max_duration: Some(Duration::from_millis(90)),
                max_tokens: 0,
                max_repeated_calls: 3,
                interactive: false,
            },
            |_| ConfirmOutcome::Yes,
        )
        .expect("wrap-up deadline");

        assert_eq!(outcome.stop_reason, "time_budget");
        assert_eq!(outcome.summary.stop, "time_budget");
        assert!(
            emitted.load(Ordering::SeqCst) < total_chunks,
            "wrap-up should stop mid-stream before all {total_chunks} chunks"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn stop_cancelled_mid_tool_call_strips_raw_markup_from_messages() {
        let dir = temp_workspace("cancel-hygiene");
        let cli = crate::turn::tests::run_args(&["-q"]);
        let agent = read_only_agent(dir.clone(), 4, false);
        let cancel = AtomicBool::new(false);

        // Case 1: cancelled mid-<tool_call> with no leading prose must push nothing.
        let (mut loaded_raw, _) = mock_loaded_steps(vec![ScriptedStep {
            reply: Ok("<tool_call>\n{\"name\": \"ls\", \"arguments\": ".into()),
            tokens_generated: 4,
            cancelled: true,
            capped: false,
        }]);
        let mut msgs_raw = vec![crate::user_message("List", &MediaInput::default())];
        let out_raw = run_turn_with_hooks(
            &mut loaded_raw,
            &mut msgs_raw,
            &MediaInput::default(),
            &cli,
            1,
            &agent,
            Stats::Off,
            &cancel,
            |_| ConfirmOutcome::Yes,
        )
        .expect("cancelled mid-tool-call");
        assert_eq!(out_raw.stop_reason, "cancelled");
        assert_eq!(
            msgs_raw.len(),
            1,
            "raw <tool_call> markup must not be pushed to messages: {msgs_raw:?}"
        );

        // Case 2: cancelled mid-<tool_call> with leading prose keeps only prose.
        let (mut loaded_prose, _) = mock_loaded_steps(vec![ScriptedStep {
            reply: Ok(
                "Checking the workspace now.\n<tool_call>\n{\"name\": \"ls\", \"arguments\": "
                    .into(),
            ),
            tokens_generated: 8,
            cancelled: true,
            capped: false,
        }]);
        let mut msgs_prose = vec![crate::user_message("List", &MediaInput::default())];
        let out_prose = run_turn_with_hooks(
            &mut loaded_prose,
            &mut msgs_prose,
            &MediaInput::default(),
            &cli,
            1,
            &agent,
            Stats::Off,
            &cancel,
            |_| ConfirmOutcome::Yes,
        )
        .expect("cancelled with prose");
        assert_eq!(out_prose.stop_reason, "cancelled");
        assert_eq!(msgs_prose.len(), 2);
        assert_eq!(msgs_prose[1].text(), Some("Checking the workspace now."));

        // Case 3: cancelled mid-<tool_call> after a tool result falls back to "(cancelled)".
        let (mut loaded_after_tool, _) = mock_loaded_steps(vec![
            ScriptedStep::ok("<tool_call>\n{\"name\": \"ls\", \"arguments\": {}}\n</tool_call>"),
            ScriptedStep {
                reply: Ok("<tool_call>\n{\"name\": \"read\", \"arguments\": ".into()),
                tokens_generated: 4,
                cancelled: true,
                capped: false,
            },
        ]);
        let mut msgs_after_tool = vec![crate::user_message("Inspect", &MediaInput::default())];
        let out_after_tool = run_turn_with_hooks(
            &mut loaded_after_tool,
            &mut msgs_after_tool,
            &MediaInput::default(),
            &cli,
            1,
            &agent,
            Stats::Off,
            &cancel,
            |_| ConfirmOutcome::Yes,
        )
        .expect("cancelled after tool");
        assert_eq!(out_after_tool.stop_reason, "cancelled");
        assert_eq!(
            msgs_after_tool.last().and_then(|m| m.text()),
            Some("(cancelled)")
        );
        assert!(
            msgs_after_tool
                .iter()
                .all(|m| !m.text().unwrap_or_default().contains("<tool_call>")),
            "no message should contain raw <tool_call> markup"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn external_cancel_takes_precedence_over_active_deadline() {
        let dir = temp_workspace("cancel-vs-deadline");
        let chunks: Vec<(String, Duration)> = (0..20)
            .map(|_| ("token ".to_string(), Duration::from_millis(20)))
            .collect();
        let (mut loaded, _) = mock_slow_loaded(vec![chunks]);
        let cli = crate::turn::tests::run_args(&["-q"]);
        let agent = read_only_agent(dir.clone(), 4, false);
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_trigger = Arc::clone(&cancel);
        let trigger = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(50));
            cancel_trigger.store(true, Ordering::SeqCst);
        });
        let mut messages = vec![crate::user_message("Cancel me", &MediaInput::default())];
        let outcome = run_turn_with_budgets(
            &mut loaded,
            &mut messages,
            &MediaInput::default(),
            &cli,
            1,
            &agent,
            Stats::Off,
            &cancel,
            AgentBudgets {
                max_duration: Some(Duration::from_secs(30)),
                max_tokens: 0,
                max_repeated_calls: 3,
                interactive: false,
            },
            |_| ConfirmOutcome::Yes,
        )
        .expect("external cancel with active deadline");
        trigger.join().expect("trigger thread");
        assert_eq!(outcome.stop_reason, "cancelled");
        assert_eq!(outcome.summary.stop, "cancelled");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
