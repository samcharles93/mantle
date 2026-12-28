//! Stdio JSON-RPC 2.0 Model Context Protocol (MCP) client and tool registry.
//!
//! Connects to external MCP servers over newline-delimited JSON-RPC on child
//! `stdin`/`stdout`, discovers tools via `tools/list`, exposes them as
//! `mcp__<server>__<tool>` OpenAI function definitions, and executes calls via
//! `tools/call` with bounded output and per-call timeouts.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde::Deserialize;
use serde_json::{Map, json};

use crate::template::Value;
use crate::tools::ToolResult;
use crate::tools::exec::MAX_OUTPUT_BYTES;

/// Default per-call timeout for MCP JSON-RPC requests.
pub const DEFAULT_MCP_TIMEOUT: Duration = Duration::from_secs(30);
const MCP_PROTOCOL_VERSION: &str = "2024-11-05";
const MAX_PAGINATION_PAGES: usize = 1000;
const SHUTDOWN_GRACE_PERIOD: Duration = Duration::from_millis(200);
const BRIEF_MAX_CHARS: usize = 80;

/// Configuration for a single stdio MCP server.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct McpServerConfig {
    pub name: String,
    pub command: String,
    pub args: Vec<String>,
    pub env: BTreeMap<String, String>,
    pub timeout: Duration,
}

impl McpServerConfig {
    pub fn new(name: impl Into<String>, command: impl Into<String>, args: Vec<String>) -> Self {
        Self {
            name: name.into(),
            command: command.into(),
            args,
            env: BTreeMap::new(),
            timeout: DEFAULT_MCP_TIMEOUT,
        }
    }
}

#[derive(Deserialize)]
struct McpConfigFile {
    #[serde(rename = "mcpServers")]
    mcp_servers: BTreeMap<String, McpConfigEntry>,
}

#[derive(Deserialize)]
struct McpConfigEntry {
    command: String,
    #[serde(default)]
    args: Vec<String>,
    #[serde(default)]
    env: BTreeMap<String, String>,
}

/// Parses a `--mcp-server <NAME=CMD [ARGS...]>` specification.
pub fn parse_server_spec(spec: &str) -> Result<McpServerConfig, String> {
    let Some((raw_name, raw_cmd)) = spec.split_once('=') else {
        return Err(format!(
            "invalid --mcp-server `{spec}`; expected `NAME=CMD [ARGS...]`"
        ));
    };
    let name = raw_name.trim();
    if name.is_empty() {
        return Err(format!(
            "invalid --mcp-server `{spec}`; server name cannot be empty"
        ));
    }
    let words = split_command_words(raw_cmd)?;
    if words.is_empty() {
        return Err(format!(
            "invalid --mcp-server `{spec}`; command cannot be empty"
        ));
    }
    Ok(McpServerConfig::new(
        name,
        words[0].clone(),
        words[1..].to_vec(),
    ))
}

/// Loads `{"mcpServers": {"<name>": {"command": "...", "args": [...], "env": {...}}}}`
/// from `path`.
pub fn load_mcp_config(path: &Path) -> Result<Vec<McpServerConfig>, String> {
    let raw = fs::read_to_string(path)
        .map_err(|err| format!("failed to read MCP config {}: {err}", path.display()))?;
    let parsed: McpConfigFile = serde_json::from_str(&raw)
        .map_err(|err| format!("failed to parse MCP config {}: {err}", path.display()))?;
    let mut configs = Vec::with_capacity(parsed.mcp_servers.len());
    for (name, entry) in parsed.mcp_servers {
        let trimmed_name = name.trim();
        if trimmed_name.is_empty() {
            return Err(format!(
                "invalid MCP config {}: server name cannot be empty",
                path.display()
            ));
        }
        if entry.command.trim().is_empty() {
            return Err(format!(
                "invalid MCP config {}: server `{trimmed_name}` has empty command",
                path.display()
            ));
        }
        configs.push(McpServerConfig {
            name: trimmed_name.to_string(),
            command: entry.command,
            args: entry.args,
            env: entry.env,
            timeout: DEFAULT_MCP_TIMEOUT,
        });
    }
    Ok(configs)
}

fn split_command_words(input: &str) -> Result<Vec<String>, String> {
    let mut words = Vec::new();
    let mut current = String::new();
    let mut in_token = false;
    let mut quote: Option<char> = None;
    let mut chars = input.chars().peekable();

    while let Some(ch) = chars.next() {
        match quote {
            Some('\'') => {
                if ch == '\'' {
                    quote = None;
                } else {
                    current.push(ch);
                }
            }
            Some('"') => {
                if ch == '"' {
                    quote = None;
                } else if ch == '\\' {
                    if let Some(&next) = chars.peek()
                        && (next == '"' || next == '\\')
                    {
                        current.push(chars.next().expect("peeked"));
                    } else {
                        current.push(ch);
                    }
                } else {
                    current.push(ch);
                }
            }
            Some(_) => unreachable!(),
            None => {
                if ch.is_whitespace() {
                    if in_token {
                        words.push(std::mem::take(&mut current));
                        in_token = false;
                    }
                } else if ch == '\'' || ch == '"' {
                    quote = Some(ch);
                    in_token = true;
                } else if ch == '\\' {
                    let Some(next) = chars.next() else {
                        return Err("trailing backslash in MCP server command".to_string());
                    };
                    current.push(next);
                    in_token = true;
                } else {
                    current.push(ch);
                    in_token = true;
                }
            }
        }
    }

    if quote.is_some() {
        return Err("unclosed quote in MCP server command".to_string());
    }
    if in_token {
        words.push(current);
    }
    Ok(words)
}

/// Returns true when `name` uses the `mcp__` namespace prefix.
pub fn is_mcp_tool_name(name: &str) -> bool {
    name.trim().starts_with("mcp__")
}

/// Metadata for a single discovered MCP tool.
#[derive(Clone, Debug, PartialEq)]
pub struct McpToolInfo {
    pub server_name: String,
    pub raw_name: String,
    pub exposed_name: String,
    pub description: String,
    pub input_schema: Value,
}

impl McpToolInfo {
    /// Converts this tool into an OpenAI-compatible function tool schema.
    pub fn to_openai_definition(&self) -> Value {
        let params = normalize_input_schema(&self.input_schema);
        let desc = if self.description.trim().is_empty() {
            format!(
                "MCP tool `{}` from server `{}`.",
                self.raw_name, self.server_name
            )
        } else {
            self.description.clone()
        };
        let function = BTreeMap::from([
            ("name".to_string(), Value::String(self.exposed_name.clone())),
            ("description".to_string(), Value::String(desc)),
            ("parameters".to_string(), params),
        ]);
        Value::Object(BTreeMap::from([
            ("type".to_string(), Value::String("function".to_string())),
            ("function".to_string(), Value::Object(function)),
        ]))
    }
}

fn normalize_input_schema(schema: &Value) -> Value {
    match schema {
        Value::Object(map) if !map.is_empty() => Value::Object(map.clone()),
        _ => Value::Object(BTreeMap::from([
            ("type".to_string(), Value::String("object".to_string())),
            ("properties".to_string(), Value::Object(BTreeMap::new())),
        ])),
    }
}

struct ClientInner {
    child: Child,
    stdin: Option<ChildStdin>,
    lines_rx: Receiver<Result<String, String>>,
    reader_thread: Option<JoinHandle<()>>,
    next_id: u64,
}

impl Drop for ClientInner {
    fn drop(&mut self) {
        // Close stdin first so well-behaved servers exit on EOF.
        self.stdin.take();
        let deadline = Instant::now() + SHUTDOWN_GRACE_PERIOD;
        loop {
            match self.child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) => {
                    if Instant::now() >= deadline {
                        let _ = self.child.kill();
                        let _ = self.child.wait();
                        break;
                    }
                    thread::sleep(Duration::from_millis(10));
                }
                Err(_) => {
                    let _ = self.child.kill();
                    let _ = self.child.wait();
                    break;
                }
            }
        }
        if let Some(handle) = self.reader_thread.take() {
            let _ = handle.join();
        }
    }
}

/// Active stdio JSON-RPC 2.0 connection to a single MCP server.
pub struct McpClient {
    server_name: String,
    timeout: Duration,
    inner: Mutex<ClientInner>,
}

impl fmt::Debug for McpClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("McpClient")
            .field("server_name", &self.server_name)
            .field("timeout", &self.timeout)
            .finish()
    }
}

#[derive(Clone, Debug)]
struct DiscoveredTool {
    name: String,
    description: String,
    input_schema: Value,
}

impl McpClient {
    /// Spawns `config.command` and completes the MCP `initialize` handshake.
    pub fn connect(config: &McpServerConfig) -> Result<Self, String> {
        let mut cmd = Command::new(&config.command);
        cmd.args(&config.args)
            .envs(&config.env)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());

        let mut child = cmd.spawn().map_err(|err| {
            format!(
                "failed to spawn MCP server `{}` ({}): {err}",
                config.name, config.command
            )
        })?;

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| format!("MCP server `{}` missing stdin pipe", config.name))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| format!("MCP server `{}` missing stdout pipe", config.name))?;

        let (lines_tx, lines_rx) = mpsc::channel();
        let reader_thread = thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            let mut line = String::new();
            loop {
                line.clear();
                match reader.read_line(&mut line) {
                    Ok(0) => break,
                    Ok(_) => {
                        let trimmed = line.trim_end_matches(['\r', '\n']).to_string();
                        if lines_tx.send(Ok(trimmed)).is_err() {
                            break;
                        }
                    }
                    Err(err) => {
                        let _ = lines_tx.send(Err(err.to_string()));
                        break;
                    }
                }
            }
        });

        let client = Self {
            server_name: config.name.clone(),
            timeout: config.timeout,
            inner: Mutex::new(ClientInner {
                child,
                stdin: Some(stdin),
                lines_rx,
                reader_thread: Some(reader_thread),
                next_id: 1,
            }),
        };

        client.initialize()?;
        Ok(client)
    }

    pub fn server_name(&self) -> &str {
        &self.server_name
    }

    fn initialize(&self) -> Result<(), String> {
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| "MCP client lock poisoned".to_string())?;
        let params = json!({
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {
                "name": "mantle",
                "version": env!("CARGO_PKG_VERSION"),
            }
        });
        let _resp = send_request(
            &mut inner,
            &self.server_name,
            "initialize",
            params,
            self.timeout,
        )?;
        send_notification(
            &mut inner,
            &self.server_name,
            "notifications/initialized",
            None,
        )?;
        Ok(())
    }

    /// Discovers all tools exposed by this server via `tools/list` pagination.
    fn list_tools(&self) -> Result<Vec<DiscoveredTool>, String> {
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| "MCP client lock poisoned".to_string())?;
        let mut tools = Vec::new();
        let mut cursor: Option<String> = None;
        let mut seen_cursors = BTreeSet::new();

        for _ in 0..MAX_PAGINATION_PAGES {
            let params = match &cursor {
                Some(c) => json!({ "cursor": c }),
                None => json!({}),
            };
            let result = send_request(
                &mut inner,
                &self.server_name,
                "tools/list",
                params,
                self.timeout,
            )?;
            let page_tools = result
                .get("tools")
                .and_then(serde_json::Value::as_array)
                .ok_or_else(|| {
                    format!(
                        "MCP server `{}` returned invalid tools/list response: missing `tools` array",
                        self.server_name
                    )
                })?;

            for item in page_tools {
                let Some(name) = item
                    .get("name")
                    .and_then(serde_json::Value::as_str)
                    .map(str::trim)
                    .filter(|n| !n.is_empty())
                else {
                    return Err(format!(
                        "MCP server `{}` returned a tool without a valid `name`",
                        self.server_name
                    ));
                };
                let description = item
                    .get("description")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let input_schema = item
                    .get("inputSchema")
                    .cloned()
                    .map(Value::from)
                    .unwrap_or_else(|| Value::Object(BTreeMap::new()));
                tools.push(DiscoveredTool {
                    name: name.to_string(),
                    description,
                    input_schema,
                });
            }

            match result
                .get("nextCursor")
                .and_then(serde_json::Value::as_str)
                .filter(|c| !c.is_empty())
            {
                Some(next) => {
                    if !seen_cursors.insert(next.to_string()) {
                        return Err(format!(
                            "MCP server `{}` repeated pagination cursor `{next}`",
                            self.server_name
                        ));
                    }
                    cursor = Some(next.to_string());
                }
                None => return Ok(tools),
            }
        }

        Err(format!(
            "MCP server `{}` exceeded {MAX_PAGINATION_PAGES} tools/list pages",
            self.server_name
        ))
    }

    /// Calls `raw_name` on the MCP server with `args` and returns a bounded `ToolResult`.
    pub fn call_tool(&self, raw_name: &str, args: Option<&Value>) -> ToolResult {
        let arguments = match args {
            Some(v) => match serde_json::Value::from(v) {
                serde_json::Value::Object(map) => serde_json::Value::Object(map),
                serde_json::Value::Null => serde_json::Value::Object(Map::new()),
                _ => {
                    return ToolResult::err(format!(
                        "MCP tool `{raw_name}` arguments must be a JSON object"
                    ));
                }
            },
            None => serde_json::Value::Object(Map::new()),
        };

        let mut inner = match self.inner.lock() {
            Ok(guard) => guard,
            Err(_) => return ToolResult::err("MCP client lock poisoned"),
        };

        let params = json!({
            "name": raw_name,
            "arguments": arguments,
        });
        let result = match send_request(
            &mut inner,
            &self.server_name,
            "tools/call",
            params,
            self.timeout,
        ) {
            Ok(res) => res,
            Err(err) => return ToolResult::err(err),
        };

        format_tool_call_result(&result)
    }
}

fn write_json_line(
    inner: &mut ClientInner,
    server_name: &str,
    payload: &serde_json::Value,
) -> Result<(), String> {
    let stdin = inner
        .stdin
        .as_mut()
        .ok_or_else(|| format!("MCP server `{server_name}` stdin is closed"))?;
    let mut line = serde_json::to_string(payload)
        .map_err(|err| format!("failed to serialize JSON-RPC message: {err}"))?;
    line.push('\n');
    stdin
        .write_all(line.as_bytes())
        .map_err(|err| format!("failed to write to MCP server `{server_name}`: {err}"))?;
    stdin
        .flush()
        .map_err(|err| format!("failed to flush MCP server `{server_name}` stdin: {err}"))
}

fn send_notification(
    inner: &mut ClientInner,
    server_name: &str,
    method: &str,
    params: Option<serde_json::Value>,
) -> Result<(), String> {
    let mut msg = Map::new();
    msg.insert("jsonrpc".to_string(), json!("2.0"));
    msg.insert("method".to_string(), json!(method));
    if let Some(p) = params {
        msg.insert("params".to_string(), p);
    }
    write_json_line(inner, server_name, &serde_json::Value::Object(msg))
}

fn send_request(
    inner: &mut ClientInner,
    server_name: &str,
    method: &str,
    params: serde_json::Value,
    timeout: Duration,
) -> Result<serde_json::Value, String> {
    let id = inner.next_id;
    inner.next_id += 1;

    let req = json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": method,
        "params": params,
    });
    write_json_line(inner, server_name, &req)?;

    let deadline = Instant::now() + timeout;
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(format!(
                "MCP server `{server_name}` timed out waiting for `{method}` response after {}ms",
                timeout.as_millis()
            ));
        }

        let line = match inner.lines_rx.recv_timeout(remaining) {
            Ok(Ok(line)) => line,
            Ok(Err(err)) => {
                return Err(format!(
                    "MCP server `{server_name}` stdout read error: {err}"
                ));
            }
            Err(RecvTimeoutError::Timeout) => {
                return Err(format!(
                    "MCP server `{server_name}` timed out waiting for `{method}` response after {}ms",
                    timeout.as_millis()
                ));
            }
            Err(RecvTimeoutError::Disconnected) => {
                return Err(format!(
                    "MCP server `{server_name}` closed stdout before responding to `{method}`"
                ));
            }
        };

        if line.trim().is_empty() {
            continue;
        }
        let Ok(msg) = serde_json::from_str::<serde_json::Value>(&line) else {
            continue;
        };
        let Some(resp_id) = msg.get("id").and_then(serde_json::Value::as_u64) else {
            // Skip server notifications or messages without a numeric id.
            continue;
        };
        if resp_id != id {
            continue;
        }

        if let Some(err_obj) = msg.get("error") {
            let code = err_obj
                .get("code")
                .and_then(serde_json::Value::as_i64)
                .unwrap_or(-1);
            let message = err_obj
                .get("message")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("unknown JSON-RPC error");
            return Err(format!(
                "MCP server `{server_name}` `{method}` failed ({code}): {message}"
            ));
        }

        return Ok(msg
            .get("result")
            .cloned()
            .unwrap_or(serde_json::Value::Null));
    }
}

fn format_tool_call_result(result: &serde_json::Value) -> ToolResult {
    let is_error = result
        .get("isError")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);

    let mut parts = Vec::new();
    if let Some(items) = result.get("content").and_then(serde_json::Value::as_array) {
        for item in items {
            if let Some(text) = item.get("text").and_then(serde_json::Value::as_str) {
                parts.push(text.to_string());
            } else if let Some(res_text) = item
                .get("resource")
                .and_then(|r| r.get("text"))
                .and_then(serde_json::Value::as_str)
            {
                parts.push(res_text.to_string());
            } else if let Some(ty) = item.get("type").and_then(serde_json::Value::as_str) {
                parts.push(format!("[{ty} content]"));
            } else if let Ok(raw) = serde_json::to_string(item) {
                parts.push(raw);
            }
        }
    }

    let mut output = parts.join("\n");
    if output.is_empty()
        && let Some(structured) = result.get("structuredContent")
        && !structured.is_null()
        && let Ok(raw) = serde_json::to_string(structured)
    {
        output = raw;
    }
    if output.is_empty() {
        output = if is_error {
            "tool returned an error".to_string()
        } else {
            "(no output)".to_string()
        };
    }

    output = truncate_output(output, MAX_OUTPUT_BYTES);
    let brief = compact_brief(&output, is_error);
    ToolResult {
        output,
        is_error,
        brief,
    }
}

fn truncate_output(mut text: String, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text;
    }
    let suffix = "\n... (truncated, exceeded 50 KiB)";
    let keep = max_bytes.saturating_sub(suffix.len());
    let cut = floor_char_boundary(&text, keep);
    text.truncate(cut);
    text.push_str(suffix);
    text
}

fn floor_char_boundary(s: &str, idx: usize) -> usize {
    if idx >= s.len() {
        return s.len();
    }
    let mut i = idx;
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

fn compact_brief(output: &str, is_error: bool) -> String {
    let first_line = output.lines().next().unwrap_or("").trim();
    if first_line.is_empty() {
        return if is_error { "error" } else { "ok" }.to_string();
    }
    let mut brief: String = first_line.chars().take(BRIEF_MAX_CHARS).collect();
    if first_line.chars().count() > BRIEF_MAX_CHARS {
        brief.push_str("...");
    }
    brief
}

fn sanitize_ident(raw: &str) -> String {
    let out: String = raw
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if out.is_empty() {
        "tool".to_string()
    } else {
        out
    }
}

#[derive(Debug)]
struct RegisteredTool {
    info: McpToolInfo,
    client_idx: usize,
}

/// Registry of connected MCP servers and their namespaced tools.
#[derive(Debug)]
pub struct McpRegistry {
    clients: Vec<Arc<McpClient>>,
    tools: Vec<RegisteredTool>,
    by_name: BTreeMap<String, usize>,
}

impl McpRegistry {
    /// Connects to all configured MCP servers and discovers their tools.
    pub fn connect_all(configs: &[McpServerConfig]) -> Result<Self, String> {
        let mut seen_servers = BTreeSet::new();
        for cfg in configs {
            if !seen_servers.insert(cfg.name.clone()) {
                return Err(format!("duplicate MCP server name `{}`", cfg.name));
            }
        }

        let mut clients = Vec::with_capacity(configs.len());
        let mut tools = Vec::new();
        let mut by_name = BTreeMap::new();

        for (client_idx, cfg) in configs.iter().enumerate() {
            let client = Arc::new(McpClient::connect(cfg)?);
            let discovered = client.list_tools()?;
            let server_slug = sanitize_ident(&cfg.name);

            for raw_tool in discovered {
                let tool_slug = sanitize_ident(&raw_tool.name);
                let base_name = format!("mcp__{server_slug}__{tool_slug}");
                let mut exposed_name = base_name.clone();
                let mut suffix = 2usize;
                while by_name.contains_key(&exposed_name) {
                    exposed_name = format!("{base_name}_{suffix}");
                    suffix += 1;
                }

                let idx = tools.len();
                by_name.insert(exposed_name.clone(), idx);
                tools.push(RegisteredTool {
                    info: McpToolInfo {
                        server_name: cfg.name.clone(),
                        raw_name: raw_tool.name,
                        exposed_name,
                        description: raw_tool.description,
                        input_schema: raw_tool.input_schema,
                    },
                    client_idx,
                });
            }

            clients.push(client);
        }

        Ok(Self {
            clients,
            tools,
            by_name,
        })
    }

    pub fn is_empty(&self) -> bool {
        self.tools.is_empty()
    }

    pub fn contains(&self, exposed_name: &str) -> bool {
        self.by_name.contains_key(exposed_name.trim())
    }

    pub fn definitions(&self) -> Vec<Value> {
        self.tools
            .iter()
            .map(|t| t.info.to_openai_definition())
            .collect()
    }

    pub fn summary(&self) -> String {
        if self.tools.is_empty() {
            return format!("{} MCP server(s), 0 tools", self.clients.len());
        }
        self.tools
            .iter()
            .map(|t| t.info.exposed_name.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    }

    pub fn system_guidance(&self) -> String {
        if self.tools.is_empty() {
            return String::new();
        }
        format!(
            "You also have MCP tools ({}). Call them with JSON arguments matching their schemas.",
            self.summary()
        )
    }

    pub fn execute(&self, exposed_name: &str, args: Option<&Value>) -> ToolResult {
        let key = exposed_name.trim();
        let Some(&idx) = self.by_name.get(key) else {
            return ToolResult::err(format!("unknown MCP tool `{exposed_name}`"));
        };
        let entry = &self.tools[idx];
        self.clients[entry.client_idx].call_tool(&entry.info.raw_name, args)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "mantle-mcp-test-{name}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn mock_server_config(name: &str, script: &str, timeout: Duration) -> McpServerConfig {
        let mut cfg = McpServerConfig::new(
            name,
            if cfg!(windows) { "python" } else { "python3" },
            vec!["-u".to_string(), "-c".to_string(), script.to_string()],
        );
        cfg.timeout = timeout;
        cfg
    }

    const MOCK_MCP_SERVER_PY: &str = r#"
import json, sys, time

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    method = req.get("method")
    rid = req.get("id")
    if method == "initialize":
        resp = {
            "jsonrpc": "2.0",
            "id": rid,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "mock-py", "version": "0.1.0"},
            },
        }
        print(json.dumps(resp), flush=True)
    elif method == "notifications/initialized":
        continue
    elif method == "tools/list":
        cursor = (req.get("params") or {}).get("cursor")
        if cursor is None:
            resp = {
                "jsonrpc": "2.0",
                "id": rid,
                "result": {
                    "tools": [
                        {
                            "name": "echo.text",
                            "description": "Echo input text",
                            "inputSchema": {
                                "type": "object",
                                "properties": {"text": {"type": "string"}},
                                "required": ["text"],
                            },
                        }
                    ],
                    "nextCursor": "page2",
                },
            }
        else:
            resp = {
                "jsonrpc": "2.0",
                "id": rid,
                "result": {
                    "tools": [
                        {
                            "name": "fail",
                            "description": "Return an error",
                            "inputSchema": {"type": "object", "properties": {}},
                        },
                        {
                            "name": "big",
                            "description": "Return > 50 KiB",
                            "inputSchema": {"type": "object", "properties": {}},
                        },
                        {
                            "name": "slow",
                            "description": "Sleep past timeout",
                            "inputSchema": {"type": "object", "properties": {}},
                        },
                    ]
                },
            }
        print(json.dumps(resp), flush=True)
    elif method == "tools/call":
        params = req.get("params") or {}
        name = params.get("name")
        args = params.get("arguments") or {}
        if name == "echo.text":
            resp = {
                "jsonrpc": "2.0",
                "id": rid,
                "result": {
                    "content": [{"type": "text", "text": f"echo:{args.get('text', '')}"}],
                    "isError": False,
                },
            }
        elif name == "fail":
            resp = {
                "jsonrpc": "2.0",
                "id": rid,
                "result": {
                    "content": [{"type": "text", "text": "boom from tool"}],
                    "isError": True,
                },
            }
        elif name == "big":
            resp = {
                "jsonrpc": "2.0",
                "id": rid,
                "result": {
                    "content": [{"type": "text", "text": "x" * 70000}],
                    "isError": False,
                },
            }
        elif name == "slow":
            time.sleep(2.0)
            resp = {
                "jsonrpc": "2.0",
                "id": rid,
                "result": {"content": [{"type": "text", "text": "late"}], "isError": False},
            }
        else:
            resp = {
                "jsonrpc": "2.0",
                "id": rid,
                "error": {"code": -32601, "message": f"unknown tool {name}"},
            }
        print(json.dumps(resp), flush=True)
"#;

    #[test]
    fn parse_server_spec_handles_quotes_and_errors() {
        let cfg = parse_server_spec(r#"fs=npx -y @mcp/fs "/tmp/my dir""#).expect("parse");
        assert_eq!(cfg.name, "fs");
        assert_eq!(cfg.command, "npx");
        assert_eq!(cfg.args, vec!["-y", "@mcp/fs", "/tmp/my dir"]);

        assert!(parse_server_spec("missing-equals").is_err());
        assert!(parse_server_spec("=cmd").is_err());
        assert!(parse_server_spec("name=   ").is_err());
        assert!(parse_server_spec("name=\"unclosed").is_err());
    }

    #[test]
    fn load_mcp_config_reads_standard_json() {
        let dir = temp_dir("config");
        let path = dir.join("mcp.json");
        fs::write(
            &path,
            r#"{
                "mcpServers": {
                    "demo": {
                        "command": "python3",
                        "args": ["-u", "server.py"],
                        "env": {"FOO": "bar"}
                    }
                }
            }"#,
        )
        .expect("write config");

        let configs = load_mcp_config(&path).expect("load config");
        assert_eq!(configs.len(), 1);
        assert_eq!(configs[0].name, "demo");
        assert_eq!(configs[0].command, "python3");
        assert_eq!(configs[0].args, vec!["-u", "server.py"]);
        assert_eq!(configs[0].env.get("FOO").map(String::as_str), Some("bar"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn python_mock_mcp_server_handshake_discovery_call_error_timeout_and_drop() {
        let cfg = mock_server_config("demo.srv", MOCK_MCP_SERVER_PY, Duration::from_millis(250));
        let registry = McpRegistry::connect_all(&[cfg]).expect("connect mock MCP server");
        assert!(!registry.is_empty());

        // Namespacing sanitizes dots and prefixes with mcp__<server>__<tool>.
        assert!(registry.contains("mcp__demo_srv__echo_text"));
        assert!(registry.contains("mcp__demo_srv__fail"));
        assert!(registry.contains("mcp__demo_srv__big"));
        assert!(registry.contains("mcp__demo_srv__slow"));
        assert!(is_mcp_tool_name("mcp__demo_srv__echo_text"));

        let defs = registry.definitions();
        assert_eq!(defs.len(), 4);
        assert_eq!(
            defs[0]
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str),
            Some("mcp__demo_srv__echo_text")
        );

        let args = Value::Object(BTreeMap::from([(
            "text".to_string(),
            Value::String("hello".to_string()),
        )]));
        let ok = registry.execute("mcp__demo_srv__echo_text", Some(&args));
        assert!(!ok.is_error, "{ok:?}");
        assert_eq!(ok.output, "echo:hello");

        let err_res = registry.execute("mcp__demo_srv__fail", None);
        assert!(err_res.is_error);
        assert_eq!(err_res.output, "boom from tool");

        let big_res = registry.execute("mcp__demo_srv__big", None);
        assert!(!big_res.is_error);
        assert!(big_res.output.len() <= MAX_OUTPUT_BYTES);
        assert!(big_res.output.contains("truncated, exceeded 50 KiB"));

        let timeout_res = registry.execute("mcp__demo_srv__slow", None);
        assert!(timeout_res.is_error);
        assert!(
            timeout_res.output.contains("timed out"),
            "{}",
            timeout_res.output
        );

        drop(registry);
    }

    #[test]
    fn clean_shutdown_on_drop_terminates_child_process() {
        let dir = temp_dir("shutdown");
        let pid_file = dir.join("pid");
        let script = format!(
            r#"
import json, os, sys, time
with open({:?}, "w") as f:
    f.write(str(os.getpid()))
for line in sys.stdin:
    req = json.loads(line)
    if req.get("method") == "initialize":
        print(json.dumps({{"jsonrpc":"2.0","id":req["id"],"result":{{"protocolVersion":"2024-11-05","capabilities":{{}}}}}}), flush=True)
    elif req.get("method") == "tools/list":
        print(json.dumps({{"jsonrpc":"2.0","id":req["id"],"result":{{"tools":[]}}}}), flush=True)
time.sleep(30)
"#,
            pid_file.to_string_lossy()
        );

        let cfg = mock_server_config("sleeper", &script, Duration::from_secs(5));
        let registry = McpRegistry::connect_all(&[cfg]).expect("connect sleeper");
        let pid: u32 = fs::read_to_string(&pid_file)
            .expect("pid file")
            .trim()
            .parse()
            .expect("pid int");
        assert_ne!(pid, 0);
        #[cfg(windows)]
        let process = {
            use windows_sys::Win32::System::Threading::{OpenProcess, PROCESS_SYNCHRONIZE};
            // Keep a handle across Drop so PID reuse cannot affect the check.
            let handle = unsafe { OpenProcess(PROCESS_SYNCHRONIZE, 0, pid) };
            assert!(!handle.is_null(), "{}", std::io::Error::last_os_error());
            handle
        };
        drop(registry);

        #[cfg(windows)]
        {
            use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
            use windows_sys::Win32::System::Threading::WaitForSingleObject;
            // SAFETY: OpenProcess returned a valid handle with SYNCHRONIZE access.
            let result = unsafe { WaitForSingleObject(process, 200) };
            unsafe { CloseHandle(process) };
            assert_eq!(
                result, WAIT_OBJECT_0,
                "child {pid} still running after Drop"
            );
        }
        #[cfg(unix)]
        {
            let pid = i32::try_from(pid).expect("Unix pid");
            // Give the OS a brief moment to reap the terminated child.
            let mut alive = true;
            for _ in 0..20 {
                let rc = unsafe { libc::kill(pid, 0) };
                if rc != 0 {
                    alive = false;
                    break;
                }
                thread::sleep(Duration::from_millis(10));
            }
            assert!(
                !alive,
                "child process {pid} should be terminated after Drop"
            );
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
