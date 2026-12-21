//! Built-in workspace tools (`read`, `grep`, `find`, `ls`, `write`, `edit`, `bash`),
//! their JSON schemas, and a multi-format parser for model tool calls.

pub mod defs;
pub mod exec;
pub mod mcp;
pub mod parse;

use std::fmt;
use std::path::Path;

use crate::template::Value;

/// Built-in tools available to `mantle run --agent` / `--tools`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ToolName {
    Read,
    Grep,
    Find,
    Ls,
    Write,
    Edit,
    Bash,
}

impl ToolName {
    /// All built-in read-only tools in canonical display order.
    pub const READ_ONLY: [Self; 4] = [Self::Read, Self::Grep, Self::Find, Self::Ls];
    /// All built-in tools (read-only + mutating) in canonical display order.
    pub const ALL: [Self; 7] = [
        Self::Read,
        Self::Grep,
        Self::Find,
        Self::Ls,
        Self::Write,
        Self::Edit,
        Self::Bash,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Read => "read",
            Self::Grep => "grep",
            Self::Find => "find",
            Self::Ls => "ls",
            Self::Write => "write",
            Self::Edit => "edit",
            Self::Bash => "bash",
        }
    }

    pub const fn is_mutating(self) -> bool {
        matches!(self, Self::Write | Self::Edit | Self::Bash)
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "read" => Some(Self::Read),
            "grep" => Some(Self::Grep),
            "find" => Some(Self::Find),
            "ls" => Some(Self::Ls),
            "write" => Some(Self::Write),
            "edit" => Some(Self::Edit),
            "bash" => Some(Self::Bash),
            _ => None,
        }
    }
}

impl fmt::Display for ToolName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The enabled set of built-in tools for a run or conversation.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ToolSet {
    tools: Vec<ToolName>,
}

impl ToolSet {
    pub fn none() -> Self {
        Self { tools: Vec::new() }
    }

    pub fn read_only() -> Self {
        Self {
            tools: ToolName::READ_ONLY.to_vec(),
        }
    }

    pub fn read_write() -> Self {
        Self {
            tools: ToolName::ALL.to_vec(),
        }
    }

    /// Parses a comma-separated tool specification such as `read,grep`, `rw`,
    /// `coding`, `readonly`, `all`, or `off`.
    pub fn parse_list(spec: &str) -> Result<Self, String> {
        let trimmed = spec.trim();
        if trimmed.is_empty() {
            return Ok(Self::none());
        }
        let items: Vec<&str> = trimmed
            .split(',')
            .map(str::trim)
            .filter(|item| !item.is_empty())
            .collect();
        if items.is_empty() {
            return Err(format!(
                "invalid tool list `{spec}`; expected tool names, `readonly`, `rw`, or `off`"
            ));
        }
        let is_off = |s: &str| s.eq_ignore_ascii_case("none") || s.eq_ignore_ascii_case("off");
        if items.iter().any(|s| is_off(s)) {
            if items.iter().all(|s| is_off(s)) {
                return Ok(Self::none());
            }
            return Err("cannot combine `off`/`none` with other tools".to_string());
        }
        let mut selected = Vec::new();
        for item in items {
            if item.eq_ignore_ascii_case("all")
                || item.eq_ignore_ascii_case("readonly")
                || item.eq_ignore_ascii_case("read-only")
                || item.eq_ignore_ascii_case("on")
            {
                for tool in ToolName::READ_ONLY {
                    if !selected.contains(&tool) {
                        selected.push(tool);
                    }
                }
                continue;
            }
            if item.eq_ignore_ascii_case("rw")
                || item.eq_ignore_ascii_case("coding")
                || item.eq_ignore_ascii_case("read-write")
                || item.eq_ignore_ascii_case("readwrite")
            {
                for tool in ToolName::ALL {
                    if !selected.contains(&tool) {
                        selected.push(tool);
                    }
                }
                continue;
            }
            let Some(tool) = ToolName::from_name(item) else {
                let valid = ToolName::ALL
                    .iter()
                    .map(|t| t.as_str())
                    .collect::<Vec<_>>()
                    .join(", ");
                return Err(format!(
                    "unknown tool `{item}`; available tools: {valid} (or `readonly`, `rw`, `coding`, `off`)"
                ));
            };
            if !selected.contains(&tool) {
                selected.push(tool);
            }
        }
        selected.sort();
        Ok(Self { tools: selected })
    }

    pub fn is_empty(&self) -> bool {
        self.tools.is_empty()
    }

    pub fn contains(&self, tool: ToolName) -> bool {
        self.tools.contains(&tool)
    }

    pub fn names(&self) -> &[ToolName] {
        &self.tools
    }

    /// Comma-separated list of enabled tool names.
    pub fn summary(&self) -> String {
        self.tools
            .iter()
            .map(|t| t.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// OpenAI-compatible function-tool schemas for the enabled tools.
    pub fn definitions(&self) -> Vec<Value> {
        self.tools.iter().map(|&t| defs::schema_for(t)).collect()
    }

    /// Short system-prompt note describing the enabled tools and working directory.
    pub fn system_guidance(&self, workdir: &Path) -> String {
        defs::system_guidance(self, workdir)
    }
}

/// Output of one tool invocation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolResult {
    /// Text fed back to the model in the `role: "tool"` message.
    pub output: String,
    /// True when execution failed (still returned to the model so it can recover).
    pub is_error: bool,
    /// Compact one-line summary for stderr status output.
    pub brief: String,
}

impl ToolResult {
    pub fn ok(output: String, brief: impl Into<String>) -> Self {
        Self {
            output,
            is_error: false,
            brief: brief.into(),
        }
    }

    pub fn err(message: impl Into<String>) -> Self {
        let msg = message.into();
        let brief = msg.lines().next().unwrap_or("error").to_string();
        Self {
            output: format!("Error: {msg}"),
            is_error: true,
            brief,
        }
    }
}

/// Executes a tool call if `name` is enabled in `set`.
pub fn execute(set: &ToolSet, workdir: &Path, name: &str, args: Option<&Value>) -> ToolResult {
    let Some(tool) = ToolName::from_name(name) else {
        return if set.is_empty() {
            ToolResult::err(format!("unknown tool `{name}` (no tools are enabled)"))
        } else {
            ToolResult::err(format!(
                "unknown tool `{name}`; enabled tools: {}",
                set.summary()
            ))
        };
    };
    if !set.contains(tool) {
        return if set.is_empty() {
            ToolResult::err(format!(
                "tool `{name}` is not enabled (no tools are enabled)"
            ))
        } else {
            ToolResult::err(format!(
                "tool `{name}` is not enabled; enabled tools: {}",
                set.summary()
            ))
        };
    }
    match tool {
        ToolName::Read => exec::read(workdir, args),
        ToolName::Grep => exec::grep(workdir, args),
        ToolName::Find => exec::find(workdir, args),
        ToolName::Ls => exec::ls(workdir, args),
        ToolName::Write => exec::write(workdir, args),
        ToolName::Edit => exec::edit(workdir, args),
        ToolName::Bash => exec::bash(workdir, args),
    }
}

/// Formats a compact one-line description of a tool call for stderr status and
/// `--confirm` prompts.
pub fn format_call_summary(name: &str, args: Option<&Value>) -> String {
    let map = args.and_then(Value::as_object);
    let get_str = |k: &str| map.and_then(|m| m.get(k)).and_then(Value::as_str);
    let get_int = |k: &str| {
        map.and_then(|m| m.get(k)).and_then(|v| match v {
            Value::Number(n) if n.is_finite() && *n >= 0.0 => Some(*n as usize),
            Value::String(s) => s.trim().parse::<usize>().ok(),
            _ => None,
        })
    };
    match ToolName::from_name(name) {
        Some(ToolName::Read) => {
            let path = format_arg_token(get_str("path").unwrap_or("?"));
            let offset = get_int("offset").map(|n| n.max(1));
            let limit = get_int("limit").map(|n| n.max(1));
            match (offset, limit) {
                (Some(offset), Some(limit)) => format!("read {path} (lines {offset}..+{limit})"),
                (Some(offset), None) => format!("read {path} (from line {offset})"),
                (None, Some(limit)) => format!("read {path} (limit {limit})"),
                (None, None) => format!("read {path}"),
            }
        }
        Some(ToolName::Grep) => {
            let pattern = get_str("pattern").unwrap_or("?");
            let path = format_arg_token(get_str("path").unwrap_or("."));
            match get_str("glob") {
                Some(glob) => {
                    let glob = format_arg_token(glob);
                    format!("grep {pattern:?} in {path} ({glob})")
                }
                None => format!("grep {pattern:?} in {path}"),
            }
        }
        Some(ToolName::Find) => {
            let pattern = get_str("pattern").unwrap_or("?");
            let path = format_arg_token(get_str("path").unwrap_or("."));
            format!("find {pattern:?} in {path}")
        }
        Some(ToolName::Ls) => {
            let path = format_arg_token(get_str("path").unwrap_or("."));
            format!("ls {path}")
        }
        Some(ToolName::Write) => {
            let path = format_arg_token(get_str("path").unwrap_or("?"));
            let bytes = get_str("content").map_or(0, str::len);
            format!("write {path} ({bytes} bytes)")
        }
        Some(ToolName::Edit) => {
            let path = format_arg_token(get_str("path").unwrap_or("?"));
            let replace_all = map
                .and_then(|m| m.get("replace_all"))
                .is_some_and(|v| matches!(v, Value::Bool(true)));
            if replace_all {
                format!("edit {path} (replace_all)")
            } else {
                format!("edit {path}")
            }
        }
        Some(ToolName::Bash) => {
            let cmd = get_str("command").unwrap_or("?");
            let preview: String = cmd.chars().take(60).collect();
            let suffix = if cmd.chars().count() > 60 { "..." } else { "" };
            format!("bash {:?}{suffix}", preview)
        }
        None => {
            let label = format_arg_token(name);
            match args {
                Some(v) => match crate::template::json_string(v) {
                    Ok(json) => format!("{label} {json}"),
                    Err(_) => label,
                },
                None => label,
            }
        }
    }
}

fn format_arg_token(s: &str) -> String {
    if s.is_empty() || s.chars().any(|c| c.is_whitespace() || c.is_control()) {
        format!("{s:?}")
    } else {
        s.to_string()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    fn obj(pairs: &[(&str, Value)]) -> Value {
        Value::Object(
            pairs
                .iter()
                .map(|(k, v)| ((*k).to_string(), v.clone()))
                .collect::<BTreeMap<_, _>>(),
        )
    }

    #[test]
    fn tool_set_parses_names_and_aliases() {
        assert_eq!(ToolSet::parse_list("all").unwrap(), ToolSet::read_only());
        assert_eq!(
            ToolSet::parse_list("readonly").unwrap(),
            ToolSet::read_only()
        );
        assert_eq!(ToolSet::parse_list("off").unwrap(), ToolSet::none());
        assert_eq!(ToolSet::parse_list("off,").unwrap(), ToolSet::none());
        assert_eq!(ToolSet::parse_list("none, ").unwrap(), ToolSet::none());
        assert_eq!(ToolSet::parse_list("").unwrap(), ToolSet::none());

        let subset = ToolSet::parse_list("ls, read, ls").unwrap();
        assert_eq!(subset.names(), &[ToolName::Read, ToolName::Ls]);
        assert_eq!(subset.summary(), "read, ls");

        let err = ToolSet::parse_list("read,bogus").unwrap_err();
        assert!(err.contains("unknown tool `bogus`"), "{err}");

        assert_eq!(ToolSet::parse_list("rw").unwrap(), ToolSet::read_write());
        assert_eq!(
            ToolSet::parse_list("coding").unwrap(),
            ToolSet::read_write()
        );
        let rw_subset = ToolSet::parse_list("read,write,edit,bash").unwrap();
        assert_eq!(
            rw_subset.names(),
            &[
                ToolName::Read,
                ToolName::Write,
                ToolName::Edit,
                ToolName::Bash
            ]
        );

        let commas = ToolSet::parse_list(",,,").unwrap_err();
        assert!(commas.contains("invalid tool list"), "{commas}");

        let conflict = ToolSet::parse_list("read,off").unwrap_err();
        assert!(conflict.contains("cannot combine"), "{conflict}");
    }

    #[test]
    fn disabled_tool_returns_clear_error() {
        let set = ToolSet::parse_list("read").unwrap();
        let res = execute(&set, Path::new("."), "ls", None);
        assert!(res.is_error);
        assert!(res.output.contains("not enabled"), "{}", res.output);

        let empty = ToolSet::none();
        let res = execute(&empty, Path::new("."), "read", None);
        assert!(res.is_error);
        assert_eq!(
            res.output,
            "Error: tool `read` is not enabled (no tools are enabled)"
        );

        let unknown = execute(&empty, Path::new("."), "bogus", None);
        assert!(unknown.is_error);
        assert_eq!(
            unknown.output,
            "Error: unknown tool `bogus` (no tools are enabled)"
        );
    }

    #[test]
    fn format_call_summary_normalizes_clamps_and_escapes() {
        let read_args = obj(&[
            ("path", Value::String("my dir/file\n\x1b[31m.rs".into())),
            ("offset", Value::Number(0.0)),
            ("limit", Value::Number(0.0)),
        ]);
        let summary = format_call_summary(" READ ", Some(&read_args));
        assert_eq!(
            summary,
            "read \"my dir/file\\n\\u{1b}[31m.rs\" (lines 1..+1)"
        );

        let grep_args = obj(&[
            ("pattern", Value::String("fn".into())),
            ("path", Value::String("src dir".into())),
            ("glob", Value::String("*.rs\n".into())),
        ]);
        assert_eq!(
            format_call_summary("GREP", Some(&grep_args)),
            "grep \"fn\" in \"src dir\" (\"*.rs\\n\")"
        );

        let clean = obj(&[("path", Value::String("src/main.rs".into()))]);
        assert_eq!(
            format_call_summary("read", Some(&clean)),
            "read src/main.rs"
        );
    }
}
