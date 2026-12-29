//! OpenAI-compatible JSON schemas and prompt guidance for the built-in tools.

use std::collections::BTreeMap;
use std::path::Path;

use crate::template::Value;
use crate::tools::{ToolName, ToolSet};

/// Returns the OpenAI function-tool definition for `tool`.
pub fn schema_for(tool: ToolName) -> Value {
    match tool {
        ToolName::Read => function_tool(
            "read",
            "Read the contents of a text file (up to 16 MiB). Output is truncated to 2000 lines or 50 KiB. Use offset and limit to read large files in chunks.",
            &[
                (
                    "path",
                    prop(
                        "string",
                        "Path to the file to read (relative to the working directory or absolute inside it; paths outside the working directory are rejected).",
                    ),
                ),
                (
                    "offset",
                    prop(
                        "integer",
                        "1-indexed line number to start reading from (default: 1).",
                    ),
                ),
                (
                    "limit",
                    prop(
                        "integer",
                        "Maximum number of lines to read (default: 2000).",
                    ),
                ),
            ],
            &["path"],
        ),
        ToolName::Grep => function_tool(
            "grep",
            "Search file contents for a pattern and return matching lines with file paths and line numbers. Output is truncated to 100 matches or 50 KiB.",
            &[
                (
                    "pattern",
                    prop(
                        "string",
                        "Regular expression (or literal string when literal is true) to search for.",
                    ),
                ),
                (
                    "path",
                    prop(
                        "string",
                        "File or directory to search in (default: current working directory).",
                    ),
                ),
                (
                    "glob",
                    prop(
                        "string",
                        "Filter files by glob pattern, e.g. '*.rs' or '**/*.toml'.",
                    ),
                ),
                (
                    "ignore_case",
                    prop("boolean", "Case-insensitive search (default: false)."),
                ),
                (
                    "literal",
                    prop(
                        "boolean",
                        "Treat pattern as a literal string instead of a regex (default: false).",
                    ),
                ),
                (
                    "context",
                    prop(
                        "integer",
                        "Number of context lines to show before and after each match (default: 0).",
                    ),
                ),
                (
                    "limit",
                    prop(
                        "integer",
                        "Maximum number of matches to return (default: 100).",
                    ),
                ),
            ],
            &["pattern"],
        ),
        ToolName::Find => function_tool(
            "find",
            "Find files and directories matching a glob pattern (skips .git, target, node_modules, .venv, venv, dist, build, vendor, out, and __pycache__ unless named in the pattern or path). Returns sorted paths relative to the working directory, truncated to 1000 results or 50 KiB.",
            &[
                (
                    "pattern",
                    prop(
                        "string",
                        "Glob pattern to match, e.g. '*.rs', 'Cargo.toml', or 'src/**/*.rs'.",
                    ),
                ),
                (
                    "path",
                    prop(
                        "string",
                        "Directory to search in (default: current working directory).",
                    ),
                ),
                (
                    "limit",
                    prop(
                        "integer",
                        "Maximum number of results to return (default: 1000).",
                    ),
                ),
            ],
            &["pattern"],
        ),
        ToolName::Ls => function_tool(
            "ls",
            "List files and directories in a path, sorted alphabetically with '/' suffix on directories. Output is truncated to 500 entries or 50 KiB.",
            &[
                (
                    "path",
                    prop(
                        "string",
                        "Directory to list (default: current working directory).",
                    ),
                ),
                (
                    "limit",
                    prop(
                        "integer",
                        "Maximum number of entries to return (default: 500).",
                    ),
                ),
            ],
            &[],
        ),
        ToolName::Write => function_tool(
            "write",
            "Create or overwrite a text file inside the working directory. Missing parent directories inside the working directory are created automatically.",
            &[
                (
                    "path",
                    prop(
                        "string",
                        "Path to the file to write (relative to the working directory or absolute inside it; paths outside the working directory are rejected).",
                    ),
                ),
                ("content", prop("string", "Full file content to write.")),
            ],
            &["path", "content"],
        ),
        ToolName::Edit => function_tool(
            "edit",
            "Perform an exact search-and-replace in an existing UTF-8 file inside the working directory. Fails if old_text is not found, or if it matches multiple times when replace_all is false.",
            &[
                (
                    "path",
                    prop(
                        "string",
                        "Path to the file to edit (relative to the working directory or absolute inside it).",
                    ),
                ),
                (
                    "old_text",
                    prop("string", "Exact text to find and replace."),
                ),
                ("new_text", prop("string", "Replacement text.")),
                (
                    "replace_all",
                    prop(
                        "boolean",
                        "Replace all occurrences instead of requiring a unique match (default: false).",
                    ),
                ),
            ],
            &["path", "old_text", "new_text"],
        ),
        ToolName::Bash => function_tool(
            "bash",
            "Execute a shell command (`sh -c`) in the working directory with a configurable timeout (default: 30s) and bounded output (50 KiB). Returns stdout, stderr, and exit code.",
            &[
                (
                    "command",
                    prop("string", "Shell command to execute via `sh -c`."),
                ),
                (
                    "timeout_secs",
                    prop("integer", "Timeout in seconds (default: 30, max: 300)."),
                ),
            ],
            &["command"],
        ),
    }
}

/// Concise system-prompt instructions appended when built-in tools are enabled.
pub fn system_guidance(set: &ToolSet, workdir: &Path) -> String {
    if set.is_empty() {
        return String::new();
    }
    let has_mutating = set.names().iter().any(|t| t.is_mutating());
    if has_mutating {
        format!(
            "You have workspace tools ({}) rooted at {}. Paths outside that root are rejected.\n\
             Use these tools to inspect, edit, write, and run commands in the workspace. \
             Do not guess file contents or paths you have not checked.",
            set.summary(),
            workdir.display()
        )
    } else {
        format!(
            "You have read-only workspace tools ({}) rooted at {}. Paths outside that root are rejected.\n\
             Use these tools to inspect files and search the workspace before answering questions about it. \
             Do not guess file contents or paths you have not checked.",
            set.summary(),
            workdir.display()
        )
    }
}

fn prop(ty: &str, description: &str) -> Value {
    Value::Object(BTreeMap::from([
        ("type".to_string(), Value::String(ty.to_string())),
        (
            "description".to_string(),
            Value::String(description.to_string()),
        ),
    ]))
}

fn function_tool(
    name: &str,
    description: &str,
    properties: &[(&str, Value)],
    required: &[&str],
) -> Value {
    let props: BTreeMap<String, Value> = properties
        .iter()
        .map(|(k, v)| ((*k).to_string(), v.clone()))
        .collect();
    let mut params = BTreeMap::from([
        ("type".to_string(), Value::String("object".to_string())),
        ("properties".to_string(), Value::Object(props)),
    ]);
    if !required.is_empty() {
        params.insert(
            "required".to_string(),
            Value::Array(
                required
                    .iter()
                    .map(|r| Value::String((*r).to_string()))
                    .collect(),
            ),
        );
    }
    let function = BTreeMap::from([
        ("name".to_string(), Value::String(name.to_string())),
        (
            "description".to_string(),
            Value::String(description.to_string()),
        ),
        ("parameters".to_string(), Value::Object(params)),
    ]);
    Value::Object(BTreeMap::from([
        ("type".to_string(), Value::String("function".to_string())),
        ("function".to_string(), Value::Object(function)),
    ]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_builtin_tool_has_valid_openai_schema() {
        let set = ToolSet::read_only();
        let defs = set.definitions();
        assert_eq!(defs.len(), 4);
        for (tool, def) in ToolName::READ_ONLY.iter().zip(&defs) {
            assert_eq!(def.get("type").and_then(Value::as_str), Some("function"));
            let fn_obj = def.get("function").expect("function");
            assert_eq!(
                fn_obj.get("name").and_then(Value::as_str),
                Some(tool.as_str())
            );
            let desc = fn_obj
                .get("description")
                .and_then(Value::as_str)
                .expect("description");
            assert!(!desc.is_empty());
            match tool {
                ToolName::Read => assert!(desc.contains("16 MiB"), "{desc}"),
                ToolName::Ls => assert!(desc.contains("50 KiB"), "{desc}"),
                ToolName::Find => {
                    assert!(desc.contains(".git"), "{desc}");
                    assert!(desc.contains("working directory"), "{desc}");
                }
                ToolName::Grep => assert!(desc.contains("50 KiB"), "{desc}"),
                ToolName::Write | ToolName::Edit | ToolName::Bash => {}
            }
            let params = fn_obj.get("parameters").expect("parameters");
            assert_eq!(params.get("type").and_then(Value::as_str), Some("object"));
            assert!(
                params
                    .get("properties")
                    .and_then(Value::as_object)
                    .is_some()
            );
        }
    }
}
