//! Implementations of the built-in workspace tools: `read`, `grep`, `find`, `ls`,
//! `write`, `edit`, and `bash`.
//!
//! Output is deterministic (sorted entries/paths) and bounded in both item count
//! and byte size so tool responses cannot overwhelm a model's context window.

use std::borrow::Cow;
use std::collections::VecDeque;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read};
use std::ops::ControlFlow;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use crate::skip_dirs::{SKIP_DIRS, is_skipped_dir};
use crate::template::Value;
use crate::tools::ToolResult;

/// Byte cap on a single tool response (50 KiB, matching Pi).
pub const MAX_OUTPUT_BYTES: usize = 50 * 1024;
const MAX_FILE_READ_BYTES: u64 = 16 * 1024 * 1024;
/// Maximum stderr bytes retained from `rg` (16 KiB).
const MAX_RG_STDERR_BYTES: u64 = 16 * 1024;
/// Bytes inspected for NUL bytes when rejecting binary files.
const BINARY_PROBE_BYTES: usize = 8 * 1024;
/// Default line cap for `read`.
pub const DEFAULT_READ_LIMIT: usize = 2000;
/// Default match cap for `grep`.
pub const DEFAULT_GREP_LIMIT: usize = 100;
/// Maximum characters kept on a single `grep` output line.
pub const MAX_GREP_LINE_CHARS: usize = 500;
const GREP_TEXT_PREFIX: usize = 4 * MAX_GREP_LINE_CHARS;
/// Default result cap for `find`.
pub const DEFAULT_FIND_LIMIT: usize = 1000;
/// Default entry cap for `ls`.
pub const DEFAULT_LS_LIMIT: usize = 500;
/// Default timeout for `bash` commands (seconds).
pub const DEFAULT_BASH_TIMEOUT_SECS: usize = 30;
/// Maximum allowed timeout for `bash` commands (seconds).
pub const MAX_BASH_TIMEOUT_SECS: usize = 300;

/// Reads a text file with optional 1-indexed `offset` and `limit`.
pub fn read(workdir: &Path, args: Option<&Value>) -> ToolResult {
    read_with_cap(workdir, args, MAX_FILE_READ_BYTES)
}

fn read_with_cap(workdir: &Path, args: Option<&Value>, max_file_bytes: u64) -> ToolResult {
    let Some(raw_path) = arg_str(args, "path")
        .map(str::trim)
        .filter(|p| !p.strip_prefix('@').unwrap_or(p).trim().is_empty())
    else {
        return ToolResult::err("missing required parameter `path`");
    };
    let offset = arg_usize(args, "offset").unwrap_or(1).max(1);
    let limit = arg_usize(args, "limit")
        .unwrap_or(DEFAULT_READ_LIMIT)
        .max(1);
    let workdir = match canonical_workdir(workdir) {
        Ok(dir) => dir,
        Err(err) => return err,
    };
    let path = match resolve_confined(&workdir, Some(raw_path)) {
        Ok(path) => path,
        Err(err) => return err,
    };

    let meta = match fs::metadata(&path) {
        Ok(m) => m,
        Err(err) => return ToolResult::err(format!("{}: {err}", display_rel(&workdir, &path))),
    };
    if meta.is_dir() {
        return ToolResult::err(format!(
            "{} is a directory; use `ls` to list its entries",
            display_rel(&workdir, &path)
        ));
    }
    if !meta.is_file() {
        return ToolResult::err(format!(
            "{} is not a regular file",
            display_rel(&workdir, &path)
        ));
    }

    let file = match File::open(&path) {
        Ok(f) => f,
        Err(err) => return ToolResult::err(format!("{}: {err}", display_rel(&workdir, &path))),
    };
    let mut raw = Vec::new();
    if let Err(err) = file
        .take(max_file_bytes.saturating_add(1))
        .read_to_end(&mut raw)
    {
        return ToolResult::err(format!("{}: {err}", display_rel(&workdir, &path)));
    }
    let capped_read = (raw.len() as u64) > max_file_bytes;
    if capped_read {
        raw.truncate(max_file_bytes as usize);
    }
    let probe = &raw[..raw.len().min(BINARY_PROBE_BYTES)];
    if probe.contains(&0) {
        return ToolResult::err(format!(
            "{} appears to be a binary file",
            display_rel(&workdir, &path)
        ));
    }
    if capped_read {
        if let Some(last_nl) = raw.iter().rposition(|&b| b == b'\n') {
            raw.truncate(last_nl + 1);
        } else {
            trim_incomplete_utf8_tail(&mut raw);
        }
    }

    let lines = raw.split_inclusive(|&b| b == b'\n');
    let total = lines.clone().count();
    if total == 0 {
        return ToolResult::ok("(empty file)".to_string(), "empty file");
    }
    if offset > total {
        let suffix = if capped_read {
            "+ (exceeds 16 MiB read cap)"
        } else {
            ""
        };
        return ToolResult::err(format!(
            "offset {offset} is beyond end of file ({total}{suffix} lines)"
        ));
    }

    let start_idx = offset - 1;
    let mut out = String::new();
    let mut shown = 0usize;
    let mut truncated_by_bytes = false;
    let mut truncated_line_len = None;

    for bytes in lines.skip(start_idx).take(limit) {
        let line = String::from_utf8_lossy(line_body(bytes));
        let sep = usize::from(!out.is_empty());
        if out.len() + sep + line.len() > MAX_OUTPUT_BYTES {
            if shown == 0 {
                let cut = floor_char_boundary(&line, MAX_OUTPUT_BYTES);
                out.push_str(&line[..cut]);
                shown = 1;
                truncated_line_len = Some(line.len());
            }
            truncated_by_bytes = true;
            break;
        }
        if sep > 0 {
            out.push('\n');
        }
        out.push_str(&line);
        shown += 1;
    }

    let last_line = start_idx + shown;
    let has_more = last_line < total || capped_read;
    if let Some(line_len) = truncated_line_len {
        let cont = if offset < total {
            format!(" Use offset={} to continue.", offset + 1)
        } else if capped_read {
            " File exceeds 16 MiB read cap; use grep to search further.".to_string()
        } else {
            String::new()
        };
        out.push_str(&format!(
            "\n\n[Line {offset} truncated to {} KiB ({line_len} total bytes on line).{cont}]",
            MAX_OUTPUT_BYTES / 1024
        ));
    } else if last_line < total {
        let next = last_line + 1;
        let reason = if truncated_by_bytes {
            format!(" ({} KiB limit)", MAX_OUTPUT_BYTES / 1024)
        } else {
            String::new()
        };
        let suffix = if capped_read { "+" } else { "" };
        out.push_str(&format!(
            "\n\n[Showing lines {offset}-{last_line} of {total}{suffix}{reason}. Use offset={next} to continue.]"
        ));
    } else if capped_read {
        out.push_str(&format!(
            "\n\n[File exceeds 16 MiB read cap; stopped at line {total}. Use grep to search further.]"
        ));
    }

    let brief = if has_more {
        let suffix = if capped_read { "+" } else { "" };
        format!("lines {offset}-{last_line} of {total}{suffix}")
    } else if shown == 1 {
        "1 line".to_string()
    } else {
        format!("{shown} lines")
    };
    ToolResult::ok(out, brief)
}

fn line_body(bytes: &[u8]) -> &[u8] {
    match bytes {
        [body @ .., b'\r', b'\n'] | [body @ .., b'\n'] => body,
        _ => bytes,
    }
}

/// Drops an incomplete multi-byte UTF-8 sequence split at the end of a capped read.
fn trim_incomplete_utf8_tail(raw: &mut Vec<u8>) {
    let len = raw.len();
    if len == 0 {
        return;
    }
    // Walk back across at most 3 UTF-8 continuation bytes (`10xxxxxx`).
    let mut lead_idx = len - 1;
    let min_idx = len.saturating_sub(4);
    while lead_idx > min_idx && (raw[lead_idx] & 0xC0) == 0x80 {
        lead_idx -= 1;
    }
    let lead = raw[lead_idx];
    let expected = if lead < 0x80 {
        1
    } else if (lead & 0xE0) == 0xC0 {
        2
    } else if (lead & 0xF0) == 0xE0 {
        3
    } else if (lead & 0xF8) == 0xF0 {
        4
    } else {
        return;
    };
    if len - lead_idx < expected {
        raw.truncate(lead_idx);
    }
}

/// Lists directory entries sorted alphabetically, with `/` on directories.
pub fn ls(workdir: &Path, args: Option<&Value>) -> ToolResult {
    let raw_path = arg_str(args, "path");
    let limit = arg_usize(args, "limit").unwrap_or(DEFAULT_LS_LIMIT).max(1);
    let workdir = match canonical_workdir(workdir) {
        Ok(dir) => dir,
        Err(err) => return err,
    };
    let path = match resolve_confined(&workdir, raw_path) {
        Ok(path) => path,
        Err(err) => return err,
    };

    let meta = match fs::metadata(&path) {
        Ok(m) => m,
        Err(err) => return ToolResult::err(format!("{}: {err}", display_rel(&workdir, &path))),
    };
    if !meta.is_dir() {
        return ToolResult::err(format!(
            "{} is not a directory; use `read` to inspect a file",
            display_rel(&workdir, &path)
        ));
    }

    let dir = match fs::read_dir(&path) {
        Ok(d) => d,
        Err(err) => return ToolResult::err(format!("{}: {err}", display_rel(&workdir, &path))),
    };

    let mut raw_entries = Vec::new();
    for item in dir {
        let Ok(entry) = item else {
            continue;
        };
        let name = entry.file_name().to_string_lossy().into_owned();
        let is_dir = entry
            .file_type()
            .map(|ft| ft.is_dir() || (ft.is_symlink() && entry.path().is_dir()))
            .unwrap_or(false);
        raw_entries.push((name, is_dir));
    }
    raw_entries.sort_by(|(a, _), (b, _)| {
        a.to_ascii_lowercase()
            .cmp(&b.to_ascii_lowercase())
            .then_with(|| a.cmp(b))
    });
    let entries: Vec<String> = raw_entries
        .into_iter()
        .map(|(mut name, is_dir)| {
            if is_dir {
                name.push('/');
            }
            name
        })
        .collect();

    if entries.is_empty() {
        return ToolResult::ok("(empty directory)".to_string(), "empty");
    }

    let total = entries.len();
    let (mut out, shown, by_bytes) = join_bounded(&entries, limit, MAX_OUTPUT_BYTES);
    let truncated = shown < total;
    if truncated {
        if by_bytes {
            out.push_str(&format!(
                "\n\n[Showing {shown} of {total} entries ({} KiB limit). Narrow path to see more.]",
                MAX_OUTPUT_BYTES / 1024
            ));
        } else {
            out.push_str(&format!(
                "\n\n[Showing {shown} of {total} entries. Use limit={total} or narrow path to see more.]"
            ));
        }
    }

    let brief = if truncated {
        format!("{shown} of {total} entries")
    } else if shown == 1 {
        "1 entry".to_string()
    } else {
        format!("{shown} entries")
    };
    ToolResult::ok(out, brief)
}

/// Finds files and directories matching a glob pattern, sorted deterministically.
pub fn find(workdir: &Path, args: Option<&Value>) -> ToolResult {
    let Some(raw_pattern) = arg_str(args, "pattern").filter(|p| !p.trim().is_empty()) else {
        return ToolResult::err("missing required parameter `pattern`");
    };
    let trimmed_pattern = raw_pattern.trim();
    let dirs_only = trimmed_pattern.ends_with('/');
    let norm_pattern = trimmed_pattern
        .trim_start_matches("./")
        .trim_end_matches('/');
    if norm_pattern.is_empty() {
        return ToolResult::err("missing required parameter `pattern`");
    }

    let raw_path = arg_str(args, "path");
    let limit = arg_usize(args, "limit")
        .unwrap_or(DEFAULT_FIND_LIMIT)
        .max(1);
    let workdir = match canonical_workdir(workdir) {
        Ok(dir) => dir,
        Err(err) => return err,
    };
    let root = match resolve_confined(&workdir, raw_path) {
        Ok(root) => root,
        Err(err) => return err,
    };

    let meta = match fs::metadata(&root) {
        Ok(m) => m,
        Err(err) => return ToolResult::err(format!("{}: {err}", display_rel(&workdir, &root))),
    };
    if !meta.is_dir() {
        return ToolResult::err(format!(
            "{} is not a directory",
            display_rel(&workdir, &root)
        ));
    }
    if let Err(err) = fs::read_dir(&root) {
        return ToolResult::err(format!("{}: {err}", display_rel(&workdir, &root)));
    }

    let mut results = Vec::new();
    let mut hit_limit = false;
    let mut ctx = FindContext {
        workdir: &workdir,
        root: &root,
        pattern: norm_pattern,
        matcher: GlobMatcher::new(norm_pattern),
        dirs_only,
        limit,
    };
    walk_find(&mut ctx, &root, &mut results, &mut hit_limit);
    // Display normalization can reorder otherwise sorted names (e.g. Unix `\`).
    if !results.is_sorted() {
        results.sort();
    }

    if results.is_empty() {
        return ToolResult::ok("No files found matching pattern.".to_string(), "0 matches");
    }

    let (mut out, shown, by_bytes) = join_bounded(&results, limit, MAX_OUTPUT_BYTES);
    let truncated = hit_limit || shown < results.len();
    if truncated {
        let reason = if by_bytes {
            format!("{} KiB limit reached", MAX_OUTPUT_BYTES / 1024)
        } else {
            format!("{limit} results limit reached")
        };
        out.push_str(&format!(
            "\n\n[{reason}. Narrow the pattern or path to see remaining results.]"
        ));
    }

    let brief = if shown == 1 && !truncated {
        "1 path".to_string()
    } else if truncated {
        format!("{shown}+ paths")
    } else {
        format!("{shown} paths")
    };
    ToolResult::ok(out, brief)
}

struct FindContext<'a> {
    workdir: &'a Path,
    root: &'a Path,
    pattern: &'a str,
    matcher: GlobMatcher,
    dirs_only: bool,
    limit: usize,
}

fn should_skip_dir(dir_name: &str, norm_pattern: &str, root: &Path) -> bool {
    if !is_skipped_dir(dir_name) {
        return false;
    }
    let mentioned_in_pattern = norm_pattern.split('/').any(|seg| seg == dir_name);
    let mentioned_in_root = root.components().any(|c| c.as_os_str() == dir_name);
    !(mentioned_in_pattern || mentioned_in_root)
}

fn walk_find(ctx: &mut FindContext<'_>, dir: &Path, out: &mut Vec<String>, hit_limit: &mut bool) {
    if *hit_limit {
        return;
    }
    let Ok(read_dir) = fs::read_dir(dir) else {
        return;
    };
    // Sort by formatted entry key (`name/` for directories, `name` for files) so
    // depth-first traversal visits paths in exact lexicographic order.
    let mut entries: Vec<_> = read_dir
        .flatten()
        .filter_map(|entry| {
            let ft = entry.file_type().ok()?;
            let name = entry.file_name().to_string_lossy().into_owned();
            let is_dir = ft.is_dir();
            let sort_key = if is_dir {
                format!("{name}/")
            } else {
                name.clone()
            };
            Some((sort_key, name, is_dir, ft.is_symlink(), entry.path()))
        })
        .collect();
    entries.sort_by(|a, b| a.0.cmp(&b.0));

    for (_, name, is_dir, is_symlink, path) in entries {
        if *hit_limit {
            return;
        }
        if is_dir && should_skip_dir(&name, ctx.pattern, ctx.root) {
            continue;
        }
        if (!ctx.dirs_only || is_dir)
            && ctx
                .matcher
                .matches_path(path.strip_prefix(ctx.root).unwrap_or(&path), &name)
        {
            if out.len() >= ctx.limit {
                *hit_limit = true;
                return;
            }
            let mut formatted = display_rel(ctx.workdir, &path);
            if is_dir {
                formatted.push('/');
            }
            out.push(formatted);
        }
        if is_dir && !is_symlink {
            walk_find(ctx, &path, out, hit_limit);
        }
    }
}

/// Searches file contents using `rg` when available, else a pure-Rust fallback.
pub fn grep(workdir: &Path, args: Option<&Value>) -> ToolResult {
    let Some(pattern) = arg_str(args, "pattern").filter(|p| !p.is_empty()) else {
        return ToolResult::err("missing required parameter `pattern`");
    };
    let raw_path = arg_str(args, "path");
    let glob = arg_str(args, "glob").filter(|g| !g.trim().is_empty());
    let ignore_case = arg_bool(args, "ignore_case").unwrap_or(false);
    let literal = arg_bool(args, "literal").unwrap_or(false);
    let context = arg_usize(args, "context").unwrap_or(0);
    let limit = arg_usize(args, "limit")
        .unwrap_or(DEFAULT_GREP_LIMIT)
        .max(1);
    let workdir = match canonical_workdir(workdir) {
        Ok(dir) => dir,
        Err(err) => return err,
    };
    let target = match resolve_confined(&workdir, raw_path) {
        Ok(target) => target,
        Err(err) => return err,
    };

    let meta = match fs::metadata(&target) {
        Ok(m) => m,
        Err(err) => return ToolResult::err(format!("{}: {err}", display_rel(&workdir, &target))),
    };
    if !meta.is_file() && !meta.is_dir() {
        return ToolResult::err(format!(
            "{} is not a regular file or directory",
            display_rel(&workdir, &target)
        ));
    }

    let opts = GrepOptions {
        pattern,
        target: &target,
        workdir: &workdir,
        glob,
        ignore_case,
        literal,
        context,
        limit,
    };

    match grep_with_rg(&opts) {
        Some(result) => result,
        None => grep_fallback(&opts),
    }
}

struct GrepOptions<'a> {
    pattern: &'a str,
    target: &'a Path,
    workdir: &'a Path,
    glob: Option<&'a str>,
    ignore_case: bool,
    literal: bool,
    context: usize,
    limit: usize,
}

/// Shared bounded formatter for both `rg --json` and fallback `grep`.
struct GrepOutput {
    lines: Vec<String>,
    match_count: usize,
    total_bytes: usize,
    context: usize,
    last_emitted: Option<(String, u64)>,
    truncated_bytes: bool,
    any_line_truncated: bool,
}

impl GrepOutput {
    fn new(context: usize) -> Self {
        Self {
            lines: Vec::new(),
            match_count: 0,
            total_bytes: 0,
            context,
            last_emitted: None,
            truncated_bytes: false,
            any_line_truncated: false,
        }
    }

    fn push_raw(&mut self, line: String) -> bool {
        let extra = line.len() + usize::from(!self.lines.is_empty());
        if self.total_bytes + extra > MAX_OUTPUT_BYTES {
            self.truncated_bytes = true;
            return false;
        }
        self.total_bytes += extra;
        self.lines.push(line);
        true
    }

    fn emit(&mut self, file: &str, line_num: u64, is_match: bool, text: &str) -> bool {
        if self.context > 0
            && let Some((prev_file, prev_line)) = &self.last_emitted
            && (prev_file != file || line_num != prev_line.saturating_add(1))
            && !self.push_raw("--".to_string())
        {
            return false;
        }
        let sep = if is_match { ':' } else { '-' };
        let text = &text[..floor_char_boundary(text, GREP_TEXT_PREFIX)];
        let formatted = format!("{file}{sep}{line_num}{sep}{text}");
        let (clipped, clipped_flag) = clip_line(&formatted, MAX_GREP_LINE_CHARS);
        if !self.push_raw(clipped) {
            if self.lines.last().is_some_and(|l| l == "--") {
                self.lines.pop();
            }
            return false;
        }
        self.any_line_truncated |= clipped_flag;
        self.last_emitted = Some((file.to_string(), line_num));
        if is_match {
            self.match_count += 1;
        }
        true
    }
}

fn escape_rg_glob(path: &str) -> String {
    let mut escaped = String::with_capacity(path.len());
    for ch in path.chars() {
        if matches!(ch, '\\' | '*' | '?' | '[' | ']' | '{' | '}') {
            escaped.push('\\');
        }
        escaped.push(ch);
    }
    escaped
}

fn grep_skip_globs(rg_target: &Path) -> Vec<String> {
    let base = if rg_target == Path::new(".") {
        String::new()
    } else {
        rg_target
            .components()
            .map(|component| escape_rg_glob(&component.as_os_str().to_string_lossy()))
            .collect::<Vec<_>>()
            .join("/")
    };
    SKIP_DIRS
        .iter()
        .map(|dir| {
            if base.is_empty() {
                format!("!**/{dir}/**")
            } else {
                format!("!{base}/**/{dir}/**")
            }
        })
        .collect()
}

/// Returns `None` only when `rg` is not installed on `PATH`.
fn grep_with_rg(opts: &GrepOptions<'_>) -> Option<ToolResult> {
    let rg_target: &Path = if opts.target == opts.workdir {
        Path::new(".")
    } else if let Ok(rel) = opts.target.strip_prefix(opts.workdir) {
        if rel.as_os_str().is_empty() {
            Path::new(".")
        } else {
            rel
        }
    } else {
        opts.target
    };

    let mut cmd = Command::new("rg");
    cmd.arg("--json").arg("--sort=path").arg("--no-follow");
    if opts.ignore_case {
        cmd.arg("-i");
    }
    if opts.literal {
        cmd.arg("-F");
    }
    if opts.context > 0 {
        cmd.arg("-C").arg(opts.context.to_string());
    }
    if let Some(glob) = opts.glob {
        cmd.arg("-g").arg(glob);
    }
    for glob in grep_skip_globs(rg_target) {
        cmd.arg("-g").arg(glob);
    }
    cmd.arg("--").arg(opts.pattern).arg(rg_target);
    cmd.current_dir(opts.workdir)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = match cmd.spawn() {
        Ok(child) => child,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return None,
        Err(err) => return Some(ToolResult::err(format!("failed to run rg: {err}"))),
    };

    let stdout = child.stdout.take().expect("piped stdout");
    let stderr = child.stderr.take().expect("piped stderr");

    let mut out = GrepOutput::new(opts.context);
    let mut truncated_limit = false;

    let (status, stderr_text) = std::thread::scope(|scope| {
        let stderr_handle = scope.spawn(move || {
            let mut stderr = stderr;
            let mut buf = Vec::new();
            let _ = stderr
                .by_ref()
                .take(MAX_RG_STDERR_BYTES)
                .read_to_end(&mut buf);
            let _ = std::io::copy(&mut stderr, &mut std::io::sink());
            String::from_utf8_lossy(&buf).into_owned()
        });

        let mut reader = BufReader::new(stdout);
        let mut raw_line = Vec::new();
        let mut last_accepted_match_line: Option<u64> = None;
        let mut pending_context: Vec<(u64, String)> = Vec::new();

        loop {
            raw_line.clear();
            match reader.read_until(b'\n', &mut raw_line) {
                Ok(0) | Err(_) => break,
                Ok(_) => {}
            }
            let Ok(event) = serde_json::from_slice::<serde_json::Value>(&raw_line) else {
                continue;
            };
            let Some(kind) = event.get("type").and_then(serde_json::Value::as_str) else {
                continue;
            };
            match kind {
                "begin" | "end" => {
                    pending_context.clear();
                    last_accepted_match_line = None;
                }
                "context" | "match" => {
                    let Some(data) = event.get("data") else {
                        continue;
                    };
                    let Some(line_num) =
                        data.get("line_number").and_then(serde_json::Value::as_u64)
                    else {
                        continue;
                    };
                    let raw_path = data
                        .get("path")
                        .and_then(extract_rg_text)
                        .unwrap_or_default();
                    let file = normalize_rg_path(&raw_path, opts.workdir);
                    let text = data
                        .get("lines")
                        .and_then(extract_rg_text)
                        .unwrap_or_else(|| "(non-UTF-8 line)".to_string());
                    let text = trim_line_ending(&text);

                    if kind == "context" {
                        let is_post_context = last_accepted_match_line
                            .is_some_and(|m| line_num <= m.saturating_add(opts.context as u64));
                        if is_post_context {
                            if !out.emit(&file, line_num, false, text) {
                                break;
                            }
                        } else {
                            pending_context.push((line_num, text.to_string()));
                        }
                    } else {
                        if out.match_count >= opts.limit {
                            truncated_limit = true;
                            break;
                        }
                        let mut ok = true;
                        for (ctx_line, ctx_text) in pending_context.drain(..) {
                            if !out.emit(&file, ctx_line, false, &ctx_text) {
                                ok = false;
                                break;
                            }
                        }
                        if !ok || !out.emit(&file, line_num, true, text) {
                            break;
                        }
                        last_accepted_match_line = Some(line_num);
                    }
                }
                _ => {}
            }
        }

        drop(reader);
        if truncated_limit || out.truncated_bytes {
            let _ = child.kill();
        }
        let status = child.wait();
        let stderr_text = stderr_handle.join().unwrap_or_default();
        (status, stderr_text)
    });

    if out.lines.is_empty() {
        if let Ok(exit) = status
            && !exit.success()
            && exit.code() != Some(1)
        {
            let msg = stderr_text.trim();
            if !msg.is_empty() {
                return Some(ToolResult::err(msg.to_string()));
            }
            return Some(ToolResult::err(format!("rg failed with status {exit}")));
        }
        return Some(ToolResult::ok("No matches found.".to_string(), "0 matches"));
    }

    Some(finalize_grep(
        out.lines,
        out.match_count,
        opts.limit,
        truncated_limit,
        out.truncated_bytes,
        out.any_line_truncated,
    ))
}

fn extract_rg_text(field: &serde_json::Value) -> Option<String> {
    if let Some(text) = field.get("text").and_then(serde_json::Value::as_str) {
        return Some(text.to_string());
    }
    let b64 = field.get("bytes").and_then(serde_json::Value::as_str)?;
    match decode_base64(b64) {
        Some(bytes) => Some(String::from_utf8_lossy(&bytes).into_owned()),
        None => Some("(non-UTF-8 line)".to_string()),
    }
}

fn trim_line_ending(s: &str) -> &str {
    let s = s.strip_suffix('\n').unwrap_or(s);
    s.strip_suffix('\r').unwrap_or(s)
}

fn normalize_rg_path(raw: &str, workdir: &Path) -> String {
    let p = Path::new(raw);
    let s = if let Ok(rel) = p.strip_prefix(workdir) {
        rel.to_string_lossy().replace('\\', "/")
    } else {
        raw.replace('\\', "/")
    };
    let mut trimmed = s.as_str();
    while let Some(rest) = trimmed.strip_prefix("./") {
        trimmed = rest;
    }
    if trimmed.is_empty() {
        ".".to_string()
    } else {
        trimmed.to_string()
    }
}

fn decode_base64(input: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(input.len() * 3 / 4);
    let mut chunk = [0u8; 4];
    let mut count = 0usize;
    let mut padding = 0usize;
    for byte in input.bytes() {
        if byte.is_ascii_whitespace() {
            continue;
        }
        if byte == b'=' {
            chunk[count] = 0;
            count += 1;
            padding += 1;
        } else {
            if padding > 0 {
                return None;
            }
            let val = match byte {
                b'A'..=b'Z' => byte - b'A',
                b'a'..=b'z' => byte - b'a' + 26,
                b'0'..=b'9' => byte - b'0' + 52,
                b'+' => 62,
                b'/' => 63,
                _ => return None,
            };
            chunk[count] = val;
            count += 1;
        }
        if count == 4 {
            out.push((chunk[0] << 2) | (chunk[1] >> 4));
            if padding < 2 {
                out.push((chunk[1] << 4) | (chunk[2] >> 2));
            }
            if padding < 1 {
                out.push((chunk[2] << 6) | chunk[3]);
            }
            count = 0;
            padding = 0;
        }
    }
    if count != 0 {
        return None;
    }
    Some(out)
}

/// Pure-Rust fallback when `rg` is unavailable (matches substring literally).
fn grep_fallback(opts: &GrepOptions<'_>) -> ToolResult {
    if let Err(err) = verify_confined(opts.workdir, opts.target) {
        return err;
    }
    let needle = if opts.ignore_case {
        Cow::Owned(opts.pattern.to_ascii_lowercase())
    } else {
        Cow::Borrowed(opts.pattern)
    };

    let mut out = GrepOutput::new(opts.context);
    let mut visit = |path: &Path, file: File| grep_file(opts, &needle, path, file, &mut out);
    let open_error =
        |err| ToolResult::err(format!("{}: {err}", display_rel(opts.workdir, opts.target)));
    let status = if opts.target.is_file() {
        match File::open(opts.target) {
            Ok(file) => visit(opts.target, file),
            Err(err) => return open_error(err),
        }
    } else {
        let dir = match fs::read_dir(opts.target) {
            Ok(dir) => dir,
            Err(err) => return open_error(err),
        };
        let mut glob = opts
            .glob
            .map(|g| GlobMatcher::new(g.trim().trim_start_matches("./")));
        walk_grep(opts, dir, &mut glob, &mut visit)
    };
    let truncated_limit = status.is_break() && !out.truncated_bytes;

    if out.lines.is_empty() {
        return ToolResult::ok("No matches found.".to_string(), "0 matches");
    }

    finalize_grep(
        out.lines,
        out.match_count,
        opts.limit,
        truncated_limit,
        out.truncated_bytes,
        out.any_line_truncated,
    )
}

fn grep_file(
    opts: &GrepOptions<'_>,
    needle: &str,
    path: &Path,
    file: File,
    out: &mut GrepOutput,
) -> ControlFlow<()> {
    // A read error skips the whole file. Stage the counters without copying
    // previously emitted lines, so a late failure can discard just this file.
    let start = out.lines.len();
    let mut next = GrepOutput {
        lines: std::mem::take(&mut out.lines),
        last_emitted: out.last_emitted.clone(),
        ..*out
    };
    let name = display_rel(opts.workdir, path);
    match grep_reader(
        opts,
        needle,
        &name,
        file.take(MAX_FILE_READ_BYTES),
        &mut next,
    ) {
        Ok(status) => {
            *out = next;
            status
        }
        Err(_) => {
            next.lines.truncate(start);
            out.lines = next.lines;
            ControlFlow::Continue(())
        }
    }
}

fn grep_reader(
    opts: &GrepOptions<'_>,
    needle: &str,
    name: &str,
    mut input: impl Read,
    out: &mut GrepOutput,
) -> std::io::Result<ControlFlow<()>> {
    // Probe before emitting even the first match, then replay without seeking.
    let mut probe = Vec::with_capacity(BINARY_PROBE_BYTES);
    input
        .by_ref()
        .take(BINARY_PROBE_BYTES as u64)
        .read_to_end(&mut probe)?;
    if probe.contains(&0) {
        return Ok(ControlFlow::Continue(()));
    }
    let mut reader = probe.as_slice().chain(BufReader::new(input));
    let mut bytes = Vec::new();
    let mut folded = String::new();
    let mut before = BeforeContext::default();
    let mut after = 0;
    let mut number = 0;
    loop {
        bytes.clear();
        if reader.read_until(b'\n', &mut bytes)? == 0 {
            return Ok(ControlFlow::Continue(()));
        }
        number += 1;
        let body = line_body(&bytes);
        let line = String::from_utf8_lossy(body);
        let hit = if opts.ignore_case {
            folded.clear();
            folded.push_str(&line);
            folded.make_ascii_lowercase();
            folded.contains(needle)
        } else {
            line.contains(needle)
        };
        if hit {
            // An excess match ends even the previous hit's trailing context.
            if out.match_count >= opts.limit || !before.emit(out, name, number) {
                return Ok(ControlFlow::Break(()));
            }
            after = opts.context;
        } else if after > 0 {
            after -= 1;
        } else {
            if opts.context > 0 && out.match_count < opts.limit {
                before.push(body, opts.context);
            }
            continue;
        }
        if !out.emit(name, number as u64, hit, &line) {
            return Ok(ControlFlow::Break(()));
        }
    }
}

#[derive(Default)]
struct BeforeContext {
    bytes: VecDeque<u8>,
    count: usize,
}

impl BeforeContext {
    fn push(&mut self, body: &[u8], limit: usize) {
        if self.count == limit {
            let end = self
                .bytes
                .iter()
                .position(|&b| b == b'\n')
                .expect("stored delimiter");
            self.bytes.drain(..=end);
        } else {
            self.count += 1;
        }
        self.bytes.extend(&body[..body.len().min(GREP_TEXT_PREFIX)]);
        self.bytes.push_back(b'\n');
    }

    fn emit(&mut self, out: &mut GrepOutput, name: &str, next: usize) -> bool {
        let first = next - self.count;
        for (i, bytes) in self
            .bytes
            .make_contiguous()
            .split_inclusive(|&b| b == b'\n')
            .enumerate()
        {
            let text = String::from_utf8_lossy(&bytes[..bytes.len() - 1]);
            if !out.emit(name, (first + i) as u64, false, &text) {
                return false;
            }
        }
        self.bytes.clear();
        self.count = 0;
        true
    }
}

fn finalize_grep(
    lines_out: Vec<String>,
    match_count: usize,
    limit: usize,
    truncated_limit: bool,
    truncated_bytes: bool,
    any_line_truncated: bool,
) -> ToolResult {
    let mut out = lines_out.join("\n");
    let mut notes = Vec::new();
    if truncated_limit {
        notes.push(format!("{limit} matches limit reached"));
    }
    if truncated_bytes {
        notes.push(format!(
            "{} KiB output limit reached",
            MAX_OUTPUT_BYTES / 1024
        ));
    }
    if any_line_truncated {
        notes.push(format!(
            "long lines truncated to {MAX_GREP_LINE_CHARS} chars"
        ));
    }
    if !notes.is_empty() {
        out.push_str(&format!("\n\n[{}]", notes.join("; ")));
    }
    let truncated = truncated_limit || truncated_bytes;
    let brief = if match_count == 1 && !truncated {
        "1 match".to_string()
    } else if truncated {
        format!("{match_count}+ matches")
    } else {
        format!("{match_count} matches")
    };
    ToolResult::ok(out, brief)
}

fn walk_grep(
    opts: &GrepOptions<'_>,
    read_dir: fs::ReadDir,
    glob: &mut Option<GlobMatcher>,
    visit: &mut impl FnMut(&Path, File) -> ControlFlow<()>,
) -> ControlFlow<()> {
    let mut entries: Vec<_> = read_dir.flatten().collect();
    entries.sort_by_cached_key(|e| e.file_name());
    for entry in entries {
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        let name = entry.file_name().to_string_lossy().into_owned();
        let path = entry.path();
        if ft.is_dir() {
            if is_skipped_dir(&name) || ft.is_symlink() {
                continue;
            }
            if let Ok(child) = fs::read_dir(&path) {
                walk_grep(opts, child, glob, visit)?;
            }
        } else if ft.is_file() {
            if let Some(matcher) = glob {
                let rel = path
                    .strip_prefix(opts.workdir)
                    .or_else(|_| path.strip_prefix(opts.target))
                    .unwrap_or(&path);
                if !matcher.matches_path(rel, &name) {
                    continue;
                }
            }
            if let Ok(file) = File::open(&path) {
                visit(&path, file)?;
            }
        }
    }
    ControlFlow::Continue(())
}

fn clip_line(line: &str, max_chars: usize) -> (String, bool) {
    if line.chars().count() <= max_chars {
        return (line.to_string(), false);
    }
    let truncated: String = line.chars().take(max_chars).collect();
    (format!("{truncated}…"), true)
}

fn join_bounded(items: &[String], limit: usize, max_bytes: usize) -> (String, usize, bool) {
    let mut out = String::new();
    let mut shown = 0usize;
    let mut by_bytes = false;
    for item in items.iter().take(limit) {
        let sep = usize::from(!out.is_empty());
        if out.len() + sep + item.len() > max_bytes {
            by_bytes = true;
            break;
        }
        if sep > 0 {
            out.push('\n');
        }
        out.push_str(item);
        shown += 1;
    }
    (out, shown, by_bytes)
}

/// Creates or overwrites a file strictly inside `workdir`.
pub fn write(workdir: &Path, args: Option<&Value>) -> ToolResult {
    let Some(raw_path) = arg_str(args, "path")
        .map(str::trim)
        .filter(|p| !p.strip_prefix('@').unwrap_or(p).trim().is_empty())
    else {
        return ToolResult::err("missing required parameter `path`");
    };
    let Some(content) = arg_str(args, "content") else {
        return ToolResult::err("missing required parameter `content`");
    };
    let workdir = match canonical_workdir(workdir) {
        Ok(dir) => dir,
        Err(err) => return err,
    };
    let target = match resolve_confined_for_write(&workdir, raw_path) {
        Ok(path) => path,
        Err(err) => return err,
    };
    let rel = display_rel(&workdir, &target);

    if let Ok(meta) = fs::symlink_metadata(&target) {
        if meta.file_type().is_symlink() {
            match fs::canonicalize(&target) {
                Ok(canon) if canon.starts_with(&workdir) => {
                    if canon.is_dir() {
                        return ToolResult::err(format!("{rel} is a directory"));
                    }
                }
                Ok(_) => return outside_error(&workdir, raw_path),
                Err(_) => {
                    return ToolResult::err(format!(
                        "{rel} is a broken symlink; refusing to write through it"
                    ));
                }
            }
        } else if meta.is_dir() {
            return ToolResult::err(format!("{rel} is a directory"));
        }
    }

    if let Some(parent) = target.parent()
        && let Err(err) = fs::create_dir_all(parent)
    {
        return ToolResult::err(format!("{rel}: {err}"));
    }
    if let Err(err) = fs::write(&target, content.as_bytes()) {
        return ToolResult::err(format!("{rel}: {err}"));
    }

    let bytes = content.len();
    let lines = content.lines().count();
    let brief = format!("{bytes} bytes");
    ToolResult::ok(format!("Wrote {rel} ({bytes} bytes, {lines} lines)"), brief)
}

/// Performs an exact search-and-replace in an existing UTF-8 file inside `workdir`.
pub fn edit(workdir: &Path, args: Option<&Value>) -> ToolResult {
    let Some(raw_path) = arg_str(args, "path")
        .map(str::trim)
        .filter(|p| !p.strip_prefix('@').unwrap_or(p).trim().is_empty())
    else {
        return ToolResult::err("missing required parameter `path`");
    };
    let Some(old_text) = arg_str(args, "old_text") else {
        return ToolResult::err("missing required parameter `old_text`");
    };
    if old_text.is_empty() {
        return ToolResult::err("`old_text` must not be empty");
    }
    let Some(new_text) = arg_str(args, "new_text") else {
        return ToolResult::err("missing required parameter `new_text`");
    };
    let replace_all = arg_bool(args, "replace_all").unwrap_or(false);

    let workdir = match canonical_workdir(workdir) {
        Ok(dir) => dir,
        Err(err) => return err,
    };
    let path = match resolve_confined(&workdir, Some(raw_path)) {
        Ok(path) => path,
        Err(err) => return err,
    };
    let rel = display_rel(&workdir, &path);

    let meta = match fs::metadata(&path) {
        Ok(m) => m,
        Err(err) => return ToolResult::err(format!("{rel}: {err}")),
    };
    if meta.is_dir() {
        return ToolResult::err(format!("{rel} is a directory"));
    }
    if !meta.is_file() {
        return ToolResult::err(format!("{rel} is not a regular file"));
    }
    if meta.len() > MAX_FILE_READ_BYTES {
        return ToolResult::err(format!("{rel} exceeds 16 MiB edit cap"));
    }

    let content = match fs::read_to_string(&path) {
        Ok(text) => text,
        Err(err) => return ToolResult::err(format!("{rel}: {err}")),
    };
    let matches = content.match_indices(old_text).count();
    if matches == 0 {
        return ToolResult::err(format!("old_text not found in {rel}"));
    }
    if matches > 1 && !replace_all {
        return ToolResult::err(format!(
            "old_text matched {matches} times in {rel}; provide more context or set replace_all=true"
        ));
    }

    let updated = if replace_all {
        content.replace(old_text, new_text)
    } else {
        content.replacen(old_text, new_text, 1)
    };
    if let Err(err) = fs::write(&path, updated.as_bytes()) {
        return ToolResult::err(format!("{rel}: {err}"));
    }

    let replaced = if replace_all { matches } else { 1 };
    let noun = if replaced == 1 {
        "replacement"
    } else {
        "replacements"
    };
    let brief = format!("{replaced} {noun}");
    ToolResult::ok(format!("Edited {rel} ({replaced} {noun})"), brief)
}

/// Executes `sh -c <command>` in `workdir` with a timeout and bounded output.
pub fn bash(workdir: &Path, args: Option<&Value>) -> ToolResult {
    let secs = arg_usize(args, "timeout_secs")
        .unwrap_or(DEFAULT_BASH_TIMEOUT_SECS)
        .clamp(1, MAX_BASH_TIMEOUT_SECS);
    bash_with_timeout(workdir, args, Duration::from_secs(secs as u64))
}

fn bash_with_timeout(workdir: &Path, args: Option<&Value>, timeout: Duration) -> ToolResult {
    let Some(command) = arg_str(args, "command").filter(|c| !c.trim().is_empty()) else {
        return ToolResult::err("missing required parameter `command`");
    };
    let workdir = match canonical_workdir(workdir) {
        Ok(dir) => dir,
        Err(err) => return err,
    };

    let mut child = match Command::new("sh")
        .arg("-c")
        .arg(command)
        .current_dir(&workdir)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(err) => return ToolResult::err(format!("failed to spawn sh: {err}")),
    };

    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    let cap = MAX_OUTPUT_BYTES + 1;
    let out_handle = std::thread::spawn(move || read_bounded_stream(stdout_pipe, cap));
    let err_handle = std::thread::spawn(move || read_bounded_stream(stderr_pipe, cap));

    let started = Instant::now();
    let mut timed_out = false;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) => {
                if started.elapsed() >= timeout {
                    timed_out = true;
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(_) => break None,
        }
    };

    let (stdout_bytes, out_trunc) = out_handle.join().unwrap_or_default();
    let (stderr_bytes, err_trunc) = err_handle.join().unwrap_or_default();

    let combined = format_bash_output(&stdout_bytes, out_trunc, &stderr_bytes, err_trunc);
    if timed_out {
        let mut msg = format!("command timed out after {}ms", timeout.as_millis());
        if !combined.is_empty() {
            msg.push('\n');
            msg.push_str(&combined);
        }
        return ToolResult::err(msg);
    }

    let code = status.and_then(|s| s.code()).unwrap_or(-1);
    let mut output = format!("exit code: {code}");
    if !combined.is_empty() {
        output.push('\n');
        output.push_str(&combined);
    }
    if status.is_some_and(|s| s.success()) {
        ToolResult::ok(output, "exit 0")
    } else {
        ToolResult {
            output,
            is_error: true,
            brief: format!("exit {code}"),
        }
    }
}

fn read_bounded_stream<R: Read>(pipe: Option<R>, cap: usize) -> (Vec<u8>, bool) {
    let Some(mut reader) = pipe else {
        return (Vec::new(), false);
    };
    let mut buf = Vec::new();
    let mut chunk = [0u8; 8192];
    let mut truncated = false;
    loop {
        match reader.read(&mut chunk) {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                if buf.len() < cap {
                    let take = n.min(cap - buf.len());
                    buf.extend_from_slice(&chunk[..take]);
                    if take < n {
                        truncated = true;
                    }
                } else {
                    truncated = true;
                }
            }
        }
    }
    if buf.len() >= cap {
        buf.truncate(cap - 1);
        truncated = true;
    }
    (buf, truncated)
}

fn format_bash_output(
    stdout_bytes: &[u8],
    out_trunc: bool,
    stderr_bytes: &[u8],
    err_trunc: bool,
) -> String {
    let stdout = String::from_utf8_lossy(stdout_bytes);
    let stderr = String::from_utf8_lossy(stderr_bytes);
    let mut combined = String::new();
    if !stdout.is_empty() && !stderr.is_empty() {
        combined.push_str("stdout:\n");
        combined.push_str(stdout.trim_end_matches('\n'));
        combined.push_str("\nstderr:\n");
        combined.push_str(stderr.trim_end_matches('\n'));
    } else if !stdout.is_empty() {
        combined.push_str(stdout.trim_end_matches('\n'));
    } else if !stderr.is_empty() {
        combined.push_str("stderr:\n");
        combined.push_str(stderr.trim_end_matches('\n'));
    }
    let was_truncated = out_trunc || err_trunc || combined.len() > MAX_OUTPUT_BYTES;
    if combined.len() > MAX_OUTPUT_BYTES {
        let cut = floor_char_boundary(&combined, MAX_OUTPUT_BYTES);
        combined.truncate(cut);
    }
    if was_truncated {
        combined.push_str(&format!(
            "\n\n[Output truncated to {} KiB]",
            MAX_OUTPUT_BYTES / 1024
        ));
    }
    combined
}

fn normalize_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::Prefix(p) => out.push(p.as_os_str()),
            Component::RootDir => out.push(Component::RootDir.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    out.push(Component::ParentDir.as_os_str());
                }
            }
            Component::Normal(s) => out.push(s),
        }
    }
    out
}

/// Resolves a possibly non-existent path for `write`, ensuring that lexical
/// `..` traversal and every existing ancestor/symlink stay inside `workdir`.
fn resolve_confined_for_write(workdir: &Path, raw: &str) -> Result<PathBuf, ToolResult> {
    let (candidate, requested) = candidate_path(workdir, Some(raw));
    let normalized = normalize_lexical(&candidate);
    if !normalized.starts_with(workdir) {
        return Err(outside_error(workdir, &requested));
    }
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    let mut ancestor = normalized.as_path();
    loop {
        match fs::canonicalize(ancestor) {
            Ok(canon) => {
                if !canon.starts_with(workdir) {
                    return Err(outside_error(workdir, &requested));
                }
                let mut resolved = canon;
                for seg in tail.into_iter().rev() {
                    resolved.push(seg);
                }
                return Ok(resolved);
            }
            Err(_) => {
                if let Some(name) = ancestor.file_name() {
                    tail.push(name.to_os_string());
                }
                let Some(parent) = ancestor.parent() else {
                    return Err(outside_error(workdir, &requested));
                };
                if parent == ancestor {
                    return Err(outside_error(workdir, &requested));
                }
                ancestor = parent;
            }
        }
    }
}

fn canonical_workdir(workdir: &Path) -> Result<PathBuf, ToolResult> {
    fs::canonicalize(workdir)
        .map_err(|err| ToolResult::err(format!("working directory {}: {err}", workdir.display())))
}

fn outside_error(workdir: &Path, requested: &str) -> ToolResult {
    ToolResult::err(format!(
        "path `{requested}` is outside the working directory {}",
        workdir.display()
    ))
}

fn escapes_existing(workdir: &Path, candidate: &Path) -> bool {
    let mut ancestor = candidate;
    loop {
        if let Ok(canonical) = fs::canonicalize(ancestor) {
            return !canonical.starts_with(workdir);
        }
        let Some(parent) = ancestor.parent() else {
            return false;
        };
        if parent == ancestor {
            return false;
        }
        ancestor = parent;
    }
}

fn confine_existing(
    workdir: &Path,
    candidate: &Path,
    requested: &str,
) -> Result<PathBuf, ToolResult> {
    match fs::canonicalize(candidate) {
        Ok(canonical) if canonical.starts_with(workdir) => Ok(canonical),
        Ok(_) => Err(outside_error(workdir, requested)),
        Err(err) => {
            if escapes_existing(workdir, candidate) {
                return Err(outside_error(workdir, requested));
            }
            Err(ToolResult::err(format!(
                "{}: {err}",
                display_rel(workdir, candidate)
            )))
        }
    }
}

fn resolve_confined(workdir: &Path, raw: Option<&str>) -> Result<PathBuf, ToolResult> {
    let (candidate, requested) = candidate_path(workdir, raw);
    confine_existing(workdir, &candidate, &requested)
}

fn verify_confined(workdir: &Path, target: &Path) -> Result<(), ToolResult> {
    let workdir = canonical_workdir(workdir)?;
    let requested = display_rel(&workdir, target);
    confine_existing(&workdir, target, &requested).map(|_| ())
}

fn candidate_path(workdir: &Path, raw: Option<&str>) -> (PathBuf, String) {
    let Some(raw) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return (workdir.to_path_buf(), ".".to_string());
    };
    let cleaned = raw.strip_prefix('@').unwrap_or(raw).trim();
    if cleaned.is_empty() {
        return (workdir.to_path_buf(), ".".to_string());
    }
    if let Ok(rest) = Path::new(cleaned).strip_prefix("~")
        && let Some(home) = crate::home_dir()
    {
        return (home.join(rest), cleaned.to_string());
    }
    let p = Path::new(cleaned);
    let candidate = if p.is_absolute() {
        p.to_path_buf()
    } else {
        workdir.join(p)
    };
    (candidate, cleaned.to_string())
}

fn display_rel(workdir: &Path, path: &Path) -> String {
    match path.strip_prefix(workdir) {
        Ok(rel) => {
            let s = rel.to_string_lossy().replace('\\', "/");
            if s.is_empty() { ".".to_string() } else { s }
        }
        Err(_) => path.to_string_lossy().replace('\\', "/"),
    }
}

fn floor_char_boundary(s: &str, mut index: usize) -> usize {
    index = index.min(s.len());
    while index > 0 && !s.is_char_boundary(index) {
        index -= 1;
    }
    index
}

fn arg_str<'a>(args: Option<&'a Value>, key: &str) -> Option<&'a str> {
    args?.get(key)?.as_str()
}

fn arg_usize(args: Option<&Value>, key: &str) -> Option<usize> {
    match args?.get(key)? {
        Value::Number(n) if n.is_finite() && *n >= 0.0 => Some(*n as usize),
        Value::String(s) => s.trim().parse::<usize>().ok(),
        _ => None,
    }
}

fn arg_bool(args: Option<&Value>, key: &str) -> Option<bool> {
    match args?.get(key)? {
        Value::Bool(b) => Some(*b),
        Value::String(s) => match s.trim().to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" => Some(true),
            "false" | "0" | "no" => Some(false),
            _ => None,
        },
        _ => None,
    }
}

struct GlobMatcher {
    full_path: bool,
    tokens: Vec<GlobToken>,
    text: Vec<char>,
    prev: Vec<bool>,
    curr: Vec<bool>,
}

#[derive(Debug)]
enum GlobToken {
    Literal(char),
    AnyNonSlash,
    Star,
    DoubleStar,
    DoubleStarSlash,
    CharClass {
        negated: bool,
        items: Vec<ClassItem>,
    },
}

#[derive(Debug)]
enum ClassItem {
    Single(char),
    Range(char, char),
}

fn parse_glob_tokens(pattern: &str) -> Vec<GlobToken> {
    let chars: Vec<char> = pattern.chars().collect();
    let n = chars.len();
    let mut tokens = Vec::new();
    let mut i = 0usize;
    let mut at_segment_start = true;

    while i < n {
        match chars[i] {
            '\\' => {
                if i + 1 < n {
                    let ch = chars[i + 1];
                    tokens.push(GlobToken::Literal(ch));
                    at_segment_start = ch == '/';
                    i += 2;
                } else {
                    tokens.push(GlobToken::Literal('\\'));
                    at_segment_start = false;
                    i += 1;
                }
            }
            '*' => {
                let mut j = i;
                while j < n && chars[j] == '*' {
                    j += 1;
                }
                if j - i == 1 {
                    tokens.push(GlobToken::Star);
                    at_segment_start = false;
                    i = j;
                } else if at_segment_start && j < n && chars[j] == '/' {
                    if !matches!(tokens.last(), Some(GlobToken::DoubleStarSlash)) {
                        tokens.push(GlobToken::DoubleStarSlash);
                    }
                    at_segment_start = true;
                    i = j + 1;
                } else {
                    if !matches!(tokens.last(), Some(GlobToken::DoubleStar)) {
                        tokens.push(GlobToken::DoubleStar);
                    }
                    at_segment_start = false;
                    i = j;
                }
            }
            '?' => {
                tokens.push(GlobToken::AnyNonSlash);
                at_segment_start = false;
                i += 1;
            }
            '[' => {
                if let Some((tok, next_i)) = parse_char_class(&chars, i) {
                    tokens.push(tok);
                    at_segment_start = false;
                    i = next_i;
                } else {
                    tokens.push(GlobToken::Literal('['));
                    at_segment_start = false;
                    i += 1;
                }
            }
            ch => {
                tokens.push(GlobToken::Literal(ch));
                at_segment_start = ch == '/';
                i += 1;
            }
        }
    }
    tokens
}

fn find_unescaped_class_close(chars: &[char], start: usize) -> Option<usize> {
    let mut k = start;
    while k < chars.len() {
        if chars[k] == '\\' && k + 1 < chars.len() {
            k += 2;
            continue;
        }
        if chars[k] == ']' {
            return Some(k);
        }
        k += 1;
    }
    None
}

fn parse_char_class(chars: &[char], start: usize) -> Option<(GlobToken, usize)> {
    let n = chars.len();
    let mut k = start + 1;
    if k >= n {
        return None;
    }
    let negated = if matches!(chars[k], '!' | '^') {
        k += 1;
        true
    } else {
        false
    };
    if k >= n {
        return None;
    }

    let mut items = Vec::new();
    let close = if chars[k] == ']' {
        // Leading `]` is literal when followed by a closing `]`; otherwise `[]` / `[!]`
        // is an empty class that matches no character.
        if let Some(later_close) = find_unescaped_class_close(chars, k + 1) {
            items.push(ClassItem::Single(']'));
            k += 1;
            later_close
        } else {
            return Some((
                GlobToken::CharClass {
                    negated: false,
                    items: Vec::new(),
                },
                k + 1,
            ));
        }
    } else {
        find_unescaped_class_close(chars, k)?
    };

    while k < close {
        let ch = if chars[k] == '\\' && k + 1 < close {
            let escaped = chars[k + 1];
            k += 2;
            escaped
        } else {
            let c = chars[k];
            k += 1;
            c
        };
        if k + 1 < close && chars[k] == '-' {
            k += 1;
            let end_ch = if chars[k] == '\\' && k + 1 < close {
                let escaped = chars[k + 1];
                k += 2;
                escaped
            } else {
                let c = chars[k];
                k += 1;
                c
            };
            items.push(ClassItem::Range(ch, end_ch));
        } else {
            items.push(ClassItem::Single(ch));
        }
    }

    Some((GlobToken::CharClass { negated, items }, close + 1))
}

fn class_matches(negated: bool, items: &[ClassItem], ch: char) -> bool {
    if items.is_empty() {
        return false;
    }
    let hit = items.iter().any(|item| match *item {
        ClassItem::Single(c) => ch == c,
        ClassItem::Range(lo, hi) => ch >= lo && ch <= hi,
    });
    if negated { !hit } else { hit }
}

impl GlobMatcher {
    fn new(pattern: &str) -> Self {
        Self {
            full_path: pattern.contains('/') || pattern.contains("**"),
            tokens: parse_glob_tokens(pattern),
            text: Vec::new(),
            prev: Vec::new(),
            curr: Vec::new(),
        }
    }

    fn matches_path(&mut self, relative: &Path, name: &str) -> bool {
        if self.full_path {
            self.matches(
                relative
                    .to_string_lossy()
                    .chars()
                    .map(|c| if c == '\\' { '/' } else { c }),
            )
        } else {
            self.matches(name.chars())
        }
    }

    fn matches(&mut self, chars: impl Iterator<Item = char>) -> bool {
        self.text.clear();
        self.text.extend(chars);
        match_glob_tokens(&self.tokens, &self.text, &mut self.prev, &mut self.curr)
    }
}

/// O(P * T) glob matcher supporting `*` (non-`/`), `**` (any path segments),
/// `?` (single non-`/` char), `\` escapes, and `[abc]` / `[a-z]` character classes.
fn match_glob_tokens(
    tokens: &[GlobToken],
    t: &[char],
    prev: &mut Vec<bool>,
    curr: &mut Vec<bool>,
) -> bool {
    let t_len = t.len();
    prev.clear();
    prev.resize(t_len + 1, false);
    curr.resize(t_len + 1, false);
    prev[0] = true;

    for tok in tokens {
        curr.fill(false);
        match tok {
            GlobToken::Literal(c) => {
                for ti in 0..t_len {
                    if prev[ti] && t[ti] == *c {
                        curr[ti + 1] = true;
                    }
                }
            }
            GlobToken::AnyNonSlash => {
                for ti in 0..t_len {
                    if prev[ti] && t[ti] != '/' {
                        curr[ti + 1] = true;
                    }
                }
            }
            GlobToken::CharClass { negated, items } => {
                for ti in 0..t_len {
                    if prev[ti] && t[ti] != '/' && class_matches(*negated, items, t[ti]) {
                        curr[ti + 1] = true;
                    }
                }
            }
            GlobToken::Star => {
                let mut active = false;
                for ti in 0..=t_len {
                    if prev[ti] {
                        active = true;
                    }
                    if active {
                        curr[ti] = true;
                    }
                    if ti < t_len && t[ti] == '/' {
                        active = false;
                    }
                }
            }
            GlobToken::DoubleStar => {
                let mut active = false;
                for ti in 0..=t_len {
                    if prev[ti] {
                        active = true;
                    }
                    if active {
                        curr[ti] = true;
                    }
                }
            }
            GlobToken::DoubleStarSlash => {
                let mut active = false;
                for ti in 0..=t_len {
                    if prev[ti] {
                        active = true;
                        curr[ti] = true;
                    }
                    if active && ti < t_len && t[ti] == '/' {
                        curr[ti + 1] = true;
                    }
                }
            }
        }
        std::mem::swap(prev, curr);
    }

    prev[t_len]
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    fn glob_match(pattern: &str, text: &str) -> bool {
        GlobMatcher::new(pattern).matches(text.chars())
    }

    fn obj(pairs: &[(&str, Value)]) -> Value {
        Value::Object(
            pairs
                .iter()
                .map(|(k, v)| ((*k).to_string(), v.clone()))
                .collect::<BTreeMap<_, _>>(),
        )
    }

    fn temp_workspace(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "mantle-tools-{label}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("src")).expect("mkdir");
        fs::create_dir_all(dir.join(".git")).expect("mkdir .git");
        fs::write(dir.join("Cargo.toml"), "[package]\nname = \"demo\"\n").expect("write");
        fs::write(
            dir.join("src/main.rs"),
            "fn main() {\n    println!(\"hello world\");\n}\n",
        )
        .expect("write");
        fs::write(
            dir.join("src/lib.rs"),
            "pub fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n",
        )
        .expect("write");
        fs::write(dir.join(".git/HEAD"), "ref: refs/heads/main\n").expect("write");
        fs::write(dir.join("binary.bin"), [0u8, 1, 2, 3]).expect("write");
        dir
    }

    #[test]
    fn read_supports_offset_limit_and_rejects_binary_and_dirs() {
        let dir = temp_workspace("read");
        let res = read(
            &dir,
            Some(&obj(&[
                ("path", Value::String("@src/main.rs".into())),
                ("offset", Value::Number(2.0)),
                ("limit", Value::Number(1.0)),
            ])),
        );
        assert!(!res.is_error, "{}", res.output);
        assert!(res.output.starts_with("    println!(\"hello world\");"));
        assert!(
            res.output.contains("Showing lines 2-2 of 3"),
            "{}",
            res.output
        );

        let bin = read(
            &dir,
            Some(&obj(&[("path", Value::String("binary.bin".into()))])),
        );
        assert!(bin.is_error);
        assert!(bin.output.contains("binary"), "{}", bin.output);

        let is_dir = read(&dir, Some(&obj(&[("path", Value::String("src".into()))])));
        assert!(is_dir.is_error);
        assert!(is_dir.output.contains("directory"), "{}", is_dir.output);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn read_counts_blank_lines_and_decodes_the_requested_window() {
        let dir = temp_workspace("read-window");
        let mut bytes = b"\r\n".repeat(5000);
        bytes.extend_from_slice(b"a\xff\r\n\r\nlast\r");
        fs::write(dir.join("mixed"), bytes).expect("write");
        let window = |offset, limit| {
            read(
                &dir,
                Some(&obj(&[
                    ("path", Value::String("mixed".into())),
                    ("offset", Value::Number(offset)),
                    ("limit", Value::Number(limit)),
                ])),
            )
        };
        let result = window(5001.0, 2.0);
        assert_eq!(result.brief, "lines 5001-5002 of 5003");
        assert_eq!(
            result.output,
            "a�\n\n\n[Showing lines 5001-5002 of 5003. Use offset=5003 to continue.]"
        );
        assert_eq!(window(5003.0, 1.0).output, "last\r");

        let prefix = "x".repeat(MAX_OUTPUT_BYTES - 1);
        fs::write(dir.join("mixed"), format!("first\n{prefix}€\r\nend\n")).expect("write");
        assert_eq!(
            window(2.0, 1.0).output,
            format!(
                "{prefix}\n\n[Line 2 truncated to 50 KiB (51202 total bytes on line). Use offset=3 to continue.]"
            )
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ls_sorts_alphabetically_and_marks_directories() {
        let dir = temp_workspace("ls");
        let res = ls(&dir, None);
        assert!(!res.is_error, "{}", res.output);
        let lines: Vec<&str> = res.output.lines().collect();
        assert_eq!(lines, [".git/", "binary.bin", "Cargo.toml", "src/"]);

        let limited = ls(&dir, Some(&obj(&[("limit", Value::Number(2.0))])));
        assert!(!limited.is_error);
        assert!(limited.output.contains("Showing 2 of 4 entries"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn find_matches_globs_and_skips_git() {
        let dir = temp_workspace("find");
        let rs = find(
            &dir,
            Some(&obj(&[("pattern", Value::String("*.rs".into()))])),
        );
        assert!(!rs.is_error, "{}", rs.output);
        assert_eq!(rs.output, "src/lib.rs\nsrc/main.rs");

        let all = find(&dir, Some(&obj(&[("pattern", Value::String("*".into()))])));
        assert!(!all.output.contains(".git"), "{}", all.output);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn find_and_grep_skip_build_and_virtualenv_directories() {
        let dir = temp_workspace("skip-dirs");
        for skipped in crate::skip_dirs::SKIP_DIRS {
            let skipped_dir = dir.join(skipped);
            fs::create_dir_all(&skipped_dir).expect("mkdir skipped");
            fs::write(skipped_dir.join("needle.txt"), "needle\n").expect("write skipped");
        }
        fs::write(dir.join("root.txt"), "needle\n").expect("write root");

        let found = find(
            &dir,
            Some(&obj(&[("pattern", Value::String("*.txt".into()))])),
        );
        assert!(!found.is_error, "{}", found.output);
        assert_eq!(found.output, "root.txt");

        let named = find(
            &dir,
            Some(&obj(&[("pattern", Value::String("vendor/*".into()))])),
        );
        assert!(!named.is_error, "{}", named.output);
        assert_eq!(named.output, "vendor/needle.txt");

        let via_rg = grep(
            &dir,
            Some(&obj(&[("pattern", Value::String("needle".into()))])),
        );
        assert!(!via_rg.is_error, "{}", via_rg.output);
        assert!(
            via_rg.output.contains("root.txt:1:needle"),
            "{}",
            via_rg.output
        );
        for skipped in crate::skip_dirs::SKIP_DIRS {
            assert!(
                !via_rg.output.contains(&format!("{skipped}/")),
                "rg searched {skipped}: {}",
                via_rg.output
            );
        }

        let fallback = grep_fallback(&GrepOptions {
            pattern: "needle",
            target: &dir,
            workdir: &dir,
            glob: None,
            ignore_case: false,
            literal: true,
            context: 0,
            limit: 10,
        });
        assert!(!fallback.is_error, "{}", fallback.output);
        assert!(
            fallback.output.contains("root.txt:1:needle"),
            "{}",
            fallback.output
        );
        for skipped in crate::skip_dirs::SKIP_DIRS {
            assert!(
                !fallback.output.contains(&format!("{skipped}/")),
                "fallback searched {skipped}: {}",
                fallback.output
            );
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn grep_and_fallback_find_matches_with_context() {
        let dir = temp_workspace("grep");
        let res = grep(
            &dir,
            Some(&obj(&[
                ("pattern", Value::String("println".into())),
                ("glob", Value::String("*.rs".into())),
                ("context", Value::Number(1.0)),
            ])),
        );
        assert!(!res.is_error, "{}", res.output);
        assert!(res.output.contains("src/main.rs:2:"), "{}", res.output);

        // Exercise the pure-Rust fallback directly so it is always covered even when `rg` is present.
        let fallback = grep_fallback(&GrepOptions {
            pattern: "PRINTLN",
            target: &dir,
            workdir: &dir,
            glob: Some("*.rs"),
            ignore_case: true,
            literal: true,
            context: 1,
            limit: 10,
        });
        assert!(!fallback.is_error, "{}", fallback.output);
        assert!(
            fallback.output.contains("src/main.rs:2:"),
            "{}",
            fallback.output
        );
        assert!(
            fallback.output.contains("src/main.rs-1-fn main()"),
            "{}",
            fallback.output
        );

        let none = grep(
            &dir,
            Some(&obj(&[(
                "pattern",
                Value::String("no_such_symbol_xyz".into()),
            )])),
        );
        assert!(!none.is_error);
        assert_eq!(none.output, "No matches found.");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn glob_matcher_handles_wildcards_and_double_star() {
        assert!(glob_match("*.rs", "main.rs"));
        assert!(!glob_match("*.rs", "src/main.rs"));
        assert!(glob_match("**/*.rs", "main.rs"));
        assert!(glob_match("**/*.rs", "a/b/main.rs"));
        assert!(glob_match("src/**/lib.rs", "src/lib.rs"));
        assert!(glob_match("src/**/lib.rs", "src/a/b/lib.rs"));
        assert!(glob_match("file_[0-9].txt", "file_3.txt"));
        assert!(!glob_match("file_[0-9].txt", "file_a.txt"));

        // `**/` only allows zero-segment match at start or immediately after `/`.
        assert!(!glob_match("a**/b", "ab"));
        assert!(glob_match("a**/b", "a/b"));
        assert!(glob_match("a**/b", "ax/y/b"));

        // `*` backtracks properly before `**`.
        assert!(glob_match("*a**/b", "xa/b"));
        assert!(glob_match("*a**/b", "xay/z/b"));
        assert!(!glob_match("*a**/b", "x/a/b"));

        // Escapes and character class edge cases.
        assert!(glob_match(r"\[id\].tsx", "[id].tsx"));
        assert!(!glob_match(r"\[id\].tsx", "i.tsx"));
        assert!(!glob_match("[!]", "a"));
        assert!(!glob_match("[!]", "]"));
        assert!(!glob_match("[^]", "a"));
        assert!(!glob_match("[]", "a"));
        assert!(glob_match("[]a]", "]"));
        assert!(glob_match("[]a]", "a"));
        assert!(!glob_match("[]a]", "b"));
        assert!(glob_match("[!]a]", "b"));
        assert!(!glob_match("[!]a]", "]"));
        assert!(!glob_match("[!]a]", "a"));

        // Multi-`**` non-match stays O(P*T) and never blows up exponentially.
        let evil_pat = "**/**/**/**/**/**/**/**/**/**/**/x";
        let evil_txt = "a/a/a/a/a/a/a/a/a/a/a/a/a/a/a/a/a/a/a/a/a/a/a/a/y";
        assert!(!glob_match(evil_pat, evil_txt));
    }

    #[test]
    fn read_handles_overflow_empty_path_single_line_and_capped_files() {
        let dir = temp_workspace("read-edge");
        assert_eq!(display_rel(&dir, &dir), ".");

        // Empty / whitespace / bare `@` paths are rejected as missing.
        for bad in ["", "   ", "@", "@   "] {
            let res = read(&dir, Some(&obj(&[("path", Value::String(bad.into()))])));
            assert!(res.is_error, "expected error for {bad:?}");
            assert!(res.output.contains("missing required parameter `path`"));
        }

        // Integer overflow in offset + limit must not panic.
        let overflow = read(
            &dir,
            Some(&obj(&[
                ("path", Value::String("src/main.rs".into())),
                ("offset", Value::String("2".into())),
                ("limit", Value::String(usize::MAX.to_string())),
            ])),
        );
        assert!(!overflow.is_error, "{}", overflow.output);
        assert!(overflow.output.contains("println!"), "{}", overflow.output);

        // Single-line >50 KiB followed by another line includes continuation offset.
        let long_line = "x".repeat(MAX_OUTPUT_BYTES + 200);
        fs::write(dir.join("long.txt"), format!("{long_line}\nsecond line\n")).expect("write");
        let trunc = read(
            &dir,
            Some(&obj(&[("path", Value::String("long.txt".into()))])),
        );
        assert!(!trunc.is_error, "{}", trunc.output);
        assert!(
            trunc.output.contains("Use offset=2 to continue."),
            "{}",
            trunc.output
        );
        let trunc_last = read(
            &dir,
            Some(&obj(&[
                ("path", Value::String("long.txt".into())),
                ("offset", Value::Number(2.0)),
            ])),
        );
        assert!(!trunc_last.is_error);
        assert_eq!(trunc_last.output, "second line");

        // Capped read drops partial trailing line, uses `+` in brief, and emits non-contradictory footer.
        fs::write(
            dir.join("capped.txt"),
            "line1\nline2\npartial_tail_beyond_cap",
        )
        .expect("write");
        let capped_all = read_with_cap(
            &dir,
            Some(&obj(&[("path", Value::String("capped.txt".into()))])),
            18,
        );
        assert!(!capped_all.is_error, "{}", capped_all.output);
        assert!(
            capped_all.output.starts_with("line1\nline2\n\n"),
            "{}",
            capped_all.output
        );
        assert!(
            !capped_all.output.contains("partial"),
            "partial line should be dropped: {}",
            capped_all.output
        );
        assert!(
            capped_all.output.contains(
                "[File exceeds 16 MiB read cap; stopped at line 2. Use grep to search further.]"
            ),
            "{}",
            capped_all.output
        );
        assert!(!capped_all.output.contains("Use offset=3"));
        assert_eq!(capped_all.brief, "lines 1-2 of 2+");

        // Capped read with no newlines trims an incomplete multi-byte UTF-8 tail cleanly.
        let mut utf8_bytes = b"abc".to_vec();
        utf8_bytes.extend_from_slice("€".as_bytes()); // 3 bytes: E2 82 AC
        utf8_bytes.push(b'z');
        fs::write(dir.join("utf8_cap.txt"), &utf8_bytes).expect("write");
        // Cap at 5 bytes cuts right in the middle of `€` (`abc` + `E2 82`).
        let capped_utf8 = read_with_cap(
            &dir,
            Some(&obj(&[("path", Value::String("utf8_cap.txt".into()))])),
            5,
        );
        assert!(!capped_utf8.is_error, "{}", capped_utf8.output);
        assert!(
            capped_utf8.output.starts_with("abc\n\n"),
            "{}",
            capped_utf8.output
        );
        assert!(!capped_utf8.output.contains('\u{FFFD}'));

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn read_and_grep_reject_fifo_without_blocking() {
        let dir = temp_workspace("fifo");
        let fifo = dir.join("pipe.fifo");
        let status = Command::new("mkfifo").arg(&fifo).status();
        if status.is_ok_and(|s| s.success()) {
            let r = read(
                &dir,
                Some(&obj(&[("path", Value::String("pipe.fifo".into()))])),
            );
            assert!(r.is_error);
            assert!(r.output.contains("not a regular file"), "{}", r.output);

            let g = grep(
                &dir,
                Some(&obj(&[
                    ("pattern", Value::String("x".into())),
                    ("path", Value::String("pipe.fifo".into())),
                ])),
            );
            assert!(g.is_error);
            assert!(
                g.output.contains("not a regular file or directory"),
                "{}",
                g.output
            );
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn grep_rg_handles_timestamps_colons_non_utf8_relative_workdir_and_context_limit() {
        let dir = temp_workspace("grep-rg-edge");
        // Colons are legal in Unix filenames but not in Windows filenames.
        let filename = if cfg!(windows) {
            "log-12-34.txt"
        } else {
            "log:12:34.txt"
        };
        fs::write(
            dir.join(filename),
            "12:34:56 before1\n\
             12:34:57 NEEDLE one\n\
             12:34:58 after1\n\
             gap1\n\
             gap2\n\
             12:35:00 before2\n\
             12:35:01 NEEDLE two\n\
             12:35:02 after2\n\
             gap3\n\
             gap4\n\
             12:36:00 before3_must_not_leak\n\
             12:36:01 NEEDLE three\n",
        )
        .expect("write colon file");
        // Non-UTF-8 bytes in a file must not abort scanning.
        let mut non_utf8 = b"prefix\xff\xfeNEEDLE nonutf8\n".to_vec();
        non_utf8.extend_from_slice(b"after\n");
        fs::write(dir.join("z_nonutf8.txt"), &non_utf8).expect("write non-utf8");

        // Context + limit=2: two hunks separated by `--`, third match's pre-context must NOT leak.
        let res = grep(
            &dir,
            Some(&obj(&[
                ("pattern", Value::String("NEEDLE".into())),
                ("path", Value::String(filename.into())),
                ("context", Value::Number(1.0)),
                ("limit", Value::Number(2.0)),
            ])),
        );
        assert!(!res.is_error, "{}", res.output);
        assert!(
            res.output
                .contains(&format!("{filename}:2:12:34:57 NEEDLE one"))
        );
        assert!(
            res.output
                .contains(&format!("{filename}-1-12:34:56 before1"))
        );
        assert!(res.output.contains("\n--\n"), "{}", res.output);
        assert!(
            res.output
                .contains(&format!("{filename}:7:12:35:01 NEEDLE two"))
        );
        assert!(
            !res.output.contains("before3_must_not_leak"),
            "leaked pre-context: {}",
            res.output
        );
        assert!(
            !res.output.trim_end().ends_with("--"),
            "dangling separator: {}",
            res.output
        );
        assert!(res.output.contains("2 matches limit reached"));

        // Non-UTF-8 file search succeeds without aborting.
        let non_utf8_res = grep(
            &dir,
            Some(&obj(&[
                ("pattern", Value::String("NEEDLE".into())),
                ("path", Value::String("z_nonutf8.txt".into())),
            ])),
        );
        assert!(!non_utf8_res.is_error, "{}", non_utf8_res.output);
        assert!(
            non_utf8_res.output.contains("z_nonutf8.txt:1:"),
            "{}",
            non_utf8_res.output
        );

        // Relative workdir works with rg without duplicating path prefix.
        if let Ok(cwd) = std::env::current_dir()
            && let Some(rel_dir) = relative_path_from(&cwd, &dir)
        {
            let rel_res = grep(
                &rel_dir,
                Some(&obj(&[("pattern", Value::String("println".into()))])),
            );
            assert!(!rel_res.is_error, "{}", rel_res.output);
            assert!(
                rel_res.output.contains("src/main.rs:2:"),
                "{}",
                rel_res.output
            );
        }

        let _ = fs::remove_dir_all(&dir);
    }

    fn relative_path_from(base: &Path, target: &Path) -> Option<PathBuf> {
        let base_c: Vec<_> = base.components().collect();
        let target_c: Vec<_> = target.components().collect();
        if base_c.first() != target_c.first() {
            return None;
        }
        let common = base_c
            .iter()
            .zip(&target_c)
            .take_while(|(a, b)| a == b)
            .count();
        let mut rel = PathBuf::new();
        for _ in common..base_c.len() {
            rel.push("..");
        }
        for c in &target_c[common..] {
            rel.push(c.as_os_str());
        }
        Some(rel)
    }

    #[test]
    fn grep_fallback_handles_adjacent_matches_disjoint_hunks_overflow_and_workdir_glob() {
        let dir = temp_workspace("grep-fb-edge");
        fs::write(
            dir.join("src/adj.rs"),
            "hit one\nhit two\nctx after\ngap1\ngap2\nctx before\nhit three\n",
        )
        .expect("write adj");

        let res = grep_fallback(&GrepOptions {
            pattern: "hit",
            target: &dir.join("src"),
            workdir: &dir,
            glob: Some("src/*.rs"),
            ignore_case: false,
            literal: true,
            context: 1,
            limit: 10,
        });
        assert!(!res.is_error, "{}", res.output);
        let lines: Vec<&str> = res.output.lines().collect();
        assert_eq!(
            lines,
            [
                "src/adj.rs:1:hit one",
                "src/adj.rs:2:hit two",
                "src/adj.rs-3-ctx after",
                "--",
                "src/adj.rs-6-ctx before",
                "src/adj.rs:7:hit three",
            ]
        );

        // Overflow safety on context = usize::MAX.
        let huge_ctx = grep_fallback(&GrepOptions {
            pattern: "hit one",
            target: &dir.join("src/adj.rs"),
            workdir: &dir,
            glob: None,
            ignore_case: false,
            literal: true,
            context: usize::MAX,
            limit: 10,
        });
        assert!(!huge_ctx.is_error, "{}", huge_ctx.output);
        assert!(huge_ctx.output.contains("src/adj.rs:1:hit one"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn grep_fallback_probes_before_emitting_and_stops_on_the_first_excess_match() {
        let dir = temp_workspace("grep-stream");
        let mut binary = b"hit\n".to_vec();
        binary.resize(BINARY_PROBE_BYTES - 1, b'x');
        binary.push(0);
        fs::write(dir.join("0.txt"), binary).expect("write");
        fs::create_dir(dir.join("a")).expect("mkdir");
        fs::write(dir.join("a/nested.txt"), b"old\nbefore\xff\r\nhit\npost\n").expect("write");
        fs::write(dir.join("a.txt"), "start\nHiT two\r\nlast\r").expect("write");
        let opts = GrepOptions {
            pattern: "hit",
            target: &dir,
            workdir: &dir,
            glob: Some(" ./**/*.txt "),
            ignore_case: true,
            literal: true,
            context: 1,
            limit: 2,
        };
        let expected = "a/nested.txt-2-before�\na/nested.txt:3:hit\na/nested.txt-4-post\n--\na.txt-1-start\na.txt:2:HiT two\na.txt-3-last\r";
        let exact = grep_fallback(&opts);
        assert_eq!(exact.output, expected);
        assert_eq!(exact.brief, "2 matches");

        fs::write(dir.join("z.txt"), "hidden\nhit extra\n").expect("write");
        let excess = grep_fallback(&opts);
        assert_eq!(
            excess.output,
            format!("{expected}\n\n[2 matches limit reached]")
        );
        assert_eq!(excess.brief, "2+ matches");

        fs::write(
            dir.join("a.txt"),
            "first\nhit one\nbetween\nhit two\npost\nhit three\n",
        )
        .expect("write");
        let overlap = grep_fallback(&GrepOptions {
            target: &dir.join("a.txt"),
            context: 2,
            ..opts
        });
        assert_eq!(
            overlap.output,
            "a.txt-1-first\na.txt:2:hit one\na.txt-3-between\na.txt:4:hit two\na.txt-5-post\n\n[2 matches limit reached]"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn grep_fallback_replays_split_utf8_and_keeps_earliest_huge_context() {
        let dir = temp_workspace("grep-huge");
        let path = dir.join("many");
        let opts = GrepOptions {
            pattern: "hit",
            target: &path,
            workdir: &dir,
            glob: None,
            ignore_case: false,
            literal: true,
            context: 0,
            limit: 1,
        };
        let mut bytes = vec![b'\n'; BINARY_PROBE_BYTES - 1];
        bytes.extend_from_slice("€hit".as_bytes());
        fs::write(&path, bytes).expect("write");
        assert_eq!(
            grep_fallback(&opts).output,
            format!("many:{BINARY_PROBE_BYTES}:€hit")
        );

        fs::write(
            &path,
            format!("first\n{}hit", "\n".repeat(MAX_OUTPUT_BYTES)),
        )
        .expect("write");
        let huge = grep_fallback(&GrepOptions {
            context: usize::MAX,
            ..opts
        });
        let body = huge
            .output
            .strip_suffix("\n\n[50 KiB output limit reached]")
            .expect("byte limit");
        assert!(body.starts_with("many-1-first\nmany-2-\n"));
        assert!(body.len() <= MAX_OUTPUT_BYTES);
        assert_eq!(huge.brief, "0+ matches");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn find_handles_trailing_slash_skip_dirs_lexicographic_sort_and_workdir_rel() {
        let dir = temp_workspace("find-edge");
        fs::create_dir_all(dir.join("target")).expect("mkdir target");
        fs::write(dir.join("target/out.bin"), "x").expect("write");
        fs::write(dir.join(".gitignore"), "target/\n").expect("write");
        fs::create_dir_all(dir.join(".github")).expect("mkdir .github");
        fs::write(dir.join(".github/ci.yml"), "name: ci\n").expect("write");
        fs::create_dir_all(dir.join("foo")).expect("mkdir foo");
        fs::write(dir.join("foo/a.rs"), "").expect("write");
        fs::write(dir.join("foo-bar.rs"), "").expect("write");
        fs::write(dir.join("foo.rs"), "").expect("write");
        fs::write(dir.join("foo_bar.rs"), "").expect("write");

        // Trailing `/` matches directories only.
        let dirs_only = find(&dir, Some(&obj(&[("pattern", Value::String("*/".into()))])));
        assert!(!dirs_only.is_error, "{}", dirs_only.output);
        let dir_lines: Vec<&str> = dirs_only.output.lines().collect();
        assert!(dir_lines.contains(&"src/"), "{dir_lines:?}");
        assert!(dir_lines.contains(&"foo/"), "{dir_lines:?}");
        assert!(dir_lines.iter().all(|l| l.ends_with('/')), "{dir_lines:?}");

        // `.gitignore`, `.github/*`, `*target*` must NOT disable skipping `.git` or `target`.
        let gi = find(
            &dir,
            Some(&obj(&[("pattern", Value::String(".gitignore".into()))])),
        );
        assert_eq!(gi.output, ".gitignore");
        let gh = find(
            &dir,
            Some(&obj(&[("pattern", Value::String(".github/*".into()))])),
        );
        assert_eq!(gh.output, ".github/ci.yml");
        let star_target = find(
            &dir,
            Some(&obj(&[("pattern", Value::String("*target*".into()))])),
        );
        assert_eq!(star_target.output, "No files found matching pattern.");

        // Explicit `.git/*` includes `.git` without unskipping `target`.
        let git_files = find(
            &dir,
            Some(&obj(&[("pattern", Value::String(".git/*".into()))])),
        );
        assert_eq!(git_files.output, ".git/HEAD");

        // Lexicographic sort across `foo-bar.rs`, `foo.rs`, `foo/`, `foo/a.rs`, `foo_bar.rs`.
        let lex = find(
            &dir,
            Some(&obj(&[("pattern", Value::String("foo**".into()))])),
        );
        assert!(!lex.is_error, "{}", lex.output);
        let lex_lines: Vec<&str> = lex.output.lines().collect();
        assert_eq!(
            lex_lines,
            ["foo-bar.rs", "foo.rs", "foo/", "foo/a.rs", "foo_bar.rs"]
        );

        // Paths returned relative to workdir when `path` is a subdirectory.
        let sub = find(
            &dir,
            Some(&obj(&[
                ("pattern", Value::String("*.rs".into())),
                ("path", Value::String("src".into())),
            ])),
        );
        assert!(!sub.is_error, "{}", sub.output);
        assert_eq!(sub.output, "src/lib.rs\nsrc/main.rs");

        #[cfg(unix)]
        {
            fs::write(dir.join("aa0"), "").expect("write");
            fs::write(dir.join(r"aa\z"), "").expect("write");
            let normalized = find(
                &dir,
                Some(&obj(&[("pattern", Value::String("aa*".into()))])),
            );
            assert_eq!(normalized.output, "aa/z\naa0");
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ls_sorts_raw_names_before_slash_fixes_brief_and_byte_cap_footer() {
        let dir = temp_workspace("ls-edge");
        fs::create_dir_all(dir.join("a")).expect("mkdir a");
        fs::write(dir.join("a-file"), "").expect("write a-file");

        let res = ls(&dir, None);
        assert!(!res.is_error, "{}", res.output);
        let lines: Vec<&str> = res.output.lines().collect();
        let pos_a = lines.iter().position(|&l| l == "a/").expect("a/");
        let pos_af = lines.iter().position(|&l| l == "a-file").expect("a-file");
        assert!(pos_a < pos_af, "expected `a/` before `a-file`: {lines:?}");

        // Truncated with limit=1 must report `1 of N entries`, not `1 entry`.
        let one = ls(&dir, Some(&obj(&[("limit", Value::Number(1.0))])));
        assert!(!one.is_error);
        assert!(one.brief.starts_with("1 of "), "{}", one.brief);

        // >50 KiB directory listing triggers byte-cap footer without recommending `limit=total`.
        let big = dir.join("big");
        fs::create_dir_all(&big).expect("mkdir big");
        let pad = "a".repeat(120);
        for i in 0..500 {
            fs::write(big.join(format!("entry_{i:04}_{pad}")), "").expect("write entry");
        }
        let big_res = ls(
            &dir,
            Some(&obj(&[
                ("path", Value::String("big".into())),
                ("limit", Value::Number(1000.0)),
            ])),
        );
        assert!(!big_res.is_error, "{}", big_res.output);
        assert!(
            big_res
                .output
                .contains("(50 KiB limit). Narrow path to see more."),
            "{}",
            big_res.output
        );
        assert!(
            !big_res.output.contains("Use limit="),
            "should not recommend limit=total on byte cap: {}",
            big_res.output
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn grep_fallback_rejects_targets_outside_workdir() {
        let dir = temp_workspace("grep-fb-confine");
        let outside = temp_workspace("grep-fb-confine-outside");
        fs::write(outside.join("secret.txt"), "TOP_SECRET_OUTSIDE\n").expect("write");

        let opts = GrepOptions {
            pattern: "TOP_SECRET_OUTSIDE",
            target: &outside,
            workdir: &dir,
            glob: None,
            ignore_case: false,
            literal: true,
            context: 0,
            limit: 10,
        };
        let res = grep_fallback(&opts);
        assert!(res.is_error, "{}", res.output);
        assert!(
            res.output.contains("outside the working directory"),
            "{}",
            res.output
        );
        assert!(!res.output.contains("TOP_SECRET_OUTSIDE"), "{}", res.output);

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let link = dir.join("escape-link.txt");
            symlink(outside.join("secret.txt"), &link).expect("symlink");
            let link_opts = GrepOptions {
                target: &link,
                ..opts
            };
            let res = grep_fallback(&link_opts);
            assert!(res.is_error, "{}", res.output);
            assert!(
                res.output.contains("outside the working directory"),
                "{}",
                res.output
            );
            assert!(!res.output.contains("TOP_SECRET_OUTSIDE"), "{}", res.output);
        }

        let _ = fs::remove_dir_all(&outside);
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn find_and_grep_fallback_error_on_unreadable_dir() {
        use std::os::unix::fs::PermissionsExt;

        let dir = temp_workspace("unreadable");
        let locked = dir.join("locked");
        fs::create_dir_all(&locked).expect("mkdir");
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o000)).expect("chmod 000");

        // Skip assertion only when running as root (where mode 000 is still readable).
        let can_read = fs::read_dir(&locked).is_ok();
        if !can_read {
            let f = find(
                &dir,
                Some(&obj(&[
                    ("pattern", Value::String("*".into())),
                    ("path", Value::String("locked".into())),
                ])),
            );
            assert!(f.is_error, "expected error on unreadable dir: {}", f.output);

            let g = grep_fallback(&GrepOptions {
                pattern: "x",
                target: &locked,
                workdir: &dir,
                glob: None,
                ignore_case: false,
                literal: true,
                context: 0,
                limit: 10,
            });
            assert!(g.is_error, "expected error on unreadable dir: {}", g.output);
        }

        let _ = fs::set_permissions(&locked, fs::Permissions::from_mode(0o755));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn write_creates_nested_file_and_rejects_escapes() {
        let dir = temp_workspace("write-confine");
        let outside = temp_workspace("write-outside");

        let ok = write(
            &dir,
            Some(&obj(&[
                ("path", Value::String("sub/nested/hello.txt".into())),
                ("content", Value::String("line1\nline2\n".into())),
            ])),
        );
        assert!(!ok.is_error, "{}", ok.output);
        assert_eq!(
            fs::read_to_string(dir.join("sub/nested/hello.txt")).unwrap(),
            "line1\nline2\n"
        );

        let traversal = write(
            &dir,
            Some(&obj(&[
                (
                    "path",
                    Value::String("nonexistent/../../outside.txt".into()),
                ),
                ("content", Value::String("bad".into())),
            ])),
        );
        assert!(traversal.is_error);
        assert!(
            traversal.output.contains("outside the working directory"),
            "{}",
            traversal.output
        );

        let abs_outside = write(
            &dir,
            Some(&obj(&[
                (
                    "path",
                    Value::String(outside.join("bad.txt").to_string_lossy().into_owned()),
                ),
                ("content", Value::String("bad".into())),
            ])),
        );
        assert!(abs_outside.is_error);
        assert!(!outside.join("bad.txt").exists());

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let link_dir = dir.join("escape-dir");
            symlink(&outside, &link_dir).expect("symlink dir");
            let sym_dir = write(
                &dir,
                Some(&obj(&[
                    ("path", Value::String("escape-dir/new/pwn.txt".into())),
                    ("content", Value::String("bad".into())),
                ])),
            );
            assert!(sym_dir.is_error, "{}", sym_dir.output);
            assert!(!outside.join("new/pwn.txt").exists());

            let link_file = dir.join("escape-file.txt");
            let target_file = outside.join("target.txt");
            fs::write(&target_file, "keep").expect("write");
            symlink(&target_file, &link_file).expect("symlink file");
            let sym_file = write(
                &dir,
                Some(&obj(&[
                    ("path", Value::String("escape-file.txt".into())),
                    ("content", Value::String("overwritten".into())),
                ])),
            );
            assert!(sym_file.is_error, "{}", sym_file.output);
            assert_eq!(fs::read_to_string(&target_file).unwrap(), "keep");
        }

        let _ = fs::remove_dir_all(&outside);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn edit_replaces_uniquely_and_rejects_ambiguous_or_escaped_targets() {
        let dir = temp_workspace("edit-test");
        let outside = temp_workspace("edit-outside");
        fs::write(dir.join("code.txt"), "alpha\nbeta\nalpha\ngamma\n").expect("write");

        let missing = edit(
            &dir,
            Some(&obj(&[
                ("path", Value::String("code.txt".into())),
                ("old_text", Value::String("delta".into())),
                ("new_text", Value::String("omega".into())),
            ])),
        );
        assert!(missing.is_error);
        assert!(missing.output.contains("not found"), "{}", missing.output);

        let ambiguous = edit(
            &dir,
            Some(&obj(&[
                ("path", Value::String("code.txt".into())),
                ("old_text", Value::String("alpha".into())),
                ("new_text", Value::String("ALPHA".into())),
            ])),
        );
        assert!(ambiguous.is_error);
        assert!(
            ambiguous.output.contains("matched 2 times"),
            "{}",
            ambiguous.output
        );

        let unique = edit(
            &dir,
            Some(&obj(&[
                ("path", Value::String("code.txt".into())),
                ("old_text", Value::String("beta".into())),
                ("new_text", Value::String("BETA".into())),
            ])),
        );
        assert!(!unique.is_error, "{}", unique.output);
        assert_eq!(
            fs::read_to_string(dir.join("code.txt")).unwrap(),
            "alpha\nBETA\nalpha\ngamma\n"
        );

        let all = edit(
            &dir,
            Some(&obj(&[
                ("path", Value::String("code.txt".into())),
                ("old_text", Value::String("alpha".into())),
                ("new_text", Value::String("ALPHA".into())),
                ("replace_all", Value::Bool(true)),
            ])),
        );
        assert!(!all.is_error, "{}", all.output);
        assert_eq!(all.brief, "2 replacements");
        assert_eq!(
            fs::read_to_string(dir.join("code.txt")).unwrap(),
            "ALPHA\nBETA\nALPHA\ngamma\n"
        );

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let ext = outside.join("ext.txt");
            fs::write(&ext, "hello").expect("write");
            symlink(&ext, dir.join("ext-link.txt")).expect("symlink");
            let sym = edit(
                &dir,
                Some(&obj(&[
                    ("path", Value::String("ext-link.txt".into())),
                    ("old_text", Value::String("hello".into())),
                    ("new_text", Value::String("hacked".into())),
                ])),
            );
            assert!(sym.is_error);
            assert!(sym.output.contains("outside the working directory"));
            assert_eq!(fs::read_to_string(&ext).unwrap(), "hello");
        }

        let _ = fs::remove_dir_all(&outside);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn bash_runs_in_workdir_reports_exit_code_bounds_output_and_times_out() {
        let dir = temp_workspace("bash-test");

        let ok = bash(
            &dir,
            Some(&obj(&[(
                "command",
                Value::String("pwd && echo hello".into()),
            )])),
        );
        assert!(!ok.is_error, "{}", ok.output);
        assert_eq!(ok.brief, "exit 0");
        assert!(ok.output.contains("hello"), "{}", ok.output);

        let fail = bash(
            &dir,
            Some(&obj(&[(
                "command",
                Value::String("echo oops >&2; exit 7".into()),
            )])),
        );
        assert!(fail.is_error);
        assert_eq!(fail.brief, "exit 7");
        assert!(fail.output.contains("exit code: 7"), "{}", fail.output);
        assert!(fail.output.contains("oops"), "{}", fail.output);

        let big = bash(
            &dir,
            Some(&obj(&[(
                "command",
                Value::String("head -c 70000 /dev/zero | tr '\\0' 'x'".into()),
            )])),
        );
        assert!(!big.is_error, "{}", big.output);
        assert!(
            big.output.contains("Output truncated to 50 KiB"),
            "{}",
            big.output
        );
        assert!(big.output.len() <= MAX_OUTPUT_BYTES + 256);

        let timed = bash_with_timeout(
            &dir,
            Some(&obj(&[("command", Value::String("sleep 5".into()))])),
            Duration::from_millis(50),
        );
        assert!(timed.is_error);
        assert!(timed.output.contains("timed out"), "{}", timed.output);

        let _ = fs::remove_dir_all(&dir);
    }
}
