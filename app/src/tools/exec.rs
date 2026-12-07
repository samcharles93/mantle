//! Implementations of the built-in read-only tools: `read`, `grep`, `find`, `ls`.
//!
//! Output is deterministic (sorted entries/paths) and bounded in both item count
//! and byte size so tool responses cannot overwhelm a model's context window.

use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use crate::template::Value;
use crate::tools::ToolResult;

/// Byte cap on a single tool response (50 KiB, matching Pi).
pub const MAX_OUTPUT_BYTES: usize = 50 * 1024;
/// Maximum file bytes read into memory by `read` (16 MiB).
const MAX_FILE_READ_BYTES: u64 = 16 * 1024 * 1024;
/// Bytes inspected for NUL bytes when rejecting binary files.
const BINARY_PROBE_BYTES: usize = 8 * 1024;
/// Default line cap for `read`.
pub const DEFAULT_READ_LIMIT: usize = 2000;
/// Default match cap for `grep`.
pub const DEFAULT_GREP_LIMIT: usize = 100;
/// Maximum characters kept on a single `grep` output line.
pub const MAX_GREP_LINE_CHARS: usize = 500;
/// Default result cap for `find`.
pub const DEFAULT_FIND_LIMIT: usize = 1000;
/// Default entry cap for `ls`.
pub const DEFAULT_LS_LIMIT: usize = 500;

/// Directories skipped by default during recursive traversal (`find` and fallback `grep`).
const SKIP_DIRS: &[&str] = &[".git", "target", "node_modules"];

/// Reads a text file with optional 1-indexed `offset` and `limit`.
pub fn read(workdir: &Path, args: Option<&Value>) -> ToolResult {
    let Some(raw_path) = arg_str(args, "path") else {
        return ToolResult::err("missing required parameter `path`");
    };
    let offset = arg_usize(args, "offset").unwrap_or(1).max(1);
    let limit = arg_usize(args, "limit")
        .unwrap_or(DEFAULT_READ_LIMIT)
        .max(1);
    let path = resolve_path(workdir, Some(raw_path));

    let meta = match fs::metadata(&path) {
        Ok(m) => m,
        Err(err) => return ToolResult::err(format!("{}: {err}", display_rel(workdir, &path))),
    };
    if meta.is_dir() {
        return ToolResult::err(format!(
            "{} is a directory; use `ls` to list its entries",
            display_rel(workdir, &path)
        ));
    }

    let file = match File::open(&path) {
        Ok(f) => f,
        Err(err) => return ToolResult::err(format!("{}: {err}", display_rel(workdir, &path))),
    };
    let mut raw = Vec::new();
    let capped_read = meta.len() > MAX_FILE_READ_BYTES;
    if let Err(err) = file.take(MAX_FILE_READ_BYTES).read_to_end(&mut raw) {
        return ToolResult::err(format!("{}: {err}", display_rel(workdir, &path)));
    }
    let probe = &raw[..raw.len().min(BINARY_PROBE_BYTES)];
    if probe.contains(&0) {
        return ToolResult::err(format!(
            "{} appears to be a binary file",
            display_rel(workdir, &path)
        ));
    }

    let text = String::from_utf8_lossy(&raw);
    let lines: Vec<&str> = text.lines().collect();
    let total = lines.len();
    if total == 0 {
        return ToolResult::ok("(empty file)".to_string(), "empty file");
    }
    if offset > total {
        return ToolResult::err(format!(
            "offset {offset} is beyond end of file ({total} lines)"
        ));
    }

    let start_idx = offset - 1;
    let end_cap = (start_idx + limit).min(total);
    let mut out = String::new();
    let mut shown = 0usize;
    let mut truncated_by_bytes = false;
    let mut truncated_single_line = false;

    for &line in &lines[start_idx..end_cap] {
        let sep = usize::from(!out.is_empty());
        if out.len() + sep + line.len() > MAX_OUTPUT_BYTES {
            if shown == 0 {
                let cut = floor_char_boundary(line, MAX_OUTPUT_BYTES);
                out.push_str(&line[..cut]);
                shown = 1;
                truncated_single_line = true;
            }
            truncated_by_bytes = true;
            break;
        }
        if sep > 0 {
            out.push('\n');
        }
        out.push_str(line);
        shown += 1;
    }

    let last_line = offset + shown - 1;
    let has_more = last_line < total || capped_read;
    if truncated_single_line {
        out.push_str(&format!(
            "\n\n[Line {offset} truncated to {} KiB ({} total bytes on line).]",
            MAX_OUTPUT_BYTES / 1024,
            lines[start_idx].len()
        ));
    } else if has_more {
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
    }

    let brief = if has_more {
        format!("lines {offset}-{last_line} of {total}")
    } else if shown == 1 {
        "1 line".to_string()
    } else {
        format!("{shown} lines")
    };
    ToolResult::ok(out, brief)
}

/// Lists directory entries sorted alphabetically, with `/` on directories.
pub fn ls(workdir: &Path, args: Option<&Value>) -> ToolResult {
    let raw_path = arg_str(args, "path");
    let limit = arg_usize(args, "limit").unwrap_or(DEFAULT_LS_LIMIT).max(1);
    let path = resolve_path(workdir, raw_path);

    let meta = match fs::metadata(&path) {
        Ok(m) => m,
        Err(err) => return ToolResult::err(format!("{}: {err}", display_rel(workdir, &path))),
    };
    if !meta.is_dir() {
        return ToolResult::err(format!(
            "{} is not a directory; use `read` to inspect a file",
            display_rel(workdir, &path)
        ));
    }

    let dir = match fs::read_dir(&path) {
        Ok(d) => d,
        Err(err) => return ToolResult::err(format!("{}: {err}", display_rel(workdir, &path))),
    };

    let mut entries = Vec::new();
    for item in dir {
        let Ok(entry) = item else {
            continue;
        };
        let mut name = entry.file_name().to_string_lossy().into_owned();
        let is_dir = entry
            .file_type()
            .map(|ft| ft.is_dir() || (ft.is_symlink() && entry.path().is_dir()))
            .unwrap_or(false);
        if is_dir {
            name.push('/');
        }
        entries.push(name);
    }
    entries.sort_by(|a, b| {
        a.to_ascii_lowercase()
            .cmp(&b.to_ascii_lowercase())
            .then_with(|| a.cmp(b))
    });

    if entries.is_empty() {
        return ToolResult::ok("(empty directory)".to_string(), "empty");
    }

    let total = entries.len();
    let (mut out, shown, by_bytes) = join_bounded(&entries, limit, MAX_OUTPUT_BYTES);
    let truncated = shown < total;
    if truncated {
        let note = if by_bytes {
            format!(" ({} KiB limit)", MAX_OUTPUT_BYTES / 1024)
        } else {
            String::new()
        };
        out.push_str(&format!(
            "\n\n[Showing {shown} of {total} entries{note}. Use limit={total} or narrow path to see more.]"
        ));
    }

    let brief = if shown == 1 {
        "1 entry".to_string()
    } else if truncated {
        format!("{shown} of {total} entries")
    } else {
        format!("{shown} entries")
    };
    ToolResult::ok(out, brief)
}

/// Finds files and directories matching a glob pattern, sorted deterministically.
pub fn find(workdir: &Path, args: Option<&Value>) -> ToolResult {
    let Some(pattern) = arg_str(args, "pattern").filter(|p| !p.trim().is_empty()) else {
        return ToolResult::err("missing required parameter `pattern`");
    };
    let raw_path = arg_str(args, "path");
    let limit = arg_usize(args, "limit")
        .unwrap_or(DEFAULT_FIND_LIMIT)
        .max(1);
    let root = resolve_path(workdir, raw_path);

    let meta = match fs::metadata(&root) {
        Ok(m) => m,
        Err(err) => return ToolResult::err(format!("{}: {err}", display_rel(workdir, &root))),
    };
    if !meta.is_dir() {
        return ToolResult::err(format!(
            "{} is not a directory",
            display_rel(workdir, &root)
        ));
    }

    let norm_pattern = pattern.trim().trim_start_matches("./");
    let include_skipped = SKIP_DIRS
        .iter()
        .any(|d| norm_pattern.contains(d) || root.components().any(|c| c.as_os_str() == *d));

    let mut results = Vec::new();
    let mut hit_limit = false;
    walk_find(
        &root,
        &root,
        norm_pattern,
        include_skipped,
        limit,
        &mut results,
        &mut hit_limit,
    );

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

fn walk_find(
    root: &Path,
    dir: &Path,
    pattern: &str,
    include_skipped: bool,
    limit: usize,
    out: &mut Vec<String>,
    hit_limit: &mut bool,
) {
    if *hit_limit {
        return;
    }
    let Ok(read_dir) = fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<_> = read_dir.flatten().collect();
    entries.sort_by_key(|e| e.file_name());

    for entry in entries {
        if *hit_limit {
            return;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        let is_dir = ft.is_dir();
        if is_dir && !include_skipped && SKIP_DIRS.contains(&name.as_str()) {
            continue;
        }
        let path = entry.path();
        let rel = path
            .strip_prefix(root)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");
        if glob_matches_path(pattern, &rel, &name) {
            if out.len() >= limit {
                *hit_limit = true;
                return;
            }
            let mut formatted = rel;
            if is_dir {
                formatted.push('/');
            }
            out.push(formatted);
        }
        if is_dir && !ft.is_symlink() {
            walk_find(root, &path, pattern, include_skipped, limit, out, hit_limit);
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
    let target = resolve_path(workdir, raw_path);

    if let Err(err) = fs::metadata(&target) {
        return ToolResult::err(format!("{}: {err}", display_rel(workdir, &target)));
    }

    let opts = GrepOptions {
        pattern,
        target: &target,
        workdir,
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

/// Returns `None` only when `rg` is not installed on `PATH`.
fn grep_with_rg(opts: &GrepOptions<'_>) -> Option<ToolResult> {
    let mut cmd = Command::new("rg");
    cmd.arg("--no-heading")
        .arg("--line-number")
        .arg("--color=never")
        .arg("--with-filename")
        .arg("--sort=path");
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
    cmd.arg("--").arg(opts.pattern).arg(opts.target);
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
    let reader = BufReader::new(stdout);
    let mut lines_out = Vec::new();
    let mut match_count = 0usize;
    let mut total_bytes = 0usize;
    let mut truncated_limit = false;
    let mut truncated_bytes = false;
    let mut any_line_truncated = false;

    for raw_line in reader.lines() {
        let Ok(line) = raw_line else {
            break;
        };
        let is_match = is_rg_match_line(&line);
        if is_match && match_count >= opts.limit {
            truncated_limit = true;
            break;
        }
        let cleaned = relativize_grep_line(&line, opts.workdir);
        let (clipped, clipped_flag) = clip_line(&cleaned, MAX_GREP_LINE_CHARS);
        any_line_truncated |= clipped_flag;
        let extra = clipped.len() + usize::from(!lines_out.is_empty());
        if total_bytes + extra > MAX_OUTPUT_BYTES {
            truncated_bytes = true;
            break;
        }
        total_bytes += extra;
        lines_out.push(clipped);
        if is_match {
            match_count += 1;
        }
    }

    if truncated_limit || truncated_bytes {
        let _ = child.kill();
    }
    let status = child.wait();

    if lines_out.is_empty() {
        if let Ok(exit) = status
            && !exit.success()
            && exit.code() != Some(1)
        {
            let mut err_buf = String::new();
            if let Some(mut stderr) = child.stderr.take() {
                let _ = stderr.read_to_string(&mut err_buf);
            }
            let msg = err_buf.trim();
            if !msg.is_empty() {
                return Some(ToolResult::err(msg.to_string()));
            }
        }
        return Some(ToolResult::ok("No matches found.".to_string(), "0 matches"));
    }

    Some(finalize_grep(
        lines_out,
        match_count,
        opts.limit,
        truncated_limit,
        truncated_bytes,
        any_line_truncated,
    ))
}

/// Pure-Rust fallback when `rg` is unavailable (matches substring literally).
fn grep_fallback(opts: &GrepOptions<'_>) -> ToolResult {
    let needle = if opts.ignore_case {
        opts.pattern.to_ascii_lowercase()
    } else {
        opts.pattern.to_string()
    };

    let mut files = Vec::new();
    if opts.target.is_file() {
        files.push(opts.target.to_path_buf());
    } else {
        collect_searchable_files(opts.target, opts.target, opts.glob, &mut files);
    }

    let mut lines_out = Vec::new();
    let mut match_count = 0usize;
    let mut total_bytes = 0usize;
    let mut truncated_limit = false;
    let mut truncated_bytes = false;
    let mut any_line_truncated = false;

    'outer: for file_path in files {
        let Ok(file) = File::open(&file_path) else {
            continue;
        };
        let mut raw = Vec::new();
        if file
            .take(MAX_FILE_READ_BYTES)
            .read_to_end(&mut raw)
            .is_err()
        {
            continue;
        }
        if raw[..raw.len().min(BINARY_PROBE_BYTES)].contains(&0) {
            continue;
        }
        let text = String::from_utf8_lossy(&raw);
        let file_lines: Vec<&str> = text.lines().collect();
        let display_path = display_rel(opts.workdir, &file_path);

        let mut matched_indices = Vec::new();
        for (idx, &line) in file_lines.iter().enumerate() {
            let hit = if opts.ignore_case {
                line.to_ascii_lowercase().contains(&needle)
            } else {
                line.contains(&needle)
            };
            if hit {
                matched_indices.push(idx);
            }
        }
        if matched_indices.is_empty() {
            continue;
        }

        let mut emitted = vec![false; file_lines.len()];
        for idx in matched_indices {
            if match_count >= opts.limit {
                truncated_limit = true;
                break 'outer;
            }
            let lo = idx.saturating_sub(opts.context);
            let hi = (idx + opts.context).min(file_lines.len() - 1);
            for (line_idx, &line_text) in file_lines.iter().enumerate().take(hi + 1).skip(lo) {
                if emitted[line_idx] {
                    continue;
                }
                emitted[line_idx] = true;
                let sep = if line_idx == idx { ':' } else { '-' };
                let formatted = format!("{display_path}{sep}{}{sep}{line_text}", line_idx + 1);
                let (clipped, clipped_flag) = clip_line(&formatted, MAX_GREP_LINE_CHARS);
                any_line_truncated |= clipped_flag;
                let extra = clipped.len() + usize::from(!lines_out.is_empty());
                if total_bytes + extra > MAX_OUTPUT_BYTES {
                    truncated_bytes = true;
                    break 'outer;
                }
                total_bytes += extra;
                lines_out.push(clipped);
            }
            match_count += 1;
        }
    }

    if lines_out.is_empty() {
        return ToolResult::ok("No matches found.".to_string(), "0 matches");
    }

    finalize_grep(
        lines_out,
        match_count,
        opts.limit,
        truncated_limit,
        truncated_bytes,
        any_line_truncated,
    )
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

fn collect_searchable_files(root: &Path, dir: &Path, glob: Option<&str>, out: &mut Vec<PathBuf>) {
    let Ok(read_dir) = fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<_> = read_dir.flatten().collect();
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        let name = entry.file_name().to_string_lossy().into_owned();
        let path = entry.path();
        if ft.is_dir() {
            if SKIP_DIRS.contains(&name.as_str()) || ft.is_symlink() {
                continue;
            }
            collect_searchable_files(root, &path, glob, out);
        } else if ft.is_file() {
            if let Some(pattern) = glob {
                let rel = path
                    .strip_prefix(root)
                    .unwrap_or(&path)
                    .to_string_lossy()
                    .replace('\\', "/");
                if !glob_matches_path(pattern, &rel, &name) {
                    continue;
                }
            }
            out.push(path);
        }
    }
}

/// Distinguishes `rg` match lines (`path:12:text`) from context lines
/// (`path-11-text`) and group separators (`--`).
fn is_rg_match_line(line: &str) -> bool {
    if line == "--" {
        return false;
    }
    let Some((_, rest)) = line.split_once(':') else {
        return false;
    };
    let Some((digits, _)) = rest.split_once(':') else {
        return false;
    };
    !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())
}

fn relativize_grep_line(line: &str, workdir: &Path) -> String {
    let prefix = format!("{}/", workdir.to_string_lossy().trim_end_matches('/'));
    if let Some(stripped) = line.strip_prefix(&prefix) {
        stripped.to_string()
    } else {
        line.to_string()
    }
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

fn resolve_path(workdir: &Path, raw: Option<&str>) -> PathBuf {
    let Some(raw) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return workdir.to_path_buf();
    };
    let cleaned = raw.strip_prefix('@').unwrap_or(raw);
    if let Some(rest) = cleaned.strip_prefix("~/")
        && let Ok(home) = std::env::var("HOME")
    {
        return PathBuf::from(home).join(rest);
    }
    let p = Path::new(cleaned);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        workdir.join(p)
    }
}

fn display_rel(workdir: &Path, path: &Path) -> String {
    path.strip_prefix(workdir)
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/")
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

/// Matches a glob pattern against a relative path or basename.
///
/// Patterns without `/` match against the entry's basename (so `*.rs` matches
/// `src/main.rs`). Patterns with `/` match against the full relative path.
pub(crate) fn glob_matches_path(pattern: &str, rel_path: &str, file_name: &str) -> bool {
    if pattern.contains('/') {
        glob_match(pattern, rel_path)
    } else {
        glob_match(pattern, file_name)
    }
}

/// Glob matcher supporting `*` (non-`/`), `**` (any path segments), `?` (single
/// non-`/` char), and `[abc]` / `[a-z]` character classes.
pub(crate) fn glob_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    glob_match_slice(&p, &t)
}

fn glob_match_slice(p: &[char], t: &[char]) -> bool {
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_pi: Option<usize> = None;
    let mut star_ti = 0usize;

    while ti < t.len() {
        if pi + 1 < p.len() && p[pi] == '*' && p[pi + 1] == '*' {
            // `**` matches across directory boundaries; collapse consecutive `*`
            // and an optional following `/` so `**/foo` also matches `foo`.
            let mut next_pi = pi + 2;
            while next_pi < p.len() && p[next_pi] == '*' {
                next_pi += 1;
            }
            if next_pi < p.len() && p[next_pi] == '/' {
                let after_slash = &p[next_pi + 1..];
                if glob_match_slice(after_slash, &t[ti..]) {
                    return true;
                }
                for cut in ti..t.len() {
                    if t[cut] == '/' && glob_match_slice(after_slash, &t[cut + 1..]) {
                        return true;
                    }
                }
                return false;
            }
            for cut in ti..=t.len() {
                if glob_match_slice(&p[next_pi..], &t[cut..]) {
                    return true;
                }
            }
            return false;
        }
        if pi < p.len() && p[pi] == '*' {
            star_pi = Some(pi);
            star_ti = ti;
            pi += 1;
        } else if pi < p.len() && p[pi] == '?' && t[ti] != '/' {
            pi += 1;
            ti += 1;
        } else if pi < p.len()
            && p[pi] == '['
            && let Some((matched, end_pi)) = match_char_class(&p[pi..], t[ti])
        {
            if matched && t[ti] != '/' {
                pi += end_pi;
                ti += 1;
            } else if let Some(sp) = star_pi
                && t[star_ti] != '/'
            {
                star_ti += 1;
                ti = star_ti;
                pi = sp + 1;
            } else {
                return false;
            }
        } else if pi < p.len() && p[pi] == t[ti] {
            pi += 1;
            ti += 1;
        } else if let Some(sp) = star_pi
            && t[star_ti] != '/'
        {
            star_ti += 1;
            ti = star_ti;
            pi = sp + 1;
        } else {
            return false;
        }
    }

    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

fn match_char_class(p: &[char], ch: char) -> Option<(bool, usize)> {
    let close = p[1..].iter().position(|&c| c == ']')? + 1;
    let body = &p[1..close];
    if body.is_empty() {
        return None;
    }
    let (negated, chars) = if matches!(body[0], '!' | '^') {
        (true, &body[1..])
    } else {
        (false, body)
    };
    let mut matched = false;
    let mut i = 0;
    while i < chars.len() {
        if i + 2 < chars.len() && chars[i + 1] == '-' {
            if ch >= chars[i] && ch <= chars[i + 2] {
                matched = true;
            }
            i += 3;
        } else {
            if ch == chars[i] {
                matched = true;
            }
            i += 1;
        }
    }
    Some((if negated { !matched } else { matched }, close + 1))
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
    }
}
