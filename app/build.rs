//! Stamp `MANTLE_BUILD_VERSION` and `MANTLE_BUILD_COMMIT` from the release
//! environment override, an exact `vN` git tag, or the commit count on `HEAD`.

use std::cmp::Reverse;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=MANTLE_VERSION");
    println!("cargo:rerun-if-env-changed=MANTLE_COMMIT");
    println!("cargo:rerun-if-env-changed=MANTLE_BUILD_TIME");

    let manifest_dir = env::var_os("CARGO_MANIFEST_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));

    emit_git_rerun_hints(&manifest_dir);

    let version = resolve_version(&manifest_dir);
    println!("cargo:rustc-env=MANTLE_BUILD_VERSION={version}");

    if let Some(commit) = resolve_commit(&manifest_dir) {
        println!("cargo:rustc-env=MANTLE_BUILD_COMMIT={commit}");
    }

    if let Ok(target) = env::var("TARGET") {
        println!("cargo:rustc-env=MANTLE_BUILD_TARGET={target}");
    }
}

fn non_empty_env(name: &str) -> Option<String> {
    env::var(name)
        .ok()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
}

fn git_output(dir: &Path, args: &[&str]) -> Option<String> {
    let output = Command::new("git")
        .current_dir(dir)
        .args(args)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8(output.stdout).ok()?;
    let trimmed = text.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

fn git_path(dir: &Path, rel: &str) -> Option<PathBuf> {
    let raw = git_output(dir, &["rev-parse", "--git-path", rel])?;
    Some(dir.join(raw))
}

fn emit_git_rerun_hints(dir: &Path) {
    if let Some(head_path) = git_path(dir, "HEAD")
        && head_path.is_file()
    {
        println!("cargo:rerun-if-changed={}", head_path.display());
        if let Ok(contents) = fs::read_to_string(&head_path)
            && let Some(reference) = contents.trim().strip_prefix("ref: ")
            && let Some(ref_path) = git_path(dir, reference.trim())
            && ref_path.is_file()
        {
            println!("cargo:rerun-if-changed={}", ref_path.display());
        }
    }

    if let Some(packed_refs) = git_path(dir, "packed-refs")
        && packed_refs.is_file()
    {
        println!("cargo:rerun-if-changed={}", packed_refs.display());
    }

    if let Some(tags_dir) = git_path(dir, "refs/tags")
        && tags_dir.is_dir()
    {
        println!("cargo:rerun-if-changed={}", tags_dir.display());
    }
}

/// Parses a `vN` or `vN-prerelease` tag, rejecting legacy SemVer or zero-prefixed tags.
fn parse_vn_tag(tag: &str) -> Option<(u64, bool)> {
    let rest = tag.strip_prefix('v')?;
    let (digits, suffix) = match rest.split_once('-') {
        Some((digits, suffix)) => (digits, Some(suffix)),
        None => (rest, None),
    };
    if digits.is_empty() || digits.starts_with('0') || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let count = digits.parse::<u64>().ok()?;
    if let Some(suffix) = suffix
        && (suffix.is_empty()
            || !suffix
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'-'))
    {
        return None;
    }
    Some((count, suffix.is_some()))
}

fn resolve_version(dir: &Path) -> String {
    if let Some(version) = non_empty_env("MANTLE_VERSION") {
        return version;
    }

    if let Some(tags_raw) = git_output(dir, &["tag", "--points-at", "HEAD"]) {
        let mut parsed: Vec<(bool, Reverse<u64>, &str)> = tags_raw
            .lines()
            .map(str::trim)
            .filter_map(|tag| {
                parse_vn_tag(tag).map(|(n, has_suffix)| (has_suffix, Reverse(n), tag))
            })
            .collect();
        parsed.sort_unstable();
        if let Some((_, _, tag)) = parsed.first() {
            return (*tag).to_string();
        }
    }

    // Shallow CI checkouts have truncated history, so `git rev-list --count HEAD`
    // would report 1 instead of the repository commit count.
    if git_output(dir, &["rev-parse", "--is-shallow-repository"]).as_deref() == Some("false")
        && let Some(count_raw) = git_output(dir, &["rev-list", "--count", "HEAD"])
        && let Ok(count) = count_raw.parse::<u64>()
        && count > 0
    {
        return format!("v{count}");
    }

    "dev".to_string()
}

fn resolve_commit(dir: &Path) -> Option<String> {
    non_empty_env("MANTLE_COMMIT").or_else(|| git_output(dir, &["rev-parse", "--short", "HEAD"]))
}
