//! Companion resource directory discovery for checkpoints.

use std::path::{Path, PathBuf};

/// Conventional subdirectory some checkpoints keep a tokenizer in when their
/// primary tokenizer is something else (Qwen4 ships tiktoken ranks plus remote
/// code at the top level and a Hugging Face tokenizer here).
pub(crate) const TOKENIZER_FALLBACK_DIRS: &[&str] = &["tokenizer-compat"];

/// Returns the tokenizer directory under `root`: `root` itself when it holds
/// a tokenizer, else a preferred companion directory, else the unique
/// immediate subdirectory that holds one, falling back to `root`.
pub(crate) fn tokenizer_dir(root: &Path, has_tokenizer: impl Fn(&Path) -> bool) -> PathBuf {
    if has_tokenizer(root) {
        return root.to_path_buf();
    }
    for name in TOKENIZER_FALLBACK_DIRS {
        let candidate = root.join(name);
        if has_tokenizer(&candidate) {
            return candidate;
        }
    }
    let mut found = matching_subdirs(root, &has_tokenizer);
    if found.len() == 1 {
        found.pop().expect("one matching subdirectory")
    } else {
        root.to_path_buf()
    }
}

/// Immediate subdirectories of `root` satisfying `matches`, sorted by path.
pub(crate) fn matching_subdirs(root: &Path, matches: impl Fn(&Path) -> bool) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(root) else {
        return Vec::new();
    };
    let mut found: Vec<PathBuf> = entries
        .flatten()
        .filter(|entry| entry.file_type().is_ok_and(|ft| ft.is_dir()))
        .map(|entry| entry.path())
        .filter(|path| matches(path))
        .collect();
    found.sort();
    found
}
