//! Builds a prompt-lookup workspace index from a directory of text files.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use mantle_engine::lookup::LookupIndex;
use mantle_tokenizer::Tokenizer;

const MAX_FILE_BYTES: u64 = 1024 * 1024;
const BINARY_PROBE_BYTES: usize = 8 * 1024;

/// Lightweight directory freshness stamp used to detect modified files.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DirStamp {
    pub file_count: usize,
    pub max_mtime: Option<SystemTime>,
}

/// Walk `dir` in sorted order and compute its freshness stamp.
pub(crate) fn dir_stamp(dir: &Path) -> Result<DirStamp, String> {
    let root = canonical_dir(dir)?;
    let mut visited = HashSet::from([root.clone()]);
    let mut stamp = DirStamp::default();
    visit_dir(&root, &root, &mut visited, &mut |path| {
        if let Ok(meta) = fs::metadata(path) {
            stamp.file_count += 1;
            if let Ok(mtime) = meta.modified() {
                stamp.max_mtime = Some(match stamp.max_mtime {
                    Some(prev) => prev.max(mtime),
                    None => mtime,
                });
            }
        }
        Ok(true)
    })?;
    Ok(stamp)
}

/// Walk `dir` in sorted order and index the text files that fit.
pub(crate) fn build(dir: &Path, tokenizer: &Tokenizer) -> Result<LookupIndex, String> {
    build_into(LookupIndex::new(), dir, tokenizer)
}

fn canonical_dir(dir: &Path) -> Result<PathBuf, String> {
    let root = dir
        .canonicalize()
        .map_err(|err| format!("lookup index: {}: {err}", dir.display()))?;
    if !root.is_dir() {
        return Err(format!(
            "lookup index: {} is not a directory",
            dir.display()
        ));
    }
    Ok(root)
}

fn build_into(
    mut index: LookupIndex,
    dir: &Path,
    tokenizer: &Tokenizer,
) -> Result<LookupIndex, String> {
    let root = canonical_dir(dir)?;
    let mut visited = HashSet::from([root.clone()]);
    visit_dir(&root, &root, &mut visited, &mut |path| {
        add_file(&mut index, path, tokenizer)
    })?;
    Ok(index)
}

fn visit_dir(
    dir: &Path,
    root: &Path,
    visited: &mut HashSet<PathBuf>,
    on_file: &mut dyn FnMut(&Path) -> Result<bool, String>,
) -> Result<bool, String> {
    let mut entries = fs::read_dir(dir)
        .map_err(|err| format!("lookup index: {}: {err}", dir.display()))?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|err| format!("lookup index: {}: {err}", dir.display()))?;
    entries.sort_by_key(|entry| entry.file_name());
    for entry in entries {
        let name = entry.file_name();
        if matches!(name.to_str(), Some(".git" | "target" | "node_modules")) {
            continue;
        }
        let path = entry.path();
        let file_type = entry
            .file_type()
            .map_err(|err| format!("lookup index: {}: {err}", path.display()))?;
        if file_type.is_symlink() {
            let Ok(resolved) = path.canonicalize() else {
                continue;
            };
            if !resolved.starts_with(root) {
                continue;
            }
            let Ok(meta) = fs::metadata(&resolved) else {
                continue;
            };
            if meta.is_dir() {
                if visited.insert(resolved.clone())
                    && !visit_dir(&resolved, root, visited, on_file)?
                {
                    return Ok(false);
                }
            } else if meta.is_file() && !on_file(&resolved)? {
                return Ok(false);
            }
        } else if file_type.is_dir() {
            if visited.insert(path.clone()) && !visit_dir(&path, root, visited, on_file)? {
                return Ok(false);
            }
        } else if file_type.is_file() && !on_file(&path)? {
            return Ok(false);
        }
    }
    Ok(true)
}

fn add_file(index: &mut LookupIndex, path: &Path, tokenizer: &Tokenizer) -> Result<bool, String> {
    let meta =
        fs::metadata(path).map_err(|err| format!("lookup index: {}: {err}", path.display()))?;
    if meta.len() > MAX_FILE_BYTES {
        return Ok(true);
    }
    let bytes = fs::read(path).map_err(|err| format!("lookup index: {}: {err}", path.display()))?;
    if bytes[..bytes.len().min(BINARY_PROBE_BYTES)].contains(&0) {
        return Ok(true);
    }
    let Ok(text) = std::str::from_utf8(&bytes) else {
        return Ok(true);
    };
    let ids: Vec<i32> = tokenizer
        .encode_raw(text)
        .map_err(|err| format!("lookup index: {}: {err}", path.display()))?
        .into_iter()
        .map(|id| id as i32)
        .collect();
    if ids.is_empty() {
        return Ok(true);
    }
    Ok(index.add_tokens(&ids) == ids.len())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use mantle_engine::lookup::{LookupDrafter, PromptLookup};

    use super::*;

    fn tokenizer() -> Tokenizer {
        let json = br#"{"version":"1.0","model":{"type":"BPE","vocab":{"a":0,"b":1,"c":2,"d":3,"e":4,"f":5},"merges":[]}}"#;
        Tokenizer::from_slices(json, b"").expect("tokenizer")
    }

    fn temp_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "mantle-lookup-index-{label}-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        dir
    }

    fn propose(index: &Arc<LookupIndex>, ctx: &[i32]) -> Vec<i32> {
        let mut drafter = LookupDrafter::with_index(PromptLookup::new(4), Some(Arc::clone(index)));
        let mut out = Vec::new();
        drafter.propose(ctx, &mut out);
        out
    }

    #[test]
    fn builds_nested_files_in_sorted_order() {
        let dir = temp_dir("order");
        fs::create_dir_all(dir.join("a")).expect("nested");
        fs::write(dir.join("a/first.txt"), "abcda").expect("write");
        fs::write(dir.join("a/second.txt"), "abcb").expect("write");
        fs::write(dir.join("z.txt"), "abba").expect("write");

        let index = Arc::new(build(&dir, &tokenizer()).expect("build"));
        assert_eq!(index.tokens_len(), 13);
        assert_eq!(propose(&index, &[0, 1]), vec![1, 0]);
        assert_eq!(propose(&index, &[2, 3]), vec![0]);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn skips_binary_files_and_skipped_directories() {
        let dir = temp_dir("skip");
        fs::create_dir_all(dir.join(".git")).expect("git");
        fs::create_dir_all(dir.join("target")).expect("target");
        fs::create_dir_all(dir.join("node_modules")).expect("node_modules");
        fs::write(dir.join("keep.txt"), "abab").expect("write");
        fs::write(dir.join(".git/x.txt"), "aabb").expect("write");
        fs::write(dir.join("target/y.txt"), "bbcc").expect("write");
        fs::write(dir.join("node_modules/z.txt"), "ccdd").expect("write");
        fs::write(dir.join("binary.bin"), b"dddd\0rest").expect("write");

        let index = Arc::new(build(&dir, &tokenizer()).expect("build"));
        assert_eq!(index.tokens_len(), 4);
        assert_eq!(propose(&index, &[0, 1]), vec![0, 1]);
        for skipped in [[0, 0], [1, 1], [2, 2], [3, 3]] {
            assert_eq!(propose(&index, &skipped), Vec::<i32>::new(), "{skipped:?}");
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn refuses_missing_or_non_directory_paths() {
        let dir = temp_dir("paths");
        let missing = dir.join("nope");
        let err = build(&missing, &tokenizer()).expect_err("missing path");
        assert!(err.contains("lookup index"), "{err}");
        assert!(err.contains("nope"), "{err}");

        let file = dir.join("plain.txt");
        fs::write(&file, "abc").expect("write");
        let err = build(&file, &tokenizer()).expect_err("file path");
        assert!(err.contains("not a directory"), "{err}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn stops_at_a_full_index() {
        let dir = temp_dir("full");
        fs::write(dir.join("1.txt"), "abcd").expect("write");
        fs::write(dir.join("2.txt"), "abef").expect("write");
        fs::write(dir.join("3.txt"), "cdcd").expect("write");

        let index = Arc::new(
            build_into(LookupIndex::with_max_tokens(6), &dir, &tokenizer()).expect("build"),
        );
        assert_eq!(index.tokens_len(), 6);
        assert_eq!(propose(&index, &[0, 1]), vec![2, 3]);
        assert_eq!(propose(&index, &[2, 3]), Vec::<i32>::new());
        let _ = fs::remove_dir_all(&dir);
    }
}
