//! Builds a prompt-lookup workspace index from a directory of text files.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use mantle_engine::lookup::LookupIndex;
use mantle_tokenizer::Tokenizer;

const MAX_FILE_BYTES: u64 = 1024 * 1024;
const BINARY_PROBE_BYTES: usize = 8 * 1024;
const DISK_STAMP_BYTES: usize = 24;

/// Lightweight directory freshness stamp used to detect modified files.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DirStamp {
    pub file_count: usize,
    pub max_mtime: Option<SystemTime>,
}

impl DirStamp {
    fn encode(self) -> [u8; DISK_STAMP_BYTES] {
        let mut buf = [0u8; DISK_STAMP_BYTES];
        buf[0..8].copy_from_slice(&(self.file_count as u64).to_le_bytes());
        match self
            .max_mtime
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        {
            Some(dur) => {
                buf[8..16].copy_from_slice(&dur.as_secs().to_le_bytes());
                buf[16..20].copy_from_slice(&dur.subsec_nanos().to_le_bytes());
                buf[20..24].copy_from_slice(&1u32.to_le_bytes());
            }
            None => {
                buf[20..24].copy_from_slice(&0u32.to_le_bytes());
            }
        }
        buf
    }

    fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < DISK_STAMP_BYTES {
            return None;
        }
        let file_count = usize::try_from(u64::from_le_bytes(bytes[0..8].try_into().ok()?)).ok()?;
        let has_mtime = u32::from_le_bytes(bytes[20..24].try_into().ok()?);
        let max_mtime = match has_mtime {
            0 => None,
            1 => {
                let secs = u64::from_le_bytes(bytes[8..16].try_into().ok()?);
                let nanos = u32::from_le_bytes(bytes[16..20].try_into().ok()?);
                Some(UNIX_EPOCH + std::time::Duration::new(secs, nanos))
            }
            _ => return None,
        };
        Some(Self {
            file_count,
            max_mtime,
        })
    }
}

/// Default on-disk cache directory for persisted lookup indexes.
pub(crate) fn default_cache_dir() -> Option<PathBuf> {
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME")
        && !xdg.is_empty()
    {
        return Some(PathBuf::from(xdg).join("mantle/lookup"));
    }
    std::env::var("HOME")
        .ok()
        .filter(|h| !h.is_empty())
        .map(|h| PathBuf::from(h).join(".cache/mantle/lookup"))
}

fn cache_file_path(cache_dir: &Path, canonical_root: &Path, model_id: &str) -> PathBuf {
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0x8422_2325_cbf2_9ce4;
    for &b in canonical_root
        .to_string_lossy()
        .as_bytes()
        .iter()
        .chain(std::iter::once(&0u8))
        .chain(model_id.as_bytes())
    {
        h1 = (h1 ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        h2 = (h2.rotate_left(7) ^ u64::from(b)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
    cache_dir.join(format!("lookup-{h1:016x}{h2:016x}.mlkx"))
}

/// Load a persisted [`LookupIndex`] when its on-disk [`DirStamp`] matches
/// `stamp`, or build a fresh one and persist it atomically. Returns
/// `(index, loaded_from_disk)`.
pub(crate) fn load_or_build_cached(
    canonical_root: &Path,
    model_id: &str,
    stamp: DirStamp,
    tokenizer: &Tokenizer,
    cache_dir: Option<&Path>,
    force_refresh: bool,
) -> Result<(LookupIndex, bool), String> {
    let cache_path = cache_dir.map(|dir| cache_file_path(dir, canonical_root, model_id));
    if !force_refresh
        && let Some(path) = &cache_path
        && let Ok(bytes) = fs::read(path)
        && bytes.len() > DISK_STAMP_BYTES
        && DirStamp::decode(&bytes[..DISK_STAMP_BYTES]) == Some(stamp)
        && let Ok(index) = LookupIndex::from_bytes(&bytes[DISK_STAMP_BYTES..])
    {
        return Ok((index, true));
    }

    let index = build(canonical_root, tokenizer)?;
    if let Some(path) = &cache_path
        && let Some(parent) = path.parent()
        && fs::create_dir_all(parent).is_ok()
    {
        let payload = index.to_bytes();
        let mut full = Vec::with_capacity(DISK_STAMP_BYTES + payload.len());
        full.extend_from_slice(&stamp.encode());
        full.extend_from_slice(&payload);
        let tmp = path.with_extension(format!("mlkx.tmp.{}", std::process::id()));
        if fs::write(&tmp, &full).is_ok() {
            let _ = fs::rename(&tmp, path);
        }
    }
    Ok((index, false))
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
    let mut files: Vec<(Option<SystemTime>, PathBuf)> = Vec::new();
    visit_dir(&root, &root, &mut visited, &mut |path| {
        let mtime = fs::metadata(path).ok().and_then(|m| m.modified().ok());
        files.push((mtime, path.to_path_buf()));
        Ok(true)
    })?;
    // Index oldest files first so recently edited files are inserted last and
    // win n-gram ties; equal mtimes break deterministically by path.
    files.sort_by(|(ma, pa), (mb, pb)| ma.cmp(mb).then_with(|| pa.cmp(pb)));
    for (_, path) in files {
        if !add_file(&mut index, &path, tokenizer)? {
            break;
        }
    }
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

    #[test]
    fn recently_modified_file_wins_ngram_ties_and_disk_cache_reuses_stamp() {
        let dir = temp_dir("recency-and-disk");
        let cache_dir = temp_dir("recency-and-disk-cache");

        // Write `z_old.txt` first, then sleep briefly or set an older mtime so
        // `a_new.txt` is strictly newer despite sorting earlier alphabetically.
        let old_path = dir.join("z_old.txt");
        let new_path = dir.join("a_new.txt");
        fs::write(&old_path, "abcd").expect("write old");
        std::thread::sleep(std::time::Duration::from_millis(20));
        fs::write(&new_path, "abef").expect("write new");

        let root = canonical_dir(&dir).expect("canonical");
        let stamp = dir_stamp(&root).expect("stamp");
        let (idx1, from_disk1) = load_or_build_cached(
            &root,
            "model-a",
            stamp,
            &tokenizer(),
            Some(&cache_dir),
            false,
        )
        .expect("build and save");
        assert!(!from_disk1, "first load must build from workspace");
        let idx1 = Arc::new(idx1);
        // `a_new.txt` (`abef` = [0,1,4,5]) is newer than `z_old.txt` (`abcd` =
        // [0,1,2,3]), so [0, 1] proposes [4, 5].
        assert_eq!(propose(&idx1, &[0, 1]), vec![4, 5]);

        let (idx2, from_disk2) = load_or_build_cached(
            &root,
            "model-a",
            stamp,
            &tokenizer(),
            Some(&cache_dir),
            false,
        )
        .expect("load from disk");
        assert!(from_disk2, "second load with matching stamp must hit disk");
        assert_eq!(propose(&Arc::new(idx2), &[0, 1]), vec![4, 5]);

        // Modifying a file changes the stamp and forces a fresh rebuild.
        std::thread::sleep(std::time::Duration::from_millis(20));
        fs::write(&old_path, "abcc").expect("touch old");
        let stamp2 = dir_stamp(&root).expect("stamp2");
        let (idx3, from_disk3) = load_or_build_cached(
            &root,
            "model-a",
            stamp2,
            &tokenizer(),
            Some(&cache_dir),
            false,
        )
        .expect("rebuild after edit");
        assert!(!from_disk3, "modified file must invalidate disk cache");
        assert_eq!(propose(&Arc::new(idx3), &[0, 1]), vec![2, 2]);

        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&cache_dir);
    }
}
