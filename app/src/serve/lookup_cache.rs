//! Per-repo prompt-lookup index LRU cache with allowlist validation and
//! directory freshness tracking.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use axum::http::StatusCode;
use mantle_engine::lookup::LookupIndex;
use mantle_tokenizer::Tokenizer;

use crate::lookup_index::{self, DirStamp};

use super::error::ApiError;

struct CacheEntry {
    index: Arc<LookupIndex>,
    stamp: DirStamp,
    last_used: u64,
}

#[derive(Default)]
struct CacheInner {
    entries: HashMap<(PathBuf, String), CacheEntry>,
    seq: u64,
}

/// Bounded LRU cache of [`LookupIndex`] instances keyed by `(canonical_root, model_id)`.
pub(crate) struct LookupIndexCache {
    max_repos: usize,
    allowed_roots: Vec<PathBuf>,
    disk_cache_dir: Option<PathBuf>,
    inner: Mutex<CacheInner>,
}

impl LookupIndexCache {
    pub(crate) fn new(max_repos: usize, allowed_roots: Vec<PathBuf>) -> Self {
        let mut canonical_allowed = Vec::new();
        for root in allowed_roots {
            if let Ok(canonical) = root.canonicalize()
                && canonical.is_dir()
                && !canonical_allowed.contains(&canonical)
            {
                canonical_allowed.push(canonical);
            }
        }
        Self {
            max_repos,
            allowed_roots: canonical_allowed,
            disk_cache_dir: None,
            inner: Mutex::new(CacheInner::default()),
        }
    }

    pub(crate) fn with_disk_cache(mut self, dir: Option<PathBuf>) -> Self {
        self.disk_cache_dir = dir;
        self
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.inner
            .lock()
            .map(|guard| guard.entries.len())
            .unwrap_or(0)
    }

    /// Resolves `raw_path` to a canonical directory inside an allowed root.
    pub(crate) fn validate_root(&self, raw_path: &str) -> Result<PathBuf, ApiError> {
        let trimmed = raw_path.trim();
        if trimmed.is_empty() {
            return Err(ApiError::invalid_request(
                "invalid_lookup_root",
                "lookup root path must not be empty",
            ));
        }
        let canonical = Path::new(trimmed).canonicalize().map_err(|err| {
            ApiError::invalid_request(
                "invalid_lookup_root",
                format!("lookup root not found ({trimmed}): {err}"),
            )
        })?;
        if !canonical.is_dir() {
            return Err(ApiError::invalid_request(
                "invalid_lookup_root",
                format!("lookup root is not a directory: {trimmed}"),
            ));
        }
        if !self
            .allowed_roots
            .iter()
            .any(|allowed| canonical.starts_with(allowed))
        {
            return Err(ApiError {
                status: StatusCode::FORBIDDEN,
                error_type: "invalid_request_error",
                code: "lookup_root_forbidden",
                message: format!(
                    "lookup root {} is outside allowed directories",
                    canonical.display()
                ),
                retry_after: None,
            });
        }
        Ok(canonical)
    }

    /// Returns a cached [`LookupIndex`] if its directory stamp matches, or
    /// rebuilds and caches it. Returns `(index, rebuilt)`.
    pub(crate) fn get_or_build(
        &self,
        canonical_root: &Path,
        model_id: &str,
        tokenizer: &Tokenizer,
        force_refresh: bool,
    ) -> Result<(Arc<LookupIndex>, bool), ApiError> {
        let stamp = lookup_index::dir_stamp(canonical_root)
            .map_err(|err| ApiError::invalid_request("invalid_lookup_root", err))?;
        let key = (canonical_root.to_path_buf(), model_id.to_string());

        if !force_refresh && self.max_repos > 0 {
            let mut guard = self.inner.lock().expect("lookup cache lock poisoned");
            guard.seq = guard.seq.wrapping_add(1);
            let seq = guard.seq;
            if let Some(entry) = guard.entries.get_mut(&key)
                && entry.stamp == stamp
            {
                entry.last_used = seq;
                return Ok((Arc::clone(&entry.index), false));
            }
        }

        let (built, from_disk) = lookup_index::load_or_build_cached(
            canonical_root,
            model_id,
            stamp,
            tokenizer,
            self.disk_cache_dir.as_deref(),
            force_refresh,
        )
        .map_err(ApiError::internal)?;
        let index = Arc::new(built);
        let rebuilt = !from_disk;
        if self.max_repos == 0 {
            return Ok((index, rebuilt));
        }

        let mut guard = self.inner.lock().expect("lookup cache lock poisoned");
        guard.seq = guard.seq.wrapping_add(1);
        let seq = guard.seq;
        guard.entries.insert(
            key,
            CacheEntry {
                index: Arc::clone(&index),
                stamp,
                last_used: seq,
            },
        );
        while guard.entries.len() > self.max_repos {
            let lru_key = guard
                .entries
                .iter()
                .min_by(|(ka, va), (kb, vb)| {
                    va.last_used.cmp(&vb.last_used).then_with(|| ka.cmp(kb))
                })
                .map(|(k, _)| k.clone());
            let Some(evict) = lru_key else {
                break;
            };
            guard.entries.remove(&evict);
        }
        Ok((index, rebuilt))
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::time::Duration;

    use super::*;

    fn tokenizer_a() -> Tokenizer {
        let json = br#"{"version":"1.0","model":{"type":"BPE","vocab":{"a":0,"b":1,"c":2,"d":3},"merges":[]}}"#;
        Tokenizer::from_slices(json, b"").expect("tokenizer")
    }

    fn tokenizer_b() -> Tokenizer {
        let json = br#"{"version":"1.0","model":{"type":"BPE","vocab":{"d":0,"c":1,"b":2,"a":3},"merges":[]}}"#;
        Tokenizer::from_slices(json, b"").expect("tokenizer")
    }

    fn temp_root(tag: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("mantle-lookup-cache-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        dir
    }

    #[test]
    fn allowlist_and_symlink_escape_rejection() {
        let base = temp_root("allowlist");
        let allowed = base.join("allowed");
        let repo = allowed.join("repo");
        let outside = base.join("outside");
        fs::create_dir_all(&repo).expect("repo");
        fs::create_dir_all(&outside).expect("outside");
        let plain_file = allowed.join("file.txt");
        fs::write(&plain_file, "abc").expect("file");

        #[cfg(unix)]
        std::os::unix::fs::symlink(&outside, allowed.join("escape")).expect("symlink");

        let cache = LookupIndexCache::new(4, vec![allowed.clone()]);
        assert!(cache.validate_root("").is_err());
        assert_eq!(
            cache.validate_root(repo.to_str().unwrap()).unwrap(),
            repo.canonicalize().unwrap()
        );
        assert_eq!(
            cache
                .validate_root(plain_file.to_str().unwrap())
                .unwrap_err()
                .status,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            cache
                .validate_root(outside.to_str().unwrap())
                .unwrap_err()
                .status,
            StatusCode::FORBIDDEN
        );
        #[cfg(unix)]
        assert_eq!(
            cache
                .validate_root(allowed.join("escape").to_str().unwrap())
                .unwrap_err()
                .status,
            StatusCode::FORBIDDEN
        );

        let empty_cache = LookupIndexCache::new(4, Vec::new());
        assert_eq!(
            empty_cache
                .validate_root(repo.to_str().unwrap())
                .unwrap_err()
                .status,
            StatusCode::FORBIDDEN
        );

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn lru_eviction_freshness_rebuild_and_model_isolation() {
        let base = temp_root("lru");
        let r1 = base.join("r1");
        let r2 = base.join("r2");
        let r3 = base.join("r3");
        for (dir, content) in [(&r1, "abcd"), (&r2, "ab"), (&r3, "cd")] {
            fs::create_dir_all(dir).expect("mkdir");
            fs::write(dir.join("main.txt"), content).expect("write");
        }

        let cache = LookupIndexCache::new(2, vec![base.clone()]);
        let tok_a = tokenizer_a();
        let tok_b = tokenizer_b();

        let (idx1, rebuilt1) = cache
            .get_or_build(&r1.canonicalize().unwrap(), "model-a", &tok_a, false)
            .unwrap();
        assert!(rebuilt1);
        let (idx1_hit, rebuilt1_hit) = cache
            .get_or_build(&r1.canonicalize().unwrap(), "model-a", &tok_a, false)
            .unwrap();
        assert!(!rebuilt1_hit);
        assert!(Arc::ptr_eq(&idx1, &idx1_hit));

        // Insert r2; touch r1 so r2 becomes LRU; insert r3 -> evicts r2.
        let (_, rebuilt2) = cache
            .get_or_build(&r2.canonicalize().unwrap(), "model-a", &tok_a, false)
            .unwrap();
        assert!(rebuilt2);
        let _ = cache
            .get_or_build(&r1.canonicalize().unwrap(), "model-a", &tok_a, false)
            .unwrap();
        let _ = cache
            .get_or_build(&r3.canonicalize().unwrap(), "model-a", &tok_a, false)
            .unwrap();
        assert_eq!(cache.len(), 2);

        // r2 was evicted, so requesting r2 again rebuilds.
        let (_, rebuilt2_again) = cache
            .get_or_build(&r2.canonicalize().unwrap(), "model-a", &tok_a, false)
            .unwrap();
        assert!(rebuilt2_again);

        // Modifying a file in r2 invalidates the stamp and triggers a rebuild.
        std::thread::sleep(Duration::from_millis(20));
        fs::write(r2.join("extra.txt"), "abcd").expect("write extra");
        let (idx2_updated, rebuilt_after_edit) = cache
            .get_or_build(&r2.canonicalize().unwrap(), "model-a", &tok_a, false)
            .unwrap();
        assert!(rebuilt_after_edit);
        assert_eq!(idx2_updated.tokens_len(), 6);

        // Same repo with a different model_id is isolated in the cache.
        let (idx2_model_b, rebuilt_b) = cache
            .get_or_build(&r2.canonicalize().unwrap(), "model-b", &tok_b, false)
            .unwrap();
        assert!(rebuilt_b);
        assert!(!Arc::ptr_eq(&idx2_updated, &idx2_model_b));

        let _ = fs::remove_dir_all(&base);
    }
}
