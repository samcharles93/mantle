//! Bounded response store for stateful response history and lookup, with
//! optional disk persistence and TTL expiration.

use std::collections::{HashMap, VecDeque};
use std::fs;
use std::hash::{BuildHasher, Hasher};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

use mantle_app::template::{Message, ToolCall, ToolCallFunction, Value};
use mantle_engine::multimodal::MediaInput;
use serde::{Deserialize, Serialize};

/// One stored response turn and the canonical conversation history through it.
#[derive(Clone, Debug)]
pub(crate) struct ResponseRecord {
    pub id: String,
    pub created_at_unix: u64,
    pub messages: Vec<Arc<Message>>,
    pub media: Arc<MediaInput>,
    pub response: serde_json::Value,
}

#[derive(Default, Serialize, Deserialize)]
struct PersistedToolCallFunction {
    #[serde(default)]
    name: String,
    #[serde(default)]
    arguments: Option<Value>,
}

#[derive(Serialize, Deserialize)]
struct PersistedToolCall {
    #[serde(default)]
    id: String,
    #[serde(default, rename = "type")]
    call_type: String,
    #[serde(default)]
    function: PersistedToolCallFunction,
}

#[derive(Serialize, Deserialize)]
struct PersistedMessage {
    #[serde(default)]
    role: String,
    #[serde(default)]
    content: Option<Value>,
    #[serde(default)]
    reasoning_content: Option<String>,
    #[serde(default)]
    tool_calls: Vec<PersistedToolCall>,
    #[serde(default)]
    name: String,
    #[serde(default)]
    tool_call_id: String,
}

#[derive(Serialize, Deserialize)]
struct PersistedRecord {
    id: String,
    created_at_unix: u64,
    messages: Vec<PersistedMessage>,
    response: serde_json::Value,
}

impl From<&Message> for PersistedMessage {
    fn from(msg: &Message) -> Self {
        Self {
            role: msg.role.clone(),
            content: msg.content.clone(),
            reasoning_content: msg.reasoning_content.clone(),
            tool_calls: msg
                .tool_calls
                .iter()
                .map(|tc| PersistedToolCall {
                    id: tc.id.clone(),
                    call_type: tc.call_type.clone(),
                    function: PersistedToolCallFunction {
                        name: tc.function.name.clone(),
                        arguments: tc.function.arguments.clone(),
                    },
                })
                .collect(),
            name: msg.name.clone(),
            tool_call_id: msg.tool_call_id.clone(),
        }
    }
}

impl From<PersistedMessage> for Message {
    fn from(msg: PersistedMessage) -> Self {
        Self {
            role: msg.role,
            content: msg.content,
            reasoning_content: msg.reasoning_content,
            tool_calls: msg
                .tool_calls
                .into_iter()
                .map(|tc| ToolCall {
                    id: tc.id,
                    call_type: tc.call_type,
                    function: ToolCallFunction {
                        name: tc.function.name,
                        arguments: tc.function.arguments,
                    },
                })
                .collect(),
            name: msg.name,
            tool_call_id: msg.tool_call_id,
        }
    }
}

#[derive(Default)]
struct Inner {
    entries: HashMap<String, Arc<ResponseRecord>>,
    order: VecDeque<String>,
}

/// Bounded response store with FIFO eviction, optional disk persistence
/// (`<id>.json`), optional TTL expiration, and lock-free ID generation
/// (`resp_<16 lowercase hex>`).
pub(crate) struct ResponseStore {
    capacity: usize,
    dir: Option<PathBuf>,
    ttl_secs: u64,
    nonce: u64,
    seq: AtomicU64,
    inner: RwLock<Inner>,
}

impl ResponseStore {
    #[cfg(test)]
    pub(crate) fn new(capacity: usize) -> Self {
        Self::with_persistence(capacity, None, 0).expect("in-memory response store")
    }

    pub(crate) fn with_persistence(
        capacity: usize,
        dir: Option<PathBuf>,
        ttl_secs: u64,
    ) -> Result<Self, String> {
        let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
        hasher.write_u128(
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or_default(),
        );
        hasher.write_u32(std::process::id());

        let mut inner = Inner::default();
        if let Some(ref store_dir) = dir {
            fs::create_dir_all(store_dir).map_err(|err| {
                format!(
                    "create response store directory {}: {err}",
                    store_dir.display()
                )
            })?;
            load_from_dir(store_dir, capacity, ttl_secs, now_unix_secs(), &mut inner)?;
        }

        Ok(Self {
            capacity,
            dir,
            ttl_secs,
            nonce: hasher.finish(),
            seq: AtomicU64::new(1),
            inner: RwLock::new(inner),
        })
    }

    /// Generates a unique `<prefix><16 lowercase hex>` identifier without an
    /// external UUID crate.
    pub(crate) fn next_prefixed_id(&self, prefix: &str) -> String {
        let n = self.seq.fetch_add(1, Ordering::Relaxed);
        // Mix the startup nonce with the monotonic counter so every ID is
        // unique within a process and distinct across restarts.
        let mixed = splitmix64(self.nonce ^ n.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        format!("{prefix}{mixed:016x}")
    }

    /// Generates a unique `resp_<16 lowercase hex>` identifier without an
    /// external UUID crate.
    pub(crate) fn next_id(&self) -> String {
        self.next_prefixed_id("resp_")
    }

    pub(crate) fn capacity(&self) -> usize {
        self.capacity
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.inner
            .read()
            .map(|guard| guard.entries.len())
            .unwrap_or(0)
    }

    fn is_expired_at(&self, created_at_unix: u64, now: u64) -> bool {
        self.ttl_secs > 0 && now.saturating_sub(created_at_unix) >= self.ttl_secs
    }

    fn purge_expired(&self, guard: &mut Inner, now: u64) {
        if self.ttl_secs == 0 {
            return;
        }
        let mut expired_ids = Vec::new();
        for id in &guard.order {
            if let Some(rec) = guard.entries.get(id)
                && self.is_expired_at(rec.created_at_unix, now)
            {
                expired_ids.push(id.clone());
            }
        }
        if expired_ids.is_empty() {
            return;
        }
        for id in &expired_ids {
            guard.entries.remove(id);
            remove_record_file(self.dir.as_deref(), id);
        }
        guard.order.retain(|id| guard.entries.contains_key(id));
    }

    /// Inserts or updates a record, evicting the oldest entry when full.
    /// Does nothing when capacity is `0`.
    pub(crate) fn insert(&self, record: ResponseRecord) {
        if self.capacity == 0 {
            return;
        }
        let now = now_unix_secs();
        let mut guard = self.inner.write().expect("response store lock poisoned");
        self.purge_expired(&mut guard, now);
        if self.is_expired_at(record.created_at_unix, now) {
            remove_record_file(self.dir.as_deref(), &record.id);
            return;
        }

        let id = record.id.clone();
        if guard.entries.contains_key(&id) {
            guard.order.retain(|existing| existing != &id);
        } else {
            while guard.entries.len() >= self.capacity {
                let Some(oldest) = guard.order.pop_front() else {
                    break;
                };
                guard.entries.remove(&oldest);
                remove_record_file(self.dir.as_deref(), &oldest);
            }
        }

        if let Some(ref dir) = self.dir {
            let seq = self.seq.fetch_add(1, Ordering::Relaxed);
            if let Err(err) = write_record_file(dir, &record, seq) {
                crate::style::notice(&format!(
                    "response store: failed to persist {}: {err}",
                    record.id
                ));
            }
        }
        guard.order.push_back(id.clone());
        guard.entries.insert(id, Arc::new(record));
    }

    pub(crate) fn get(&self, id: &str) -> Option<Arc<ResponseRecord>> {
        let now = now_unix_secs();
        {
            let guard = self.inner.read().ok()?;
            let rec = guard.entries.get(id)?;
            if !self.is_expired_at(rec.created_at_unix, now) {
                return Some(Arc::clone(rec));
            }
        }
        let mut guard = self.inner.write().ok()?;
        self.purge_expired(&mut guard, now);
        guard
            .entries
            .get(id)
            .filter(|rec| !self.is_expired_at(rec.created_at_unix, now))
            .cloned()
    }

    /// Removes a record by ID, returning `true` when it existed and was not expired.
    pub(crate) fn delete(&self, id: &str) -> bool {
        let now = now_unix_secs();
        let Ok(mut guard) = self.inner.write() else {
            return false;
        };
        self.purge_expired(&mut guard, now);
        if guard.entries.remove(id).is_some() {
            guard.order.retain(|existing| existing != id);
            remove_record_file(self.dir.as_deref(), id);
            true
        } else {
            false
        }
    }
}

pub(crate) fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn is_safe_record_id(id: &str) -> bool {
    !id.is_empty() && !id.contains('/') && !id.contains('\\') && !id.contains("..")
}

fn record_path(dir: &Path, id: &str) -> Option<PathBuf> {
    is_safe_record_id(id).then(|| dir.join(format!("{id}.json")))
}

fn remove_record_file(dir: Option<&Path>, id: &str) {
    if let Some(dir) = dir
        && let Some(path) = record_path(dir, id)
    {
        let _ = fs::remove_file(path);
    }
}

fn write_record_file(dir: &Path, record: &ResponseRecord, seq: u64) -> Result<(), String> {
    let Some(final_path) = record_path(dir, &record.id) else {
        return Err(format!("unsafe response id {:?}", record.id));
    };
    let persisted = PersistedRecord {
        id: record.id.clone(),
        created_at_unix: record.created_at_unix,
        messages: record.messages.iter().map(|m| m.as_ref().into()).collect(),
        response: record.response.clone(),
    };
    let bytes = serde_json::to_vec(&persisted).map_err(|err| err.to_string())?;
    let tmp_path = dir.join(format!(".{}.{}.{seq}.tmp", record.id, std::process::id()));
    fs::write(&tmp_path, &bytes).map_err(|err| err.to_string())?;
    if let Err(err) = fs::rename(&tmp_path, &final_path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err.to_string());
    }
    Ok(())
}

fn load_from_dir(
    dir: &Path,
    capacity: usize,
    ttl_secs: u64,
    now: u64,
    inner: &mut Inner,
) -> Result<(), String> {
    let read_dir = fs::read_dir(dir)
        .map_err(|err| format!("read response store directory {}: {err}", dir.display()))?;
    let mut loaded: Vec<(u64, String, ResponseRecord, PathBuf)> = Vec::new();
    for entry in read_dir {
        let Ok(entry) = entry else {
            continue;
        };
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let Ok(bytes) = fs::read(&path) else {
            continue;
        };
        let Ok(persisted) = serde_json::from_slice::<PersistedRecord>(&bytes) else {
            continue;
        };
        if !is_safe_record_id(&persisted.id) {
            continue;
        }
        if ttl_secs > 0 && now.saturating_sub(persisted.created_at_unix) >= ttl_secs {
            let _ = fs::remove_file(&path);
            continue;
        }
        let record = ResponseRecord {
            id: persisted.id.clone(),
            created_at_unix: persisted.created_at_unix,
            messages: persisted
                .messages
                .into_iter()
                .map(|m| Arc::new(Message::from(m)))
                .collect(),
            media: Arc::default(),
            response: persisted.response,
        };
        loaded.push((record.created_at_unix, record.id.clone(), record, path));
    }

    loaded.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let skip = loaded.len().saturating_sub(capacity);
    for (_, _, _, excess_path) in loaded.drain(..skip) {
        let _ = fs::remove_file(excess_path);
    }
    for (_, id, record, _) in loaded {
        inner.order.push_back(id.clone());
        inner.entries.insert(id, Arc::new(record));
    }
    Ok(())
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(id: &str) -> ResponseRecord {
        record_at(id, now_unix_secs())
    }

    fn record_at(id: &str, created_at_unix: u64) -> ResponseRecord {
        ResponseRecord {
            id: id.to_string(),
            created_at_unix,
            messages: vec![Arc::new(Message {
                role: "user".to_string(),
                content: Some(Value::String(format!("msg for {id}"))),
                ..Message::default()
            })],
            media: Arc::default(),
            response: serde_json::json!({"id": id}),
        }
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "mantle-response-store-{tag}-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn generated_ids_have_expected_prefix_hex_and_uniqueness() {
        let store = ResponseStore::new(16);
        let a = store.next_id();
        let b = store.next_id();
        assert_ne!(a, b);
        for id in [&a, &b] {
            let hex = id.strip_prefix("resp_").expect("resp_ prefix");
            assert_eq!(hex.len(), 16, "{id}");
            assert!(
                hex.bytes()
                    .all(|ch| ch.is_ascii_digit() || (b'a'..=b'f').contains(&ch)),
                "{id}"
            );
        }
    }

    #[test]
    fn insert_get_delete_and_fifo_eviction() {
        let store = ResponseStore::new(2);
        assert_eq!(store.capacity(), 2);
        store.insert(record("resp_1"));
        store.insert(record("resp_2"));
        assert_eq!(store.len(), 2);
        assert_eq!(store.get("resp_1").unwrap().id, "resp_1");

        // Inserting a third evicts the oldest entry.
        store.insert(record("resp_3"));
        assert_eq!(store.len(), 2);
        assert!(store.get("resp_1").is_none());
        assert!(store.get("resp_2").is_some());
        assert!(store.get("resp_3").is_some());

        assert!(store.delete("resp_2"));
        assert!(!store.delete("resp_2"));
        assert_eq!(store.len(), 1);
    }

    #[test]
    fn zero_capacity_never_persists() {
        let store = ResponseStore::new(0);
        store.insert(record("resp_1"));
        assert_eq!(store.len(), 0);
        assert!(store.get("resp_1").is_none());
    }

    #[test]
    fn disk_persistence_reloads_ordered_up_to_capacity_and_cleans_evicted_and_deleted() {
        let dir = temp_dir("persist");
        {
            let store = ResponseStore::with_persistence(3, Some(dir.clone()), 0).expect("open");
            store.insert(record_at("resp_a", 100));
            store.insert(record_at("resp_b", 200));
            store.insert(record_at("resp_c", 300));
            // Inserting a 4th evicts resp_a both in memory and on disk.
            store.insert(record_at("resp_d", 400));
            assert!(!dir.join("resp_a.json").exists());
            assert!(dir.join("resp_b.json").exists());
            assert!(dir.join("resp_c.json").exists());
            assert!(dir.join("resp_d.json").exists());
            assert!(store.delete("resp_c"));
            assert!(!dir.join("resp_c.json").exists());
        }

        // Reload with smaller capacity (1) keeps only the newest record (resp_d).
        let reloaded = ResponseStore::with_persistence(1, Some(dir.clone()), 0).expect("reload");
        assert_eq!(reloaded.len(), 1);
        assert!(reloaded.get("resp_b").is_none());
        assert!(!dir.join("resp_b.json").exists());
        let d = reloaded.get("resp_d").expect("resp_d reloaded");
        assert_eq!(d.created_at_unix, 400);
        assert_eq!(d.messages.len(), 1);
        assert_eq!(d.messages[0].role, "user");
        assert_eq!(d.response, serde_json::json!({"id": "resp_d"}));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ttl_expires_on_reload_get_and_delete() {
        let dir = temp_dir("ttl");
        let now = now_unix_secs();
        {
            // Write directly with no TTL first so an already-old record lands on disk.
            let seed = ResponseStore::with_persistence(4, Some(dir.clone()), 0).expect("seed");
            seed.insert(record_at("resp_old", now.saturating_sub(100)));
            seed.insert(record_at("resp_fresh", now));
        }

        // Reload with 30s TTL deletes resp_old.json and keeps resp_fresh.
        let store = ResponseStore::with_persistence(4, Some(dir.clone()), 30).expect("ttl open");
        assert_eq!(store.len(), 1);
        assert!(!dir.join("resp_old.json").exists());
        assert!(store.get("resp_fresh").is_some());

        // An entry that becomes stale in memory is purged on get/delete and unlinked.
        {
            let mut guard = store.inner.write().unwrap();
            guard.entries.insert(
                "resp_stale".to_string(),
                Arc::new(record_at("resp_stale", now.saturating_sub(60))),
            );
            guard.order.push_back("resp_stale".to_string());
        }
        fs::write(dir.join("resp_stale.json"), b"{}").expect("write stub");
        assert!(store.get("resp_stale").is_none());
        assert!(!dir.join("resp_stale.json").exists());
        assert!(!store.delete("resp_stale"));

        let _ = fs::remove_dir_all(&dir);
    }
}
