//! Bounded in-memory store for stateful response history and lookup.

use std::collections::{HashMap, VecDeque};
use std::hash::{BuildHasher, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

use mantle_app::template::Message;
use mantle_engine::multimodal::MediaInput;

/// One stored response turn and the canonical conversation history through it.
#[derive(Clone, Debug)]
pub(crate) struct ResponseRecord {
    pub id: String,
    #[allow(dead_code)]
    pub previous_response_id: Option<String>,
    #[allow(dead_code)]
    pub created_at: i64,
    #[allow(dead_code)]
    pub model: String,
    pub messages: Vec<Arc<Message>>,
    pub media: Arc<MediaInput>,
    pub response: serde_json::Value,
}

#[derive(Default)]
struct Inner {
    entries: HashMap<String, Arc<ResponseRecord>>,
    order: VecDeque<String>,
}

/// Bounded in-memory response store with FIFO eviction and lock-free ID
/// generation (`resp_<16 lowercase hex>`).
pub(crate) struct ResponseStore {
    capacity: usize,
    nonce: u64,
    seq: AtomicU64,
    inner: RwLock<Inner>,
}

impl ResponseStore {
    pub(crate) fn new(capacity: usize) -> Self {
        let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
        hasher.write_u128(
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or_default(),
        );
        hasher.write_u32(std::process::id());
        Self {
            capacity,
            nonce: hasher.finish(),
            seq: AtomicU64::new(1),
            inner: RwLock::new(Inner::default()),
        }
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

    /// Inserts or updates a record, evicting the oldest entry when full.
    /// Does nothing when capacity is `0`.
    pub(crate) fn insert(&self, record: ResponseRecord) {
        if self.capacity == 0 {
            return;
        }
        let mut guard = self.inner.write().expect("response store lock poisoned");
        let id = record.id.clone();
        if guard.entries.contains_key(&id) {
            guard.order.retain(|existing| existing != &id);
        } else {
            while guard.entries.len() >= self.capacity {
                let Some(oldest) = guard.order.pop_front() else {
                    break;
                };
                guard.entries.remove(&oldest);
            }
        }
        guard.order.push_back(id.clone());
        guard.entries.insert(id, Arc::new(record));
    }

    pub(crate) fn get(&self, id: &str) -> Option<Arc<ResponseRecord>> {
        let guard = self.inner.read().ok()?;
        guard.entries.get(id).cloned()
    }

    /// Removes a record by ID, returning `true` when it existed.
    pub(crate) fn delete(&self, id: &str) -> bool {
        let Ok(mut guard) = self.inner.write() else {
            return false;
        };
        if guard.entries.remove(id).is_some() {
            guard.order.retain(|existing| existing != id);
            true
        } else {
            false
        }
    }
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
        ResponseRecord {
            id: id.to_string(),
            previous_response_id: None,
            created_at: 1_700_000_000,
            model: "test-model".to_string(),
            messages: Vec::new(),
            media: Arc::default(),
            response: serde_json::json!({"id": id}),
        }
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
}
