//! In-flight background response registry and disconnect-resilient SSE log for
//! `POST /v1/responses` (`background: true`) and `POST /v1/responses/{id}/cancel`.

use std::collections::{HashMap, VecDeque};
use std::convert::Infallible;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};

use axum::response::sse::Event;
use futures_core::Stream;
use tokio::sync::{Notify, mpsc as tokio_mpsc};

use super::store::{ResponseRecord, ResponseStore};

/// Encoded SSE event frame stored in a [`StreamLog`].
#[derive(Clone, Debug)]
struct SequencedFrame {
    seq: u64,
    event: String,
    data: String,
}

#[derive(Default)]
struct StreamLogInner {
    frames: Vec<SequencedFrame>,
    closed: bool,
}

/// Replayable, disconnect-resilient SSE event log for a `background: true,
/// stream: true` response.
pub(crate) struct StreamLog {
    inner: Mutex<StreamLogInner>,
    notify: Notify,
}

impl StreamLog {
    pub(crate) fn new() -> Self {
        Self {
            inner: Mutex::new(StreamLogInner::default()),
            notify: Notify::new(),
        }
    }

    /// Appends one SSE event with a monotonic `sequence_number` and wakes all
    /// live readers.
    pub(crate) fn push(&self, event: &str, mut payload: serde_json::Value) {
        let mut guard = self.inner.lock().expect("stream log lock poisoned");
        if guard.closed {
            return;
        }
        let seq = guard.frames.len() as u64;
        if let Some(obj) = payload.as_object_mut() {
            obj.insert("sequence_number".to_string(), serde_json::json!(seq));
        }
        guard.frames.push(SequencedFrame {
            seq,
            event: event.to_string(),
            data: payload.to_string(),
        });
        drop(guard);
        self.notify.notify_waiters();
    }

    /// Marks the stream complete and wakes all live readers so they observe EOF.
    pub(crate) fn close(&self) {
        let mut guard = self.inner.lock().expect("stream log lock poisoned");
        guard.closed = true;
        drop(guard);
        self.notify.notify_waiters();
    }

    /// Returns an SSE [`Stream`] replaying frames after `starting_after` (or
    /// from sequence `0` when `None`) and tailing live frames until closed.
    /// Dropping the returned stream detaches only this reader; the background
    /// job continues unaffected.
    pub(crate) fn tail(self: Arc<Self>, starting_after: Option<u64>) -> BackgroundSseStream {
        let (tx, rx) = tokio_mpsc::channel(64);
        tokio::spawn(async move {
            let mut cursor = starting_after.map_or(0usize, |n| {
                usize::try_from(n.saturating_add(1)).unwrap_or(usize::MAX)
            });
            loop {
                let notified = self.notify.notified();
                tokio::pin!(notified);
                // Register interest before checking the buffer so no push/close
                // between unlock and await can be missed.
                notified.as_mut().enable();

                let (batch, closed) = {
                    let guard = self.inner.lock().expect("stream log lock poisoned");
                    let start = cursor.min(guard.frames.len());
                    let batch = guard.frames[start..].to_vec();
                    cursor = guard.frames.len();
                    (batch, guard.closed)
                };

                for frame in batch {
                    let ev = Event::default()
                        .id(frame.seq.to_string())
                        .event(frame.event)
                        .data(frame.data);
                    if tx.send(ev).await.is_err() {
                        return;
                    }
                }
                if closed {
                    return;
                }
                notified.await;
            }
        });
        BackgroundSseStream { rx }
    }
}

/// Reader stream tailing a [`StreamLog`] without owning the generation job.
pub(crate) struct BackgroundSseStream {
    rx: tokio_mpsc::Receiver<Event>,
}

impl Stream for BackgroundSseStream {
    type Item = Result<Event, Infallible>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.rx.poll_recv(cx).map(|opt| opt.map(Ok))
    }
}

/// Outcome of requesting cancellation on an active [`BackgroundJob`].
pub(crate) enum CancelResult {
    /// Job was active and is now cancelled; contains the `"cancelled"` response JSON.
    Cancelled(serde_json::Value),
    /// Job had already reached a terminal state; contains that terminal response JSON.
    AlreadyFinished(serde_json::Value),
    /// Job was deleted before cancellation ran.
    Deleted,
}

enum JobState {
    Active {
        cancel_requested: bool,
        deleted: bool,
    },
    Finished(serde_json::Value),
}

/// Tracks one in-flight background `/v1/responses` job until it persists its
/// terminal record into [`ResponseStore`].
pub(crate) struct BackgroundJob {
    pub id: String,
    pub created_at: i64,
    pub model: String,
    pub previous_response_id: Option<String>,
    started: Arc<AtomicBool>,
    cancel: Arc<AtomicBool>,
    cancel_notify: Notify,
    stream_log: Option<Arc<StreamLog>>,
    state: Mutex<JobState>,
}

impl BackgroundJob {
    pub(crate) fn new(
        id: String,
        created_at: i64,
        model: String,
        previous_response_id: Option<String>,
        started: Arc<AtomicBool>,
        cancel: Arc<AtomicBool>,
        stream_log: Option<Arc<StreamLog>>,
    ) -> Self {
        Self {
            id,
            created_at,
            model,
            previous_response_id,
            started,
            cancel,
            cancel_notify: Notify::new(),
            stream_log,
            state: Mutex::new(JobState::Active {
                cancel_requested: false,
                deleted: false,
            }),
        }
    }

    /// Returns the current status string (`queued`, `in_progress`, `cancelled`,
    /// or the terminal status).
    pub(crate) fn status(&self) -> String {
        let guard = self.state.lock().expect("background job lock poisoned");
        match &*guard {
            JobState::Active {
                cancel_requested: true,
                ..
            } => "cancelled".to_string(),
            JobState::Active {
                cancel_requested: false,
                ..
            } => {
                if self.started.load(Ordering::Acquire) {
                    "in_progress".to_string()
                } else {
                    "queued".to_string()
                }
            }
            JobState::Finished(val) => val
                .get("status")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("completed")
                .to_string(),
        }
    }

    /// Returns a JSON snapshot of this job's current response object.
    pub(crate) fn snapshot_json(
        &self,
        make_pending: impl FnOnce(&str) -> serde_json::Value,
    ) -> serde_json::Value {
        let guard = self.state.lock().expect("background job lock poisoned");
        match &*guard {
            JobState::Finished(val) => val.clone(),
            JobState::Active {
                cancel_requested, ..
            } => {
                let status = if *cancel_requested {
                    "cancelled"
                } else if self.started.load(Ordering::Acquire) {
                    "in_progress"
                } else {
                    "queued"
                };
                make_pending(status)
            }
        }
    }

    /// Signals cancellation if the job is still active.
    pub(crate) fn request_cancel(
        &self,
        make_cancelled: impl FnOnce() -> serde_json::Value,
    ) -> CancelResult {
        let mut guard = self.state.lock().expect("background job lock poisoned");
        match &mut *guard {
            JobState::Active {
                cancel_requested,
                deleted,
            } => {
                if *deleted {
                    return CancelResult::Deleted;
                }
                *cancel_requested = true;
                self.cancel.store(true, Ordering::Release);
                let payload = make_cancelled();
                drop(guard);
                self.cancel_notify.notify_waiters();
                CancelResult::Cancelled(payload)
            }
            JobState::Finished(val) => CancelResult::AlreadyFinished(val.clone()),
        }
    }

    /// Resolves once cancellation or deletion has been requested on this job.
    pub(crate) async fn cancelled(&self) {
        loop {
            let notified = self.cancel_notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            {
                let guard = self.state.lock().expect("background job lock poisoned");
                match &*guard {
                    JobState::Active {
                        cancel_requested: true,
                        ..
                    }
                    | JobState::Active { deleted: true, .. }
                    | JobState::Finished(_) => return,
                    JobState::Active { .. } => {}
                }
            }
            notified.await;
        }
    }

    pub(crate) fn stream_log(&self) -> Option<Arc<StreamLog>> {
        self.stream_log.as_ref().map(Arc::clone)
    }

    pub(crate) fn is_started(&self) -> bool {
        self.started.load(Ordering::Acquire)
    }
}

#[derive(Default)]
struct StreamLogCache {
    entries: HashMap<String, Arc<StreamLog>>,
    order: VecDeque<String>,
}

/// Registry of active background responses and bounded replayable stream logs.
///
/// Lock order is strictly `active` -> never nested with `job.state`;
/// `job.state` -> `ResponseStore` so readers never observe a 404 window during
/// completion and `DELETE` never races a terminal write.
pub(crate) struct BackgroundRegistry {
    active: Mutex<HashMap<String, Arc<BackgroundJob>>>,
    stream_logs: Mutex<StreamLogCache>,
    stream_log_capacity: usize,
}

impl BackgroundRegistry {
    pub(crate) fn new(stream_log_capacity: usize) -> Self {
        Self {
            active: Mutex::new(HashMap::new()),
            stream_logs: Mutex::new(StreamLogCache::default()),
            stream_log_capacity,
        }
    }

    /// Registers a newly submitted background job before its driver task starts.
    pub(crate) fn register(&self, job: Arc<BackgroundJob>) {
        if let Some(log) = job.stream_log()
            && self.stream_log_capacity > 0
        {
            let mut logs = self.stream_logs.lock().expect("stream log cache poisoned");
            while logs.entries.len() >= self.stream_log_capacity {
                let Some(oldest) = logs.order.pop_front() else {
                    break;
                };
                logs.entries.remove(&oldest);
            }
            logs.order.push_back(job.id.clone());
            logs.entries.insert(job.id.clone(), log);
        }
        let mut active = self.active.lock().expect("background registry poisoned");
        active.insert(job.id.clone(), job);
    }

    pub(crate) fn get_active(&self, id: &str) -> Option<Arc<BackgroundJob>> {
        let active = self.active.lock().expect("background registry poisoned");
        active.get(id).cloned()
    }

    pub(crate) fn get_stream_log(&self, id: &str) -> Option<Arc<StreamLog>> {
        if let Some(job) = self.get_active(id)
            && let Some(log) = job.stream_log()
        {
            return Some(log);
        }
        let logs = self.stream_logs.lock().expect("stream log cache poisoned");
        logs.entries.get(id).cloned()
    }

    /// Atomically persists the terminal response record into `store` and
    /// removes the job from the active map. Returns the terminal SSE event name
    /// and response payload if the job was not deleted.
    pub(crate) fn finish(
        &self,
        job: &BackgroundJob,
        store: &ResponseStore,
        build_record: impl FnOnce(bool) -> ResponseRecord,
    ) -> Option<serde_json::Value> {
        let payload = {
            let mut guard = job.state.lock().expect("background job lock poisoned");
            match &*guard {
                JobState::Active {
                    cancel_requested,
                    deleted,
                } => {
                    if *deleted {
                        None
                    } else {
                        let record = build_record(*cancel_requested);
                        let response = record.response.clone();
                        *guard = JobState::Finished(response.clone());
                        store.insert(record);
                        Some(response)
                    }
                }
                JobState::Finished(_) => None,
            }
        };
        let mut active = self.active.lock().expect("background registry poisoned");
        active.remove(&job.id);
        payload
    }

    /// Cancels and deletes an active background job (or cleans up its stream
    /// log). Returns `true` if the job was active and deleted before finishing.
    pub(crate) fn delete(&self, id: &str, store: &ResponseStore) -> bool {
        let maybe_job = {
            let active = self.active.lock().expect("background registry poisoned");
            active.get(id).cloned()
        };
        self.remove_stream_log(id);
        let Some(job) = maybe_job else {
            return store.delete(id);
        };
        let deleted_active = {
            let mut guard = job.state.lock().expect("background job lock poisoned");
            match &mut *guard {
                JobState::Active {
                    cancel_requested,
                    deleted,
                } => {
                    if *deleted {
                        false
                    } else {
                        *deleted = true;
                        *cancel_requested = true;
                        job.cancel.store(true, Ordering::Release);
                        true
                    }
                }
                JobState::Finished(_) => false,
            }
        };
        if deleted_active {
            job.cancel_notify.notify_waiters();
            if let Some(log) = job.stream_log() {
                log.close();
            }
            let mut active = self.active.lock().expect("background registry poisoned");
            active.remove(id);
            true
        } else {
            let mut active = self.active.lock().expect("background registry poisoned");
            active.remove(id);
            drop(active);
            store.delete(id)
        }
    }

    fn remove_stream_log(&self, id: &str) {
        let mut logs = self.stream_logs.lock().expect("stream log cache poisoned");
        if logs.entries.remove(id).is_some() {
            logs.order.retain(|existing| existing != id);
        }
    }

    /// Signals cancellation to every active background job during shutdown so
    /// worker threads exit cleanly.
    pub(crate) fn cancel_all(&self) {
        let jobs: Vec<Arc<BackgroundJob>> = {
            let active = self.active.lock().expect("background registry poisoned");
            active.values().cloned().collect()
        };
        for job in jobs {
            job.cancel.store(true, Ordering::Release);
            {
                let mut guard = job.state.lock().expect("background job lock poisoned");
                if let JobState::Active {
                    cancel_requested, ..
                } = &mut *guard
                {
                    *cancel_requested = true;
                }
            }
            job.cancel_notify.notify_waiters();
            if let Some(log) = job.stream_log() {
                log.close();
            }
        }
    }
}
