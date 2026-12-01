//! Opt-in capture of the activation rows a weight tensor consumes.
//!
//! `mantle probe` scores a candidate quantisation by the error it injects into
//! the tensor's *output*, which is the criterion GSQ optimises with its
//! layer-wise reconstruction loss, rather than by the error in its weights.
//! That needs the input rows the matvec actually saw, so this module records
//! them while an ordinary forward runs and changes nothing else.
//!
//! The recorder is thread-local because [`crate::forward::matvec`] is a free
//! function reached from about thirty call sites, and threading a capture
//! parameter through all of them would touch every model path for a diagnostic.
//! Being thread-local is also what makes two sessions on two threads safe: a
//! probe is single-threaded by construction, and one thread can never close
//! another's capture.
//!
//! Capture is opt-in and explicit: nothing is recorded unless a [`Session`] is
//! alive.

use std::cell::RefCell;
use std::collections::HashMap;

thread_local! {
    /// The recorder for this thread. `None` outside a session.
    static RECORDER: RefCell<Option<Recorder>> = const { RefCell::new(None) };
}

/// Rows recorded per tensor before further rows are dropped.
struct Recorder {
    slot: HashMap<String, usize>,
    cols: Vec<usize>,
    /// `[rows * cols]` activations, in capture order, per tensor.
    rows: Vec<Vec<f32>>,
    capacity: usize,
}

impl Recorder {
    fn new(names: &[String], capacity: usize) -> Self {
        let slot = names
            .iter()
            .enumerate()
            .map(|(index, name)| (name.clone(), index))
            .collect();
        Self {
            slot,
            cols: vec![0; names.len()],
            rows: vec![Vec::new(); names.len()],
            capacity,
        }
    }

    fn record(&mut self, name: &str, x: &[f32]) {
        let Some(&index) = self.slot.get(name) else {
            return;
        };
        let cols = self.cols[index];
        if cols != 0 && cols != x.len() {
            // One tensor reached with two widths is a loader bug, not noise.
            return;
        }
        if self.rows[index].len() >= self.capacity * x.len() {
            return;
        }
        self.cols[index] = x.len();
        self.rows[index].extend_from_slice(x);
    }
}

/// An open capture. Dropping it without [`Session::finish`] discards the rows.
pub struct Session {
    active: bool,
}

impl Session {
    /// Closes the capture and returns what was recorded.
    pub fn finish(mut self) -> Captured {
        self.active = false;
        let recorder = RECORDER.with(|cell| cell.borrow_mut().take());
        let Some(recorder) = recorder else {
            return Captured::default();
        };
        let tensors = recorder
            .slot
            .iter()
            .map(|(name, &index)| {
                let cols = recorder.cols[index];
                let rows = recorder.rows[index].len().checked_div(cols).unwrap_or(0);
                (
                    name.clone(),
                    CapturedTensor {
                        cols,
                        rows,
                        values: recorder.rows[index].clone(),
                    },
                )
            })
            .filter(|(_, tensor)| tensor.rows > 0)
            .collect();
        Captured { tensors }
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        if self.active {
            RECORDER.with(|cell| cell.borrow_mut().take());
        }
    }
}

/// Starts recording `names`, keeping at most `rows` activations per tensor.
///
/// # Panics
/// A capture is per-thread state, so opening one while another is still live on
/// the same thread would silently redirect the rows. That is a programming
/// error, not a recoverable condition, and it panics with the reason.
pub fn begin(names: &[String], rows: usize) -> Session {
    RECORDER.with(|cell| {
        assert!(
            cell.borrow().is_none(),
            "an activation capture is already open on this thread"
        );
        *cell.borrow_mut() = Some(Recorder::new(names, rows.max(1)));
    });
    Session { active: true }
}

/// Records the activation `x` for the tensor called `name`.
///
/// Called from the matvec paths. A no-op unless a session is open.
pub(crate) fn record(name: &str, x: &[f32]) {
    // `try_with` covers the thread-teardown case, where the TLS value is gone.
    let _ = RECORDER.try_with(|cell| {
        if let Some(recorder) = cell.borrow_mut().as_mut() {
            recorder.record(name, x);
        }
    });
}

/// Records one activation row for every tensor in a matvec group.
pub(crate) fn record_group(weights: &[&crate::runtime::Weight], x: &[f32]) {
    for weight in weights {
        record(weight.name(), x);
    }
}

/// One tensor's captured activations.
#[derive(Clone, Debug, Default)]
pub struct CapturedTensor {
    /// Activation width.
    pub cols: usize,
    /// Rows captured, at most the session's limit.
    pub rows: usize,
    /// `[rows * cols]` activations in capture order.
    pub values: Vec<f32>,
}

/// Everything a finished session recorded.
#[derive(Clone, Debug, Default)]
pub struct Captured {
    tensors: HashMap<String, CapturedTensor>,
}

impl Captured {
    /// The activations captured for `name`, if any.
    pub fn get(&self, name: &str) -> Option<&CapturedTensor> {
        self.tensors.get(name)
    }

    /// Tensors with at least one recorded row, sorted by name.
    pub fn names(&self) -> Vec<&str> {
        let mut names: Vec<&str> = self.tensors.keys().map(String::as_str).collect();
        names.sort_unstable();
        names
    }

    /// Tensors captured, in total.
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// True when nothing was recorded.
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_closed_session_records_nothing() {
        record("w", &[1.0, 2.0]);
        assert!(RECORDER.with(|cell| cell.borrow().is_none()));
    }

    #[test]
    #[should_panic(expected = "already open on this thread")]
    fn a_nested_session_is_refused() {
        let names = vec!["w".to_string()];
        let _first = begin(&names, 2);
        let _second = begin(&names, 2);
    }

    #[test]
    fn capture_stops_at_the_row_limit() {
        let names = vec!["w".to_string(), "other".to_string()];
        let session = begin(&names, 2);
        for value in 0..5 {
            record("w", &[value as f32, value as f32 + 0.5]);
        }
        record("absent", &[9.0]);
        let captured = session.finish();
        let tensor = captured.get("w").expect("w recorded");
        assert_eq!(tensor.cols, 2);
        assert_eq!(tensor.rows, 2, "the limit is two rows");
        assert_eq!(tensor.values, vec![0.0, 0.5, 1.0, 1.5]);
        assert!(captured.get("other").is_none());
        assert!(captured.get("absent").is_none());
        assert_eq!(captured.names(), vec!["w"]);
    }

    #[test]
    fn one_width_per_tensor() {
        let names = vec!["w".to_string()];
        let session = begin(&names, 4);
        record("w", &[1.0, 2.0]);
        record("w", &[1.0, 2.0, 3.0]);
        let captured = session.finish();
        let tensor = captured.get("w").expect("w recorded");
        assert_eq!((tensor.cols, tensor.rows), (2, 1));
    }

    #[test]
    fn dropping_a_session_discards_it() {
        let names = vec!["w".to_string()];
        {
            let _session = begin(&names, 4);
            record("w", &[1.0]);
        }
        assert!(RECORDER.with(|cell| cell.borrow().is_none()));
    }
}
