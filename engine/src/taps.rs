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
//!
//! Rows come in two tiers. *Routed* rows are what the forward consumed. A
//! mixture-of-experts router can pass an expert over for the whole sample, so
//! the MoE block also runs such an expert on its layer's input with the output
//! discarded, and those matvec inputs are kept as *off-route* rows (see
//! [`OffRoute`]). A tensor with any routed row reports only routed rows; one
//! with none falls back to its off-route rows and says so in
//! [`CapturedTensor::off_route`].
//!
//! Routed rows are a uniform sample over the whole forward, not its first rows.
//! Keeping the first rows scored a dense tensor on the opening tokens alone,
//! which in a chat-formatted sample is the system prompt, so a longer sample
//! changed nothing for it. The sample is seeded by the tensor's name, so a run
//! is reproducible. Off-route rows stay first-come: each one costs a matvec of
//! an expert the router skipped, and a tier that never fills would run every
//! passed-over expert on every token.

use std::cell::RefCell;
use std::collections::HashMap;

thread_local! {
    /// The recorder for this thread. `None` outside a session.
    static RECORDER: RefCell<Option<Recorder>> = const { RefCell::new(None) };
}

/// A fixed-size uniform sample of one tensor's routed rows (Vitter's
/// Algorithm R).
struct Reservoir {
    /// `[rows * cols]` activations, in replacement order.
    values: Vec<f32>,
    /// The capture index of each kept row, for restoring capture order.
    index: Vec<u64>,
    /// Rows offered so far.
    seen: u64,
    /// splitmix64 state.
    state: u64,
}

impl Reservoir {
    fn new(name: &str) -> Self {
        // FNV-1a: the seed depends on the name alone, not on slot order.
        let state = name.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
        });
        Self {
            values: Vec::new(),
            index: Vec::new(),
            seen: 0,
            state,
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn offer(&mut self, x: &[f32], capacity: usize) {
        let position = self.seen;
        self.seen += 1;
        if self.index.len() < capacity {
            self.values.extend_from_slice(x);
            self.index.push(position);
            return;
        }
        // Uniform in `0..=position` without modulo bias worth measuring.
        let pick = ((u128::from(self.next_u64()) * u128::from(self.seen)) >> 64) as usize;
        if pick < capacity {
            self.values[pick * x.len()..(pick + 1) * x.len()].copy_from_slice(x);
            self.index[pick] = position;
        }
    }

    /// The kept rows in capture order.
    fn in_capture_order(&self, cols: usize) -> Vec<f32> {
        let mut order: Vec<usize> = (0..self.index.len()).collect();
        order.sort_unstable_by_key(|&row| self.index[row]);
        let mut values = Vec::with_capacity(self.values.len());
        for row in order {
            values.extend_from_slice(&self.values[row * cols..(row + 1) * cols]);
        }
        values
    }
}

/// Per-tensor capture state for an open session.
struct Recorder {
    slot: HashMap<String, usize>,
    cols: Vec<usize>,
    /// The routed rows, per tensor.
    rows: Vec<Reservoir>,
    /// The same, recorded while an [`OffRoute`] guard is alive.
    off_route: Vec<Vec<f32>>,
    /// True while an [`OffRoute`] guard is alive.
    in_off_route: bool,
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
            rows: names.iter().map(|name| Reservoir::new(name)).collect(),
            off_route: vec![Vec::new(); names.len()],
            in_off_route: false,
            capacity,
        }
    }

    /// True when `name` has no routed row and room for more off-route rows.
    fn wants_off_route(&self, name: &str) -> bool {
        let Some(&index) = self.slot.get(name) else {
            return false;
        };
        let cols = self.cols[index];
        self.rows[index].index.is_empty()
            && (cols == 0 || self.off_route[index].len() < self.capacity * cols)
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
        self.cols[index] = x.len();
        if !self.in_off_route {
            self.rows[index].offer(x, self.capacity);
            return;
        }
        let rows = &mut self.off_route[index];
        if rows.len() < self.capacity * x.len() {
            rows.extend_from_slice(x);
        }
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
                let off_route = recorder.rows[index].index.is_empty();
                let values = if off_route {
                    recorder.off_route[index].clone()
                } else {
                    recorder.rows[index].in_capture_order(cols)
                };
                let rows = values.len().checked_div(cols).unwrap_or(0);
                (
                    name.clone(),
                    CapturedTensor {
                        cols,
                        rows,
                        values,
                        off_route,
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

/// Starts recording `names`, keeping at most `rows` activations per tensor:
/// a uniform sample of the routed rows, or the first off-route ones.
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

/// True when a capture is open and `name` still needs off-route rows: it has no
/// routed row and its off-route rows are below the limit. The MoE block asks
/// before running an expert the router passed over, so the extra work stops
/// once every expert is covered.
pub(crate) fn wants_off_route(name: &str) -> bool {
    RECORDER
        .try_with(|cell| {
            cell.borrow()
                .as_ref()
                .is_some_and(|recorder| recorder.wants_off_route(name))
        })
        .unwrap_or(false)
}

/// While alive, rows recorded on this thread go to the off-route tier.
pub(crate) struct OffRoute(());

impl OffRoute {
    pub(crate) fn begin() -> Self {
        set_off_route(true);
        Self(())
    }
}

impl Drop for OffRoute {
    fn drop(&mut self) {
        set_off_route(false);
    }
}

fn set_off_route(on: bool) {
    let _ = RECORDER.try_with(|cell| {
        if let Some(recorder) = cell.borrow_mut().as_mut() {
            recorder.in_off_route = on;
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
    /// True when the forward never consumed this tensor and the rows are the
    /// off-route ones: the inputs it would have seen had the router picked it.
    pub off_route: bool,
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
    fn under_the_limit_every_row_is_kept_in_order() {
        let names = vec!["w".to_string(), "other".to_string()];
        let session = begin(&names, 8);
        for value in 0..5 {
            record("w", &[value as f32, value as f32 + 0.5]);
        }
        record("absent", &[9.0]);
        let captured = session.finish();
        let tensor = captured.get("w").expect("w recorded");
        assert_eq!((tensor.cols, tensor.rows), (2, 5));
        let want: Vec<f32> = (0..5).flat_map(|v| [v as f32, v as f32 + 0.5]).collect();
        assert_eq!(tensor.values, want);
        assert!(captured.get("other").is_none());
        assert!(captured.get("absent").is_none());
        assert_eq!(captured.names(), vec!["w"]);
    }

    /// Captures rows `0..offered` (each row is its own index) with `limit`.
    fn sample(name: &str, offered: usize, limit: usize) -> Vec<f32> {
        let names = vec![name.to_string()];
        let session = begin(&names, limit);
        for value in 0..offered {
            record(name, &[value as f32, -(value as f32)]);
        }
        let tensor = session.finish().get(name).expect("recorded").clone();
        assert_eq!((tensor.cols, tensor.rows), (2, limit));
        tensor.values.chunks(2).map(|row| row[0]).collect()
    }

    #[test]
    fn over_the_limit_rows_are_sampled_across_the_whole_forward() {
        let picks = sample("w", 2048, 64);
        // Keeping the first rows would give exactly 0..64.
        assert_ne!(picks, (0..64).map(|v| v as f32).collect::<Vec<_>>());
        assert!(
            picks.windows(2).all(|pair| pair[0] < pair[1]),
            "capture order"
        );
        for quarter in 0..4 {
            let (low, high) = (quarter as f32 * 512.0, (quarter + 1) as f32 * 512.0);
            let count = picks.iter().filter(|&&v| low <= v && v < high).count();
            assert!(
                (8..=24).contains(&count),
                "quarter {quarter} kept {count} of 64 rows"
            );
        }
    }

    #[test]
    fn a_sample_is_whole_rows_and_reproducible() {
        let names = vec!["w".to_string()];
        let session = begin(&names, 16);
        for value in 0..500 {
            record("w", &[value as f32, -(value as f32)]);
        }
        let tensor = session.finish().get("w").expect("w").clone();
        assert!(tensor.values.chunks(2).all(|row| row[1] == -row[0]));
        assert_eq!(sample("w", 500, 16), sample("w", 500, 16));
        assert_ne!(sample("w", 500, 16), sample("v", 500, 16), "seeded by name");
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
    fn routed_rows_win_and_off_route_rows_fill_the_gaps() {
        let names = vec!["routed".to_string(), "passed_over".to_string()];
        assert!(!wants_off_route("routed"), "no session, no extra work");
        let session = begin(&names, 2);
        assert!(wants_off_route("routed") && wants_off_route("passed_over"));
        assert!(!wants_off_route("untracked"));

        {
            let _tier = OffRoute::begin();
            record("routed", &[9.0]);
            record("passed_over", &[1.0]);
        }
        record("routed", &[2.0]);
        assert!(!wants_off_route("routed"), "a routed row ends the fallback");
        {
            let _tier = OffRoute::begin();
            record("passed_over", &[3.0]);
            assert!(!wants_off_route("passed_over"), "off-route rows are full");
            record("passed_over", &[4.0]);
        }

        let captured = session.finish();
        let routed = captured.get("routed").expect("routed");
        assert_eq!(
            (routed.values.as_slice(), routed.off_route),
            (&[2.0][..], false)
        );
        let passed_over = captured.get("passed_over").expect("passed over");
        assert_eq!(
            (passed_over.values.as_slice(), passed_over.off_route),
            (&[1.0, 3.0][..], true)
        );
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
