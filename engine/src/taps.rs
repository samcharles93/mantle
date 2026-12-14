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

//!
//! A session opened with [`begin_with_moments`] also keeps, per input, the
//! mean of `x x^T` over *every* routed row, for `quantize --calibration`.
//! That needs no stored rows, so it can use a whole calibration text where
//! the reservoir keeps a sample. Tensors that read the same input (a fused
//! q/k/v or gate/up group) share one accumulator: a tensor whose first row
//! equals the row the previous call just recorded becomes an alias of it, and
//! every later row is checked against it rather than assumed.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

use mcf::SecondMoment;

thread_local! {
    /// The recorder for this thread. `None` outside a session.
    #[allow(clippy::missing_const_for_thread_local)]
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

/// One tensor's moment state.
enum MomentSlot {
    Unseen,
    Own(SecondMoment),
    /// Reads the same input as this tensor.
    Alias(usize),
    /// Was an alias until a row differed; it has no moment.
    Broken,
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
    /// Per-tensor moments, when the session keeps them.
    moments: Option<Vec<MomentSlot>>,
    /// The tensor the previous routed row was recorded for.
    last: Option<usize>,
    /// The owner tensor and exact activation buffer of the most recent routed
    /// batch, so grouped batched projections (`q/k/v`, `gate/up`) alias onto
    /// one [`SecondMoment`] just like per-token capture.
    last_batch_owner: Option<usize>,
    last_batch_buf: Vec<f32>,
}

impl Recorder {
    fn new(names: &[String], capacity: usize, moments: bool) -> Self {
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
            moments: moments.then(|| names.iter().map(|_| MomentSlot::Unseen).collect()),
            last: None,
            last_batch_owner: None,
            last_batch_buf: Vec::new(),
        }
    }

    /// Folds a routed row into tensor `index`'s moment, or checks it against
    /// the moment it shares.
    fn record_moment(&mut self, index: usize, x: &[f32]) {
        let last = self.last.replace(index);
        let Some(slots) = self.moments.as_mut() else {
            return;
        };
        let root = |slots: &[MomentSlot], i: usize| match slots[i] {
            MomentSlot::Alias(r) => Some(r),
            MomentSlot::Own(_) => Some(i),
            _ => None,
        };
        match &mut slots[index] {
            MomentSlot::Own(moment) => moment.push(x),
            MomentSlot::Broken => {}
            MomentSlot::Alias(r) => {
                let r = *r;
                let diverged = match &slots[r] {
                    MomentSlot::Own(m) => {
                        if m.last_row() == x {
                            None
                        } else {
                            let mut split = m.clone();
                            let prev = m.last_row().to_vec();
                            split.unpush_batch(&prev);
                            split.push(x);
                            Some(split)
                        }
                    }
                    _ => {
                        slots[index] = MomentSlot::Broken;
                        None
                    }
                };
                if let Some(split) = diverged {
                    slots[index] = MomentSlot::Own(split);
                }
            }
            MomentSlot::Unseen => {
                let shared = last
                    .filter(|&prev| prev != index)
                    .and_then(|prev| root(slots, prev))
                    .filter(|&r| matches!(&slots[r], MomentSlot::Own(m) if m.last_row() == x));
                slots[index] = match shared {
                    Some(r) => MomentSlot::Alias(r),
                    None => {
                        let mut moment = SecondMoment::new(x.len());
                        moment.push(x);
                        MomentSlot::Own(moment)
                    }
                };
            }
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

    fn is_wanted(&self, name: &str) -> bool {
        self.slot.contains_key(name)
    }

    fn record_batch(&mut self, name: &str, x: &[f32], n: usize, cols: usize) {
        if n == 0 || cols == 0 {
            return;
        }
        let Some(&index) = self.slot.get(name) else {
            return;
        };
        let prev_cols = self.cols[index];
        if prev_cols != 0 && prev_cols != cols {
            return;
        }
        let batch = &x[..n * cols];
        self.cols[index] = cols;
        if self.in_off_route {
            let rows = &mut self.off_route[index];
            for row in batch.chunks_exact(cols) {
                if rows.len() < self.capacity * cols {
                    rows.extend_from_slice(row);
                } else {
                    break;
                }
            }
            return;
        }
        for row in batch.chunks_exact(cols) {
            self.rows[index].offer(row, self.capacity);
        }
        self.last = Some(index);
        let Some(slots) = self.moments.as_mut() else {
            return;
        };
        let same_as_last_batch =
            self.last_batch_owner.is_some() && self.last_batch_buf.as_slice() == batch;
        match &mut slots[index] {
            MomentSlot::Own(moment) => {
                for row in batch.chunks_exact(cols) {
                    moment.push(row);
                }
                self.last_batch_owner = Some(index);
                self.last_batch_buf.clear();
                self.last_batch_buf.extend_from_slice(batch);
            }
            MomentSlot::Broken => {}
            MomentSlot::Alias(r) => {
                let r = *r;
                if !(same_as_last_batch && self.last_batch_owner == Some(r)) {
                    let split = if self.last_batch_owner == Some(r)
                        && let MomentSlot::Own(m) = &slots[r]
                    {
                        let mut cloned = m.clone();
                        cloned.unpush_batch(&self.last_batch_buf);
                        for row in batch.chunks_exact(cols) {
                            cloned.push(row);
                        }
                        Some(cloned)
                    } else {
                        None
                    };
                    slots[index] = match split {
                        Some(m) => MomentSlot::Own(m),
                        None => MomentSlot::Broken,
                    };
                }
            }
            MomentSlot::Unseen => {
                if same_as_last_batch
                    && let Some(owner) = self.last_batch_owner
                    && owner != index
                {
                    slots[index] = MomentSlot::Alias(owner);
                } else {
                    let mut moment = SecondMoment::new(cols);
                    for row in batch.chunks_exact(cols) {
                        moment.push(row);
                    }
                    slots[index] = MomentSlot::Own(moment);
                    self.last_batch_owner = Some(index);
                    self.last_batch_buf.clear();
                    self.last_batch_buf.extend_from_slice(batch);
                }
            }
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
        self.cols[index] = x.len();
        if !self.in_off_route {
            self.rows[index].offer(x, self.capacity);
            self.record_moment(index, x);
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
        let Some(mut recorder) = recorder else {
            return Captured::default();
        };
        let mut moments = HashMap::new();
        if let Some(slots) = recorder.moments.take() {
            let mut names: Vec<(&String, usize)> =
                recorder.slot.iter().map(|(n, &i)| (n, i)).collect();
            names.sort_unstable_by_key(|&(_, i)| i);
            let mut built: Vec<Option<Arc<CapturedMoments>>> = vec![None; slots.len()];
            let mut slots: Vec<Option<MomentSlot>> = slots.into_iter().map(Some).collect();
            for i in 0..slots.len() {
                if let Some(MomentSlot::Own(_)) = &slots[i]
                    && let Some(MomentSlot::Own(moment)) = slots[i].take()
                {
                    let (cols, rows) = (moment.cols(), moment.rows());
                    built[i] = Some(Arc::new(CapturedMoments {
                        cols,
                        rows,
                        h: moment.mean(),
                    }));
                }
            }
            for (name, i) in names {
                let shared = match &slots[i] {
                    Some(MomentSlot::Alias(r)) => built[*r].clone(),
                    None => built[i].clone(),
                    _ => None,
                };
                if let Some(m) = shared {
                    moments.insert(name.clone(), m);
                }
            }
        }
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
        Captured { tensors, moments }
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
    start(names, rows, false)
}

/// [`begin`], also keeping each input's second moment over every routed row
/// (see [`Captured::moments`]).
///
/// # Panics
/// As [`begin`].
pub fn begin_with_moments(names: &[String], rows: usize) -> Session {
    start(names, rows, true)
}

fn start(names: &[String], rows: usize, moments: bool) -> Session {
    RECORDER.with(|cell| {
        assert!(
            cell.borrow().is_none(),
            "an activation capture is already open on this thread"
        );
        *cell.borrow_mut() = Some(Recorder::new(names, rows.max(1), moments));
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

/// Records a contiguous batch of `n` activation rows (width `cols`) for the
/// tensor called `name`.
///
/// Called from the batched prefill paths. A no-op unless a session is open.
pub(crate) fn record_batch(name: &str, x: &[f32], n: usize, cols: usize) {
    let _ = RECORDER.try_with(|cell| {
        if let Some(recorder) = cell.borrow_mut().as_mut() {
            recorder.record_batch(name, x, n, cols);
        }
    });
}

/// True when an activation capture session is active and `name` is tracked.
pub(crate) fn is_wanted(name: &str) -> bool {
    RECORDER
        .try_with(|cell| {
            cell.borrow()
                .as_ref()
                .is_some_and(|recorder| recorder.is_wanted(name))
        })
        .unwrap_or(false)
}

/// True when an activation capture session is active on this thread.
pub(crate) fn is_active() -> bool {
    RECORDER
        .try_with(|cell| cell.borrow().is_some())
        .unwrap_or(false)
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

/// One input's second moment over every routed row of a session.
#[derive(Clone, Debug)]
pub struct CapturedMoments {
    /// Input width.
    pub cols: usize,
    /// Rows averaged.
    pub rows: u64,
    /// `mean(x x^T)`, row-major `cols x cols`, symmetric.
    pub h: Vec<f32>,
}

/// Everything a finished session recorded.
#[derive(Clone, Debug, Default)]
pub struct Captured {
    tensors: HashMap<String, CapturedTensor>,
    /// Per tensor; tensors that read the same input share one value.
    moments: HashMap<String, Arc<CapturedMoments>>,
}

impl Captured {
    /// The activations captured for `name`, if any.
    pub fn get(&self, name: &str) -> Option<&CapturedTensor> {
        self.tensors.get(name)
    }

    /// The second moment of `name`'s input, when the session kept moments.
    /// Tensors that read the same input return the same `Arc`.
    pub fn moments(&self, name: &str) -> Option<&Arc<CapturedMoments>> {
        self.moments.get(name)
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

    /// The moment averages every routed row, not the reservoir's sample, and
    /// matches a direct `mean(x x^T)`; off-route rows stay out of it.
    #[test]
    fn moments_average_every_routed_row() {
        let names = vec!["w".to_string()];
        let session = begin_with_moments(&names, 4);
        let row = |t: usize| [t as f32 * 0.25 - 3.0, (t % 7) as f32, 1.0];
        // More rows than one batch, so a flush and a tail both run.
        let total = mcf::SECOND_MOMENT_BATCH + 37;
        for t in 0..total {
            record("w", &row(t));
        }
        {
            let _guard = OffRoute::begin();
            record("w", &[1e6, 1e6, 1e6]);
        }
        let captured = session.finish();
        assert_eq!(
            captured.get("w").expect("w").rows,
            4,
            "the reservoir still samples"
        );
        let m = captured.moments("w").expect("moments");
        assert_eq!((m.cols, m.rows), (3, total as u64));
        for i in 0..3 {
            for j in 0..3 {
                let want = (0..total)
                    .map(|t| f64::from(row(t)[i]) * f64::from(row(t)[j]))
                    .sum::<f64>()
                    / total as f64;
                let got = f64::from(m.h[i * 3 + j]);
                assert!(
                    (got - want).abs() <= 1e-6 * want.abs().max(1.0),
                    "[{i}][{j}] {got} vs {want}"
                );
            }
        }
    }

    /// Tensors fed the same rows share one moment; a tensor that later sees a
    /// different row splits cleanly from its alias and preserves its exact
    /// second moment (as happens on Inkling's looped K/V projections).
    #[test]
    fn shared_inputs_share_a_moment_and_a_divergent_one_splits_cleanly() {
        let names: Vec<String> = ["q", "k", "o", "drift"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let session = begin_with_moments(&names, 8);
        let mut expected_drift = SecondMoment::new(2);
        for t in 0..10 {
            let x = [t as f32, 1.0];
            let dx = if t < 5 { x } else { [9.0, 9.0] };
            expected_drift.push(&dx);
            record("q", &x);
            record("k", &x);
            record("drift", &dx);
            record("o", &[2.0 * t as f32, -1.0]);
        }
        let captured = session.finish();
        let (q, k, o, drift) = (
            captured.moments("q").expect("q"),
            captured.moments("k").expect("k"),
            captured.moments("o").expect("o"),
            captured.moments("drift").expect("drift recovered"),
        );
        assert!(Arc::ptr_eq(q, k), "q and k read one input");
        assert!(!Arc::ptr_eq(q, o), "o reads another");
        assert!(!Arc::ptr_eq(q, drift), "drift split into its own moment");
        assert_eq!(q.rows, 10);
        assert_eq!(drift.rows, 10);
        let want = expected_drift.mean();
        for (got, want) in drift.h.iter().zip(&want) {
            assert!(
                (got - want).abs() < 1e-4,
                "drift H mismatch: {got} vs {want}"
            );
        }
    }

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

    #[test]
    fn batched_capture_matches_per_row_moments_and_aliases() {
        let names = vec!["q".to_string(), "k".to_string(), "o".to_string()];
        let cols = 8usize;
        let rows = 12usize;
        let x: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.27).sin())
            .collect();
        let o_x: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.41).cos())
            .collect();

        // Single-row reference capture.
        let s1 = begin_with_moments(&names, 6);
        for r in 0..rows {
            let xr = &x[r * cols..(r + 1) * cols];
            record("q", xr);
            record("k", xr);
            record("o", &o_x[r * cols..(r + 1) * cols]);
        }
        let c1 = s1.finish();

        // Batched capture split across two chunks (5 + 7 rows).
        let s2 = begin_with_moments(&names, 6);
        record_batch("q", &x[..5 * cols], 5, cols);
        record_batch("k", &x[..5 * cols], 5, cols);
        record_batch("o", &o_x[..5 * cols], 5, cols);
        record_batch("q", &x[5 * cols..], 7, cols);
        record_batch("k", &x[5 * cols..], 7, cols);
        record_batch("o", &o_x[5 * cols..], 7, cols);
        let c2 = s2.finish();

        // q and k must alias the exact same Arc<CapturedMoments>.
        let mq = c2.moments("q").expect("q moment");
        let mk = c2.moments("k").expect("k moment");
        assert!(Arc::ptr_eq(mq, mk), "batched q and k should share one H");
        let mo = c2.moments("o").expect("o moment");
        assert!(!Arc::ptr_eq(mq, mo), "o has distinct activations");
        assert_eq!(mq.rows, rows as u64);
        assert_eq!(mq.h, c1.moments("q").unwrap().h);
        assert_eq!(mo.h, c1.moments("o").unwrap().h);
        assert_eq!(
            c2.get("q").unwrap().values,
            c1.get("q").unwrap().values,
            "reservoir order must match"
        );
    }
}
