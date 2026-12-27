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
use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::PathBuf;
use std::sync::Arc;

use mcf::{HessianFactor, SecondMoment};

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

/// Which moments a stacked expert tap accumulates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StackedMomentMode {
    /// Per-expert [E, cols] sum-of-squares plus one pooled [cols, cols]
    /// Hessian (for gate_up).
    PooledHessian,
    /// Per-expert [E, cols] sum-of-squares plus per-expert packed
    /// upper-triangular [cols*(cols+1)/2] Hessians (for down_proj when budget
    /// allows).
    PerExpertHessian,
    /// Per-expert [E, cols] sum-of-squares only.
    ImportanceOnly,
}

/// Capture request for one rank-3 stacked expert tensor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StackedTapSpec {
    pub name: String,
    pub experts: usize,
    pub cols: usize,
    pub rows_per_expert: usize,
    pub moment_mode: StackedMomentMode,
}

/// Packed upper-triangular sum of x x^T for one expert, stored as f32.
#[derive(Clone, Debug)]
pub struct PackedSymMoment {
    cols: usize,
    n: u64,
    data: Vec<f32>,
}

impl PackedSymMoment {
    pub fn new(cols: usize) -> Self {
        Self {
            cols,
            n: 0,
            data: vec![0.0; cols * (cols + 1) / 2],
        }
    }

    pub fn push(&mut self, x: &[f32]) {
        if x.len() < self.cols {
            return;
        }
        self.n += 1;
        for i in 0..self.cols {
            let xi = f64::from(x[i]);
            let base = i * (i + 1) / 2;
            for (j, &xj) in x[..=i].iter().enumerate() {
                self.data[base + j] += (xi * f64::from(xj)) as f32;
            }
        }
    }

    /// The packed upper triangle as a symmetric cols x cols matrix divided by
    /// the row count.
    pub fn expand(&self) -> Option<Vec<f32>> {
        if self.n == 0 || self.cols == 0 {
            return None;
        }
        let cols = self.cols;
        let inv = 1.0 / self.n as f32;
        let mut h = vec![0f32; cols * cols];
        for i in 0..cols {
            let base = i * (i + 1) / 2;
            for j in 0..=i {
                let v = self.data[base + j] * inv;
                h[i * cols + j] = v;
                h[j * cols + i] = v;
            }
        }
        Some(h)
    }
}

#[derive(Clone, Debug)]
struct CapturedExpert {
    routed_calls: u64,
    routed_row_count: u64,
    off_row_count: u64,
    routed_rows: Vec<f32>,
    off_route_rows: Vec<f32>,
    col_sum_sq: Vec<f64>,
    off_col_sum_sq: Vec<f64>,
    packed: Option<PackedSymMoment>,
}

/// The finished capture of one stacked expert tensor.
#[derive(Clone, Debug)]
pub struct CapturedStacked {
    pub experts: usize,
    pub cols: usize,
    pub rows_per_expert: usize,
    pub moment_mode: StackedMomentMode,
    pub pooled_h: Option<Vec<f32>>,
    experts_data: HashMap<usize, CapturedExpert>,
}

impl CapturedStacked {
    pub fn routed_calls(&self, expert: usize) -> u64 {
        self.experts_data
            .get(&expert)
            .map_or(0, |state| state.routed_calls)
    }

    pub fn routed_rows(&self, expert: usize) -> &[f32] {
        self.experts_data
            .get(&expert)
            .map_or(&[], |state| state.routed_rows.as_slice())
    }

    pub fn off_route_rows(&self, expert: usize) -> &[f32] {
        self.experts_data
            .get(&expert)
            .map_or(&[], |state| state.off_route_rows.as_slice())
    }

    /// Per-expert column mean square for the chosen tier: routed rows when the
    /// expert was routed at all, otherwise its off-route rows.
    pub fn importance(&self, expert: usize) -> Vec<f32> {
        let cols = self.cols;
        let Some(state) = self.experts_data.get(&expert) else {
            return vec![0.0; cols];
        };
        let (sums, n) = if state.routed_row_count > 0 {
            (state.col_sum_sq.as_slice(), state.routed_row_count)
        } else {
            (state.off_col_sum_sq.as_slice(), state.off_row_count)
        };
        let n = n.max(1) as f64;
        (0..cols)
            .map(|column| {
                let sum = sums.get(column).copied().unwrap_or(0.0);
                (sum / n) as f32
            })
            .collect()
    }

    /// The dense per-expert Hessian mean for PerExpertHessian captures.
    pub fn per_expert_moment(&self, expert: usize) -> Option<Vec<f32>> {
        self.experts_data
            .get(&expert)
            .and_then(|state| state.packed.as_ref())
            .and_then(PackedSymMoment::expand)
    }

    pub fn packed_moment(&self, expert: usize) -> Option<&PackedSymMoment> {
        self.experts_data
            .get(&expert)
            .and_then(|state| state.packed.as_ref())
    }
}

struct ExpertCapture {
    routed_calls: u64,
    routed_row_count: u64,
    off_row_count: u64,
    routed_reservoir: Reservoir,
    off_route_rows: Vec<f32>,
    col_sum_sq: Vec<f64>,
    off_col_sum_sq: Vec<f64>,
    packed: Option<PackedSymMoment>,
}

impl ExpertCapture {
    fn new(name: &str, expert: usize) -> Self {
        Self {
            routed_calls: 0,
            routed_row_count: 0,
            off_row_count: 0,
            routed_reservoir: Reservoir::new(&format!("{name}#{expert}")),
            off_route_rows: Vec::new(),
            col_sum_sq: Vec::new(),
            off_col_sum_sq: Vec::new(),
            packed: None,
        }
    }
}

struct StackedCaptureState {
    name: String,
    experts: usize,
    cols: usize,
    rows_per_expert: usize,
    moment_mode: StackedMomentMode,
    captured: HashMap<usize, ExpertCapture>,
    pooled: Option<SecondMoment>,
}

impl StackedCaptureState {
    fn new(spec: &StackedTapSpec) -> Self {
        Self {
            name: spec.name.clone(),
            experts: spec.experts,
            cols: spec.cols,
            rows_per_expert: spec.rows_per_expert.max(1),
            moment_mode: spec.moment_mode,
            captured: HashMap::new(),
            pooled: None,
        }
    }
}

/// How a capture session stores dense second moments `E[x x^T]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MomentCapture {
    /// Do not record dense second moments.
    None,
    /// Accumulate full `cols x cols` `SecondMoment` matrices in RAM.
    InMemory,
    /// Spool routed activation rows (`f32` LE) into per-input files under the
    /// given directory so peak capture RAM stays bounded regardless of layer
    /// count or projection width.
    Spool(PathBuf),
}

struct SpoolWriter {
    path: PathBuf,
    writer: BufWriter<File>,
    cols: usize,
    rows: u64,
    col_sum_sq: Vec<f64>,
    last_row: Vec<f32>,
}

impl SpoolWriter {
    fn create(dir: &std::path::Path, index: usize, cols: usize) -> std::io::Result<Self> {
        std::fs::create_dir_all(dir)?;
        let path = dir.join(format!("tap_spool_{index}.f32"));
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&path)?;
        Ok(Self {
            path,
            writer: BufWriter::with_capacity(64 * 1024, file),
            cols,
            rows: 0,
            col_sum_sq: vec![0.0; cols],
            last_row: Vec::with_capacity(cols),
        })
    }

    fn write_f32_slice(writer: &mut BufWriter<File>, values: &[f32]) -> std::io::Result<()> {
        let mut buf = [0u8; 4096 * 4];
        for chunk in values.chunks(4096) {
            let nbytes = chunk.len() * 4;
            for (dst, &v) in buf[..nbytes].as_chunks_mut::<4>().0.iter_mut().zip(chunk) {
                *dst = v.to_le_bytes();
            }
            writer.write_all(&buf[..nbytes])?;
        }
        Ok(())
    }

    fn push_rows(&mut self, rows: &[f32]) -> std::io::Result<()> {
        if rows.is_empty() || self.cols == 0 {
            return Ok(());
        }
        let cols = self.cols;
        debug_assert!(rows.len().is_multiple_of(cols));
        Self::write_f32_slice(&mut self.writer, rows)?;
        for row in rows.chunks_exact(cols) {
            self.rows += 1;
            for (slot, &v) in self.col_sum_sq.iter_mut().zip(row) {
                *slot += f64::from(v) * f64::from(v);
            }
        }
        let tail_start = rows.len() - cols;
        self.last_row.clear();
        self.last_row.extend_from_slice(&rows[tail_start..]);
        Ok(())
    }

    fn clone_without_tail(
        &mut self,
        dir: &std::path::Path,
        new_index: usize,
        tail_rows: &[f32],
    ) -> std::io::Result<Self> {
        self.writer.flush()?;
        let cols = self.cols;
        let tail_count = (tail_rows.len() / cols.max(1)) as u64;
        let keep_rows = self.rows.saturating_sub(tail_count);
        let keep_bytes = keep_rows
            .checked_mul(cols as u64)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| std::io::Error::other("spool prefix byte count overflow"))?;
        let mut cloned = Self::create(dir, new_index, cols)?;
        if keep_bytes > 0 {
            let src = File::open(&self.path)?;
            let mut limited = src.take(keep_bytes);
            std::io::copy(&mut limited, &mut cloned.writer)?;
        }
        cloned.rows = keep_rows;
        cloned.col_sum_sq.clone_from(&self.col_sum_sq);
        for row in tail_rows.chunks_exact(cols) {
            for (slot, &v) in cloned.col_sum_sq.iter_mut().zip(row) {
                *slot = (*slot - f64::from(v) * f64::from(v)).max(0.0);
            }
        }
        Ok(cloned)
    }

    fn finish(mut self) -> std::io::Result<SpooledMoments> {
        self.writer.flush()?;
        drop(self.writer);
        let n = self.rows.max(1) as f64;
        let col_mean_sq = self
            .col_sum_sq
            .into_iter()
            .map(|s| (s / n) as f32)
            .collect();
        Ok(SpooledMoments {
            path: self.path,
            cols: self.cols,
            rows: self.rows,
            col_mean_sq,
        })
    }
}

enum MomentAcc {
    InMemory(SecondMoment),
    Spool(SpoolWriter),
}

impl MomentAcc {
    fn last_row(&self) -> &[f32] {
        match self {
            Self::InMemory(m) => m.last_row(),
            Self::Spool(s) => &s.last_row,
        }
    }

    fn push_rows(&mut self, rows: &[f32], cols: usize) -> std::io::Result<()> {
        match self {
            Self::InMemory(m) => {
                for row in rows.chunks_exact(cols) {
                    m.push(row);
                }
                Ok(())
            }
            Self::Spool(s) => s.push_rows(rows),
        }
    }
}

/// One tensor's moment state.
enum MomentSlot {
    Unseen,
    Own(MomentAcc),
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
    /// Spool directory when dense moments are written to disk instead of held
    /// as `cols x cols` matrices in RAM.
    spool_dir: Option<PathBuf>,
    /// First spool I/O error, if any; surfaced by [`Captured::spool_error`].
    spool_err: Option<String>,
    /// The tensor the previous routed row was recorded for.
    last: Option<usize>,
    /// The owner tensor and exact activation buffer of the most recent routed
    /// batch, so grouped batched projections (`q/k/v`, `gate/up`) alias onto
    /// one [`SecondMoment`] just like per-token capture.
    last_batch_owner: Option<usize>,
    last_batch_buf: Vec<f32>,
    /// Stacked expert capture state, keyed by tensor name.
    stacked_slot: HashMap<String, usize>,
    stacked: Vec<StackedCaptureState>,
}

impl Recorder {
    fn new(
        names: &[String],
        capacity: usize,
        moment_mode: MomentCapture,
        stacked: &[StackedTapSpec],
    ) -> Self {
        let slot = names
            .iter()
            .enumerate()
            .map(|(index, name)| (name.clone(), index))
            .collect();
        let stacked_slot = stacked
            .iter()
            .enumerate()
            .map(|(index, spec)| (spec.name.clone(), index))
            .collect();
        let (keep_moments, spool_dir) = match moment_mode {
            MomentCapture::None => (false, None),
            MomentCapture::InMemory => (true, None),
            MomentCapture::Spool(dir) => (true, Some(dir)),
        };
        Self {
            slot,
            cols: vec![0; names.len()],
            rows: names.iter().map(|name| Reservoir::new(name)).collect(),
            off_route: vec![Vec::new(); names.len()],
            in_off_route: false,
            capacity,
            moments: keep_moments.then(|| names.iter().map(|_| MomentSlot::Unseen).collect()),
            spool_dir,
            spool_err: None,
            last: None,
            last_batch_owner: None,
            last_batch_buf: Vec::new(),
            stacked_slot,
            stacked: stacked.iter().map(StackedCaptureState::new).collect(),
        }
    }

    fn new_acc(
        spool_dir: Option<&std::path::Path>,
        index: usize,
        cols: usize,
    ) -> std::io::Result<MomentAcc> {
        match spool_dir {
            Some(dir) => Ok(MomentAcc::Spool(SpoolWriter::create(dir, index, cols)?)),
            None => Ok(MomentAcc::InMemory(SecondMoment::new(cols))),
        }
    }

    /// Records one activation row for stacked expert tensor name and expert.
    fn record_stacked(&mut self, name: &str, expert: usize, x: &[f32]) {
        let Some(&index) = self.stacked_slot.get(name) else {
            return;
        };
        let in_off_route = self.in_off_route;
        let state = &mut self.stacked[index];
        if expert >= state.experts || x.len() < state.cols {
            return;
        }
        let cols = state.cols;
        let rows_per_expert = state.rows_per_expert;
        let moment_mode = state.moment_mode;
        let state_name = state.name.clone();
        let x = &x[..cols];
        let pooled = &mut state.pooled;
        let entry = state
            .captured
            .entry(expert)
            .or_insert_with(|| ExpertCapture::new(&state_name, expert));
        if in_off_route {
            entry.off_row_count += 1;
            if entry.off_col_sum_sq.len() < cols {
                entry.off_col_sum_sq.resize(cols, 0.0);
            }
            for (c, &v) in x.iter().enumerate() {
                entry.off_col_sum_sq[c] += f64::from(v) * f64::from(v);
            }
            if entry.routed_calls == 0 && moment_mode == StackedMomentMode::PerExpertHessian {
                let packed = entry
                    .packed
                    .get_or_insert_with(|| PackedSymMoment::new(cols));
                packed.push(x);
            }
            if entry.off_route_rows.len() < rows_per_expert * cols {
                entry.off_route_rows.extend_from_slice(x);
            }
            return;
        }
        entry.routed_calls += 1;
        entry.routed_row_count += 1;
        if entry.col_sum_sq.len() < cols {
            entry.col_sum_sq.resize(cols, 0.0);
        }
        for (c, &v) in x.iter().enumerate() {
            entry.col_sum_sq[c] += f64::from(v) * f64::from(v);
        }
        entry.routed_reservoir.offer(x, rows_per_expert);
        match moment_mode {
            StackedMomentMode::PooledHessian => {
                let moment = pooled.get_or_insert_with(|| SecondMoment::new(cols));
                moment.push(x);
            }
            StackedMomentMode::PerExpertHessian => {
                let first_routed = entry.routed_calls == 1;
                if first_routed {
                    entry.packed = Some(PackedSymMoment::new(cols));
                }
                if let Some(packed) = entry.packed.as_mut() {
                    packed.push(x);
                }
            }
            StackedMomentMode::ImportanceOnly => {}
        }
    }

    fn is_stacked_wanted(&self, name: &str) -> bool {
        self.stacked_slot.contains_key(name)
    }

    fn stacked_off_route_remaining(&self, name: &str, expert: usize) -> usize {
        let Some(&index) = self.stacked_slot.get(name) else {
            return 0;
        };
        let state = &self.stacked[index];
        if expert >= state.experts || state.cols == 0 {
            return 0;
        }
        match state.captured.get(&expert) {
            Some(entry) if entry.routed_calls > 0 => 0,
            Some(entry) => state
                .rows_per_expert
                .saturating_sub(entry.off_route_rows.len() / state.cols),
            None => state.rows_per_expert,
        }
    }

    /// Folds a routed row into tensor `index`'s moment, or checks it against
    /// the moment it shares.
    fn record_moment(&mut self, index: usize, x: &[f32]) {
        let last = self.last.replace(index);
        let Some(slots) = self.moments.as_mut() else {
            return;
        };
        let spool_dir = self.spool_dir.as_deref();
        let root = |slots: &[MomentSlot], i: usize| match slots[i] {
            MomentSlot::Alias(r) => Some(r),
            MomentSlot::Own(_) => Some(i),
            _ => None,
        };
        match &mut slots[index] {
            MomentSlot::Own(acc) => {
                if let Err(err) = acc.push_rows(x, x.len())
                    && self.spool_err.is_none()
                {
                    self.spool_err = Some(err.to_string());
                }
            }
            MomentSlot::Broken => {}
            MomentSlot::Alias(r) => {
                let r = *r;
                let diverged = match &mut slots[r] {
                    MomentSlot::Own(acc) => {
                        if acc.last_row() == x {
                            None
                        } else {
                            let prev = acc.last_row().to_vec();
                            let split = match acc {
                                MomentAcc::InMemory(m) => {
                                    let mut cloned = m.clone();
                                    cloned.unpush_batch(&prev);
                                    cloned.push(x);
                                    Ok(MomentAcc::InMemory(cloned))
                                }
                                MomentAcc::Spool(s) => {
                                    let dir = spool_dir.expect("spool dir present");
                                    s.clone_without_tail(dir, index, &prev).and_then(|mut c| {
                                        c.push_rows(x)?;
                                        Ok(MomentAcc::Spool(c))
                                    })
                                }
                            };
                            match split {
                                Ok(acc) => Some(acc),
                                Err(err) => {
                                    if self.spool_err.is_none() {
                                        self.spool_err = Some(err.to_string());
                                    }
                                    slots[index] = MomentSlot::Broken;
                                    None
                                }
                            }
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
                    .filter(|&r| matches!(&slots[r], MomentSlot::Own(acc) if acc.last_row() == x));
                slots[index] = match shared {
                    Some(r) => MomentSlot::Alias(r),
                    None => match Self::new_acc(spool_dir, index, x.len()) {
                        Ok(mut acc) => {
                            if let Err(err) = acc.push_rows(x, x.len())
                                && self.spool_err.is_none()
                            {
                                self.spool_err = Some(err.to_string());
                            }
                            MomentSlot::Own(acc)
                        }
                        Err(err) => {
                            if self.spool_err.is_none() {
                                self.spool_err = Some(err.to_string());
                            }
                            MomentSlot::Broken
                        }
                    },
                };
            }
        }
    }

    /// True when `name` has no routed row and room for more off-route rows.
    fn wants_off_route(&self, name: &str) -> bool {
        if self.capacity == 0 {
            return false;
        }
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
            if self.capacity == 0 {
                return;
            }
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
        if self.capacity > 0 {
            for row in batch.chunks_exact(cols) {
                self.rows[index].offer(row, self.capacity);
            }
        }
        self.last = Some(index);
        let Some(slots) = self.moments.as_mut() else {
            return;
        };
        let spool_dir = self.spool_dir.as_deref();
        let same_as_last_batch =
            self.last_batch_owner.is_some() && self.last_batch_buf.as_slice() == batch;
        match &mut slots[index] {
            MomentSlot::Own(acc) => {
                if let Err(err) = acc.push_rows(batch, cols)
                    && self.spool_err.is_none()
                {
                    self.spool_err = Some(err.to_string());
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
                        && let MomentSlot::Own(acc) = &mut slots[r]
                    {
                        let res = match acc {
                            MomentAcc::InMemory(m) => {
                                let mut cloned = m.clone();
                                cloned.unpush_batch(&self.last_batch_buf);
                                for row in batch.chunks_exact(cols) {
                                    cloned.push(row);
                                }
                                Ok(MomentAcc::InMemory(cloned))
                            }
                            MomentAcc::Spool(s) => {
                                let dir = spool_dir.expect("spool dir present");
                                s.clone_without_tail(dir, index, &self.last_batch_buf)
                                    .and_then(|mut c| {
                                        c.push_rows(batch)?;
                                        Ok(MomentAcc::Spool(c))
                                    })
                            }
                        };
                        match res {
                            Ok(m) => Some(m),
                            Err(err) => {
                                if self.spool_err.is_none() {
                                    self.spool_err = Some(err.to_string());
                                }
                                None
                            }
                        }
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
                    match Self::new_acc(spool_dir, index, cols) {
                        Ok(mut acc) => {
                            if let Err(err) = acc.push_rows(batch, cols)
                                && self.spool_err.is_none()
                            {
                                self.spool_err = Some(err.to_string());
                            }
                            slots[index] = MomentSlot::Own(acc);
                            self.last_batch_owner = Some(index);
                            self.last_batch_buf.clear();
                            self.last_batch_buf.extend_from_slice(batch);
                        }
                        Err(err) => {
                            if self.spool_err.is_none() {
                                self.spool_err = Some(err.to_string());
                            }
                            slots[index] = MomentSlot::Broken;
                        }
                    }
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
            if self.capacity > 0 {
                self.rows[index].offer(x, self.capacity);
            }
            self.record_moment(index, x);
            return;
        }
        if self.capacity == 0 {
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
        let mut spooled_moments = HashMap::new();
        let mut spool_error = recorder.spool_err.take();
        let stacked_states = std::mem::take(&mut recorder.stacked);
        let stacked: HashMap<String, CapturedStacked> = stacked_states
            .into_iter()
            .map(|mut state| {
                let cols = state.cols;
                let experts_data = state
                    .captured
                    .drain()
                    .map(|(expert, entry)| {
                        let routed_rows = entry.routed_reservoir.in_capture_order(cols);
                        (
                            expert,
                            CapturedExpert {
                                routed_calls: entry.routed_calls,
                                routed_row_count: entry.routed_row_count,
                                off_row_count: entry.off_row_count,
                                routed_rows,
                                off_route_rows: entry.off_route_rows,
                                col_sum_sq: entry.col_sum_sq,
                                off_col_sum_sq: entry.off_col_sum_sq,
                                packed: entry.packed,
                            },
                        )
                    })
                    .collect();
                let pooled_h = state
                    .pooled
                    .take()
                    .and_then(|moment| (moment.rows() > 0).then(|| moment.mean()));
                (
                    state.name.clone(),
                    CapturedStacked {
                        experts: state.experts,
                        cols,
                        rows_per_expert: state.rows_per_expert,
                        moment_mode: state.moment_mode,
                        pooled_h,
                        experts_data,
                    },
                )
            })
            .collect();
        if let Some(slots) = recorder.moments.take() {
            let mut names: Vec<(&String, usize)> =
                recorder.slot.iter().map(|(n, &i)| (n, i)).collect();
            names.sort_unstable_by_key(|&(_, i)| i);
            let mut built: Vec<Option<Arc<CapturedMoments>>> = vec![None; slots.len()];
            let mut built_spooled: Vec<Option<Arc<SpooledMoments>>> = vec![None; slots.len()];
            let mut slots: Vec<Option<MomentSlot>> = slots.into_iter().map(Some).collect();
            for i in 0..slots.len() {
                if let Some(MomentSlot::Own(_)) = &slots[i]
                    && let Some(MomentSlot::Own(acc)) = slots[i].take()
                {
                    match acc {
                        MomentAcc::InMemory(moment) => {
                            let (cols, rows) = (moment.cols(), moment.rows());
                            built[i] = Some(Arc::new(CapturedMoments {
                                cols,
                                rows,
                                h: moment.mean(),
                            }));
                        }
                        MomentAcc::Spool(sw) => match sw.finish() {
                            Ok(spooled) => {
                                built_spooled[i] = Some(Arc::new(spooled));
                            }
                            Err(err) => {
                                if spool_error.is_none() {
                                    spool_error = Some(err.to_string());
                                }
                            }
                        },
                    }
                }
            }
            for (name, i) in names {
                let target = match &slots[i] {
                    Some(MomentSlot::Alias(r)) => Some(*r),
                    None => Some(i),
                    _ => None,
                };
                if let Some(idx) = target {
                    if let Some(m) = built[idx].clone() {
                        moments.insert(name.clone(), m);
                    }
                    if let Some(s) = built_spooled[idx].clone() {
                        spooled_moments.insert(name.clone(), s);
                    }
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
        Captured {
            tensors,
            moments,
            spooled_moments,
            spool_error,
            stacked,
        }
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
    begin_with_stacked(names, &[], rows, false)
}

/// [`begin`], also keeping each input's second moment over every routed row
/// (see [`Captured::moments`]).
///
/// # Panics
/// As [`begin`].
pub fn begin_with_moments(names: &[String], rows: usize) -> Session {
    begin_with_stacked(names, &[], rows, true)
}

/// Starts recording `names` (rank-2 tensors) and `stacked` (rank-3 stacked
/// expert tensors).
///
/// # Panics
/// As [`begin`].
pub fn begin_with_stacked(
    names: &[String],
    stacked: &[StackedTapSpec],
    rows: usize,
    moments: bool,
) -> Session {
    let mode = if moments {
        MomentCapture::InMemory
    } else {
        MomentCapture::None
    };
    begin_with_moment_capture(names, stacked, rows.max(1), mode)
}

/// Starts recording `names` (rank-2 tensors) and `stacked` (rank-3 stacked
/// expert tensors) using the requested [`MomentCapture`] strategy. Passing
/// `rows == 0` skips reservoir sampling while still recording moments.
///
/// # Panics
/// As [`begin`].
pub fn begin_with_moment_capture(
    names: &[String],
    stacked: &[StackedTapSpec],
    rows: usize,
    moments: MomentCapture,
) -> Session {
    RECORDER.with(|cell| {
        assert!(
            cell.borrow().is_none(),
            "an activation capture is already open on this thread"
        );
        *cell.borrow_mut() = Some(Recorder::new(names, rows, moments, stacked));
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
pub fn record_batch(name: &str, x: &[f32], n: usize, cols: usize) {
    let _ = RECORDER.try_with(|cell| {
        if let Some(recorder) = cell.borrow_mut().as_mut() {
            recorder.record_batch(name, x, n, cols);
        }
    });
}

/// Records one activation row for stacked expert tensor `name` and `expert`.
pub(crate) fn record_stacked(name: &str, expert: usize, x: &[f32]) {
    let _ = RECORDER.try_with(|cell| {
        if let Some(recorder) = cell.borrow_mut().as_mut() {
            recorder.record_stacked(name, expert, x);
        }
    });
}

/// True when an activation capture session is active and stacked `name` is
/// tracked.
pub(crate) fn is_stacked_wanted(name: &str) -> bool {
    RECORDER
        .try_with(|cell| {
            cell.borrow()
                .as_ref()
                .is_some_and(|recorder| recorder.is_stacked_wanted(name))
        })
        .unwrap_or(false)
}

/// True when a capture is open and stacked expert `expert` of `name` still
/// needs off-route rows.
pub(crate) fn wants_stacked_off_route(name: &str, expert: usize) -> bool {
    stacked_off_route_remaining(name, expert) > 0
}

pub(crate) fn stacked_off_route_remaining(name: &str, expert: usize) -> usize {
    RECORDER
        .try_with(|cell| {
            cell.borrow()
                .as_ref()
                .map_or(0, |r| r.stacked_off_route_remaining(name, expert))
        })
        .unwrap_or(0)
}

/// True when an activation capture session is active and `name` is tracked.
pub fn is_wanted(name: &str) -> bool {
    RECORDER
        .try_with(|cell| {
            cell.borrow()
                .as_ref()
                .is_some_and(|recorder| recorder.is_wanted(name))
        })
        .unwrap_or(false)
}

/// True when an activation capture session is active on this thread.
pub fn is_active() -> bool {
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

/// Disk-spooled routed activations for one input stream.
///
/// Rows are stored sequentially as little-endian `f32` values so peak capture
/// RAM stays O(1) across arbitrarily many layers; callers fold them into one
/// [`SecondMoment`] or [`HessianFactor`] at a time on demand.
#[derive(Clone, Debug)]
pub struct SpooledMoments {
    /// Temporary file containing `[rows * cols]` little-endian `f32` values.
    pub path: PathBuf,
    /// Input width.
    pub cols: usize,
    /// Total routed rows spooled.
    pub rows: u64,
    /// Per-column mean square `sum(x_c^2) / rows` over all routed rows.
    pub col_mean_sq: Vec<f32>,
}

impl SpooledMoments {
    /// Streams the spooled rows into a [`SecondMoment`]. When `apply_fwht64` is
    /// true, applies [`mcf::rht64_forward_slice_in_place`] to each row before
    /// accumulation so `H' = (1/T) (X D H_64)^T (X D H_64)` is built directly
    /// without transforming a dense `cols x cols` matrix afterward.
    pub fn to_second_moment(&self, apply_fwht64: bool) -> std::io::Result<SecondMoment> {
        let mut moment = SecondMoment::new(self.cols);
        if self.rows == 0 || self.cols == 0 {
            return Ok(moment);
        }
        let file = File::open(&self.path)?;
        let mut reader = BufReader::with_capacity(256 * 1024, file);
        let row_bytes = self
            .cols
            .checked_mul(4)
            .ok_or_else(|| std::io::Error::other("spooled row size overflow"))?;
        let chunk_rows = mcf::SECOND_MOMENT_BATCH.min(self.rows as usize).max(1);
        let mut raw = vec![0u8; chunk_rows * row_bytes];
        let mut row_buf = vec![0.0f32; self.cols];
        let mut remaining = self.rows as usize;
        while remaining > 0 {
            let take = remaining.min(chunk_rows);
            let need = take * row_bytes;
            reader.read_exact(&mut raw[..need])?;
            for row_raw in raw[..need].chunks_exact(row_bytes) {
                for (dst, &src) in row_buf.iter_mut().zip(row_raw.as_chunks::<4>().0) {
                    *dst = f32::from_le_bytes(src);
                }
                if apply_fwht64 {
                    mcf::rht64_forward_slice_in_place(&mut row_buf);
                }
                moment.push(&row_buf);
            }
            remaining -= take;
        }
        Ok(moment)
    }

    /// Streams the spooled rows into the dense symmetric `mean(x x^T)` matrix.
    pub fn to_hessian(&self) -> std::io::Result<Vec<f32>> {
        Ok(self.to_second_moment(false)?.mean())
    }

    /// Streams the spooled rows directly into a [`HessianFactor`], reusing the
    /// `SecondMoment` buffer in place so peak RAM stays `O(cols^2)` for one
    /// layer at a time.
    pub fn to_hessian_factor(
        &self,
        damp: f64,
        act_order: bool,
        apply_fwht64: bool,
    ) -> Result<HessianFactor, Box<dyn std::error::Error + Send + Sync>> {
        let moment = self.to_second_moment(apply_fwht64)?;
        let effective_act_order = if apply_fwht64 { false } else { act_order };
        Ok(HessianFactor::from_second_moment(
            moment,
            damp,
            effective_act_order,
        )?)
    }
}

/// Everything a finished session recorded.
#[derive(Clone, Debug, Default)]
pub struct Captured {
    tensors: HashMap<String, CapturedTensor>,
    /// Per tensor; tensors that read the same input share one value.
    moments: HashMap<String, Arc<CapturedMoments>>,
    /// Disk-spooled activations when captured with [`MomentCapture::Spool`].
    spooled_moments: HashMap<String, Arc<SpooledMoments>>,
    spool_error: Option<String>,
    stacked: HashMap<String, CapturedStacked>,
}

impl Captured {
    /// The activations captured for `name`, if any.
    pub fn get(&self, name: &str) -> Option<&CapturedTensor> {
        self.tensors.get(name)
    }

    /// The second moment of `name`'s input, when the session kept in-memory moments.
    /// Tensors that read the same input return the same `Arc`.
    pub fn moments(&self, name: &str) -> Option<&Arc<CapturedMoments>> {
        self.moments.get(name)
    }

    /// The disk-spooled activations of `name`'s input, when captured with
    /// [`MomentCapture::Spool`]. Tensors that read the same input return the
    /// same `Arc`.
    pub fn spooled_moments(&self, name: &str) -> Option<&Arc<SpooledMoments>> {
        self.spooled_moments.get(name)
    }

    /// Names of all tensors with disk-spooled moments, sorted.
    pub fn spooled_moment_names(&self) -> Vec<&str> {
        let mut names: Vec<&str> = self.spooled_moments.keys().map(String::as_str).collect();
        names.sort_unstable();
        names
    }

    /// First I/O error encountered while writing activation spools, if any.
    pub fn spool_error(&self) -> Option<&str> {
        self.spool_error.as_deref()
    }

    /// The stacked expert capture for `name`, if any.
    pub fn stacked(&self, name: &str) -> Option<&CapturedStacked> {
        self.stacked.get(name)
    }

    /// Names of stacked tensors with any recorded state, sorted.
    pub fn stacked_names(&self) -> Vec<&str> {
        let mut names: Vec<&str> = self.stacked.keys().map(String::as_str).collect();
        names.sort_unstable();
        names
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
    #[test]
    fn stacked_capture_records_routed_off_route_pooled_and_packed_moments() {
        let cols = 8usize;
        let experts = 4usize;
        let rows_per_expert = 3usize;
        let gate = StackedTapSpec {
            name: "gate_up".to_string(),
            experts,
            cols,
            rows_per_expert,
            moment_mode: StackedMomentMode::PooledHessian,
        };
        let down = StackedTapSpec {
            name: "down".to_string(),
            experts,
            cols,
            rows_per_expert,
            moment_mode: StackedMomentMode::PerExpertHessian,
        };
        let session = begin_with_stacked(&[], &[gate, down], 8, false);
        let x = |t: usize| -> Vec<f32> {
            (0..cols)
                .map(|c| ((t + 1) as f32) * 0.1 + c as f32)
                .collect()
        };
        let y = |v: f32| -> Vec<f32> { (0..cols).map(|c| v + c as f32 * 0.5).collect() };
        let mut routed_gate: Vec<Vec<f32>> = Vec::new();
        let mut routed_down: Vec<Vec<f32>> = Vec::new();
        for t in 0..7 {
            let expert = t % 2;
            let xt = x(t);
            let dt = y(t as f32 * 0.25);
            routed_gate.push(xt.clone());
            routed_down.push(dt.clone());
            record_stacked("gate_up", expert, &xt);
            record_stacked("down", expert, &dt);
        }
        {
            let _tier = OffRoute::begin();
            for k in 0..5 {
                let yt = y(10.0 + k as f32);
                assert_eq!(wants_stacked_off_route("gate_up", 2), k < rows_per_expert);
                record_stacked("gate_up", 2, &yt);
                record_stacked("down", 2, &yt);
            }
            // Expert 3 is only offered a few off-route rows.
            record_stacked("gate_up", 3, &y(20.0));
            record_stacked("down", 3, &y(20.0));
        }
        // Expert 2 becomes routed after off-route rows: routed stats replace them.
        let late = y(99.0);
        routed_gate.push(late.clone());
        routed_down.push(late.clone());
        record_stacked("gate_up", 2, &late);
        record_stacked("down", 2, &late);
        let captured = session.finish();
        let gate_cap = captured.stacked("gate_up").expect("gate capture");
        let down_cap = captured.stacked("down").expect("down capture");
        assert_eq!(gate_cap.experts, experts);
        assert_eq!(gate_cap.cols, cols);
        assert_eq!(gate_cap.routed_calls(0), 4);
        assert_eq!(gate_cap.routed_calls(1), 3);
        assert_eq!(gate_cap.routed_calls(2), 1);
        assert_eq!(gate_cap.routed_calls(3), 0);
        assert_eq!(gate_cap.routed_rows(0).len(), rows_per_expert * cols);
        assert!(!gate_cap.routed_rows(1).is_empty());
        assert!(gate_cap.off_route_rows(2).len() <= rows_per_expert * cols);
        assert_eq!(
            gate_cap.off_route_rows(3).len(),
            cols,
            "off-route rows are bounded first-come"
        );
        assert!(
            !wants_stacked_off_route("gate_up", 3),
            "the session ended after finish"
        );
        // Pooled Hessian equals the mean outer product of every routed row.
        let pooled = gate_cap.pooled_h.as_ref().expect("pooled H");
        let n = routed_gate.len() as f32;
        for i in 0..cols {
            for j in 0..cols {
                let want: f32 = routed_gate.iter().map(|row| row[i] * row[j]).sum::<f32>() / n;
                let got = pooled[i * cols + j];
                assert!(
                    (got - want).abs() <= 1e-4 * want.abs().max(1.0),
                    "pooled[{i}][{j}] {got} vs {want}"
                );
            }
        }
        // Per-expert packed Hessian equals the naive dense outer product.
        let dense = down_cap.per_expert_moment(0).expect("expert 0 H");
        let routed0: Vec<&Vec<f32>> = routed_down
            .iter()
            .enumerate()
            .filter(|(t, _)| t % 2 == 0)
            .map(|(_, row)| row)
            .collect();
        let n0 = routed0.len() as f32;
        for i in 0..cols {
            for j in 0..cols {
                let want: f32 = routed0.iter().map(|row| row[i] * row[j]).sum::<f32>() / n0;
                let got = dense[i * cols + j];
                assert!(
                    (got - want).abs() <= 1e-4 * want.abs().max(1.0),
                    "packed[{i}][{j}] {got} vs {want}"
                );
            }
        }
        for i in 0..cols {
            for j in 0..cols {
                assert_eq!(dense[i * cols + j], dense[j * cols + i], "symmetric");
            }
            assert!(dense[i * cols + i] > 0.0, "positive diagonal");
        }
        // Expert 2's first routed row replaced its off-route Hessian.
        let dense2 = down_cap.per_expert_moment(2).expect("expert 2 H");
        for i in 0..cols {
            for j in 0..cols {
                let want = late[i] * late[j];
                assert!((dense2[i * cols + j] - want).abs() < 1e-4);
            }
        }
        let packed = down_cap.packed_moment(0).expect("expert 0 packed");
        assert_eq!(packed.expand(), Some(dense));
    }

    #[test]
    fn spooled_capture_matches_in_memory_moments_aliases_and_fwht() {
        let dir = std::env::temp_dir().join(format!(
            "mantle-taps-spool-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let names = vec![
            "q".to_string(),
            "k".to_string(),
            "v".to_string(),
            "down".to_string(),
        ];
        let cols = 64usize;
        let batches = [
            (
                3usize,
                (0..3 * cols)
                    .map(|i| ((i * 13 % 29) as f32 - 14.0) * 0.1)
                    .collect::<Vec<_>>(),
            ),
            (
                5usize,
                (0..5 * cols)
                    .map(|i| ((i * 17 % 31) as f32 - 15.0) * 0.1)
                    .collect::<Vec<_>>(),
            ),
        ];
        let down_batches = [
            (
                3usize,
                (0..3 * cols)
                    .map(|i| ((i * 7 % 23) as f32 - 11.0) * 0.1)
                    .collect::<Vec<_>>(),
            ),
            (
                5usize,
                (0..5 * cols)
                    .map(|i| ((i * 19 % 37) as f32 - 18.0) * 0.1)
                    .collect::<Vec<_>>(),
            ),
        ];
        let v_diverge: Vec<f32> = (0..5 * cols)
            .map(|i| ((i * 11 % 19) as f32 - 9.0) * 0.1)
            .collect();

        let run = |mode: MomentCapture, rows: usize| {
            let session = begin_with_moment_capture(&names, &[], rows, mode);
            for (bi, ((n, x), (dn, dx))) in batches.iter().zip(&down_batches).enumerate() {
                record_batch("q", x, *n, cols);
                record_batch("k", x, *n, cols);
                if bi == 0 {
                    record_batch("v", x, *n, cols);
                } else {
                    record_batch("v", &v_diverge, *n, cols);
                }
                record_batch("down", dx, *dn, cols);
            }
            session.finish()
        };

        let mem = run(MomentCapture::InMemory, 4);
        let spooled = run(MomentCapture::Spool(dir.clone()), 0);
        assert!(
            spooled.spool_error().is_none(),
            "unexpected spool error: {:?}",
            spooled.spool_error()
        );
        assert!(
            spooled.get("q").is_none(),
            "rows=0 should skip reservoir storage"
        );

        let sq = spooled.spooled_moments("q").expect("q spool");
        let sk = spooled.spooled_moments("k").expect("k spool");
        let sv = spooled.spooled_moments("v").expect("v spool");
        let sd = spooled.spooled_moments("down").expect("down spool");
        assert!(Arc::ptr_eq(sq, sk), "q and k must share one spool file");
        assert!(
            !Arc::ptr_eq(sq, sv),
            "divergent v must split into its own spool file"
        );
        assert!(!Arc::ptr_eq(sq, sd));

        for name in &names {
            let want = mem.moments(name).expect("mem moment");
            let sp = spooled.spooled_moments(name).expect("spool moment");
            assert_eq!(sp.rows, want.rows, "{name} row count");
            assert_eq!(sp.cols, want.cols, "{name} col count");
            let got_h = sp.to_hessian().expect("to_hessian");
            let max_diff = got_h
                .iter()
                .zip(&want.h)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff < 1e-6, "{name} H diverged by {max_diff}");
            for c in 0..cols {
                let want_diag = want.h[c * cols + c];
                let got_diag = sp.col_mean_sq[c];
                assert!(
                    (got_diag - want_diag).abs() < 1e-5,
                    "{name} col_mean_sq[{c}]: {got_diag} vs {want_diag}"
                );
            }
            // Verify direct row-domain FWHT factor matches transforming H.
            let f_direct = sp
                .to_hessian_factor(mcf::DEFAULT_DAMP, false, true)
                .expect("fwht factor");
            let h_fwht = mcf::transform_hessian_fwht64(&want.h, cols).expect("fwht H");
            let f_ref = HessianFactor::from_hessian(&h_fwht, cols, mcf::DEFAULT_DAMP, false)
                .expect("ref factor");
            let diag_diff = f_direct
                .diag()
                .iter()
                .zip(f_ref.diag())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(diag_diff < 1e-5, "{name} fwht diag diverged by {diag_diff}");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}
