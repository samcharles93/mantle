//! Per-operation GPU timing, for `mantle run --profile` and `mantle bench --profile`.
//!
//! A [`Span`] wraps one operation. When profiling is on it records a CUDA event
//! on the stream before and after the operation and keeps both in a pool; when
//! the phase ends and the stream has drained, every pair is resolved to a device
//! time and added to the [`Aggregate`]. Nothing synchronises per operation, so
//! the timing does not change what the GPU overlaps. When profiling is off a
//! span is one `Option` test plus the NVTX range it always opened.
//!
//! Spans nest. A span's time excludes the spans opened inside it, so an outer
//! span can stand for a block and its leaves for the kernels that make it up
//! without double counting.
//!
//! The arithmetic lives in [`table`] and is tested without a device.

mod table;

pub use table::{Aggregate, Attributes, Compute, Cost, DeviceLimits, Op, Stage};

use std::cell::RefCell;
use std::rc::Rc;
use std::time::Instant;

use crate::{Cuda, CudaError, check, ffi, nvtx};

/// One recorded operation, waiting for its events to resolve.
struct Record {
    op: Op,
    cost: Cost,
    begin: ffi::CudaEvent,
    end: Option<ffi::CudaEvent>,
    /// Recorded between an activation quantise and the GEMM that follows it,
    /// inside the batched launchers.
    split: Option<ffi::CudaEvent>,
    split_cost: Option<Cost>,
    armed: bool,
    parent: Option<usize>,
}

#[derive(Default)]
struct State {
    free: Vec<ffi::CudaEvent>,
    records: Vec<Record>,
    /// Indices of the spans currently open, innermost last.
    stack: Vec<usize>,
    /// How many stage guards are open; only the outermost one times a phase.
    depth: u32,
    stage: Option<Stage>,
    started: Option<Instant>,
    tokens: usize,
}

impl State {
    fn event(&mut self) -> Option<ffi::CudaEvent> {
        if let Some(event) = self.free.pop() {
            return Some(event);
        }
        let mut event: ffi::CudaEvent = std::ptr::null_mut();
        // SAFETY: `event` is a valid out-parameter.
        let code = unsafe { ffi::cudaEventCreate(&mut event) };
        (code == ffi::CUDA_SUCCESS).then_some(event)
    }
}

/// The recorder one [`Cuda`] owns when profiling is on.
pub(crate) struct Recorder {
    stream: ffi::CudaStream,
    state: RefCell<State>,
    aggregate: RefCell<Aggregate>,
}

impl Recorder {
    pub(crate) fn new(stream: ffi::CudaStream) -> Result<Rc<Self>, CudaError> {
        Ok(Rc::new(Self {
            stream,
            state: RefCell::new(State::default()),
            aggregate: RefCell::new(Aggregate::new(query_limits()?)),
        }))
    }

    fn record_event(&self, event: ffi::CudaEvent) {
        // SAFETY: the event and the stream are live; a failed record only
        // loses that sample.
        unsafe { ffi::cudaEventRecord(event, self.stream) };
    }

    fn start(&self, op: Op, cost: Cost) -> Option<usize> {
        let mut state = self.state.borrow_mut();
        state.stage?;
        let begin = state.event()?;
        self.record_event(begin);
        let index = state.records.len();
        let parent = state.stack.last().copied();
        state.records.push(Record {
            op,
            cost,
            begin,
            end: None,
            split: None,
            split_cost: None,
            armed: false,
            parent,
        });
        state.stack.push(index);
        Some(index)
    }

    fn arm_split(&self, index: usize, cost: Cost) {
        let mut state = self.state.borrow_mut();
        let Some(event) = state.event() else { return };
        let record = &mut state.records[index];
        record.split = Some(event);
        record.split_cost = Some(cost);
        record.armed = true;
        // SAFETY: the event is live until the stage resolves.
        unsafe { ffi::mantleCudaProfileArmSplit(event) };
    }

    fn finish(&self, index: usize) {
        let mut state = self.state.borrow_mut();
        if state.records[index].armed {
            // SAFETY: pairs the arm in `arm_split`.
            let taken = unsafe { ffi::mantleCudaProfileDisarmSplit() } != 0;
            let record = &mut state.records[index];
            record.armed = false;
            if !taken {
                let unused = record.split.take();
                record.split_cost = None;
                if let Some(event) = unused {
                    state.free.push(event);
                }
            }
        }
        if let Some(end) = state.event() {
            self.record_event(end);
            state.records[index].end = Some(end);
        }
        state.stack.pop();
    }

    fn begin_stage(&self, stage: Stage, tokens: usize) {
        let mut state = self.state.borrow_mut();
        state.depth += 1;
        if state.depth > 1 {
            return;
        }
        // Earlier work, such as the weight upload, must not land in this phase.
        // SAFETY: the stream is live.
        unsafe { ffi::cudaStreamSynchronize(self.stream) };
        state.stage = Some(stage);
        state.tokens = tokens;
        state.started = Some(Instant::now());
    }

    fn set_stage_tokens(&self, tokens: usize) {
        let mut state = self.state.borrow_mut();
        if state.depth == 1 {
            state.tokens = tokens;
        }
    }

    /// Ends the outermost stage: drains the stream, then turns every record
    /// into a sample.
    fn end_stage(&self) {
        let mut state = self.state.borrow_mut();
        state.depth = state.depth.saturating_sub(1);
        if state.depth > 0 {
            return;
        }
        // SAFETY: the stream is live. Every event is complete after this.
        unsafe { ffi::cudaStreamSynchronize(self.stream) };
        let (Some(stage), Some(started)) = (state.stage.take(), state.started.take()) else {
            return;
        };
        let wall = started.elapsed().as_secs_f64();
        let records = std::mem::take(&mut state.records);
        state.stack.clear();

        let elapsed = |start: ffi::CudaEvent, end: ffi::CudaEvent| -> f64 {
            let mut ms = 0.0f32;
            // SAFETY: both events were recorded and have completed.
            let code = unsafe { ffi::cudaEventElapsedTime(&mut ms, start, end) };
            if code == ffi::CUDA_SUCCESS {
                f64::from(ms) / 1e3
            } else {
                0.0
            }
        };
        let totals: Vec<f64> = records
            .iter()
            .map(|r| r.end.map_or(0.0, |end| elapsed(r.begin, end)))
            .collect();
        let mut nested = vec![0.0f64; records.len()];
        for (index, record) in records.iter().enumerate() {
            if let Some(parent) = record.parent {
                nested[parent] += totals[index];
            }
        }
        let mut aggregate = self.aggregate.borrow_mut();
        for (index, record) in records.iter().enumerate() {
            if record.end.is_some() {
                let mut own = totals[index] - nested[index];
                if let (Some(split), Some(cost)) = (record.split, record.split_cost) {
                    let quantise = elapsed(record.begin, split);
                    aggregate.record(stage, Op::QuantizeActivations, quantise, cost);
                    own -= quantise;
                }
                aggregate.record(stage, record.op, own.max(0.0), record.cost);
            }
        }
        aggregate.finish_stage(stage, wall, state.tokens);
        for record in records {
            state.free.push(record.begin);
            state.free.extend(record.end);
            state.free.extend(record.split);
        }
    }

    /// Clears accumulated samples when no stage is open, recycling any pending
    /// events back to the free pool while preserving device limits and flags.
    pub(crate) fn reset(&self) {
        let mut state = self.state.borrow_mut();
        if state.depth > 0 {
            return;
        }
        if !state.records.is_empty() {
            // SAFETY: stream is live; ensure pending events finish before reuse.
            unsafe { ffi::cudaStreamSynchronize(self.stream) };
            let records = std::mem::take(&mut state.records);
            for record in records {
                if record.armed {
                    // SAFETY: pairs the arm in `arm_split`.
                    unsafe { ffi::mantleCudaProfileDisarmSplit() };
                }
                state.free.push(record.begin);
                state.free.extend(record.end);
                state.free.extend(record.split);
            }
        }
        state.stack.clear();
        state.stage = None;
        state.started = None;
        state.tokens = 0;
        self.aggregate.borrow_mut().reset();
    }
}

impl Drop for Recorder {
    fn drop(&mut self) {
        let state = self.state.get_mut();
        let pending = state
            .records
            .iter()
            .flat_map(|r| [Some(r.begin), r.end, r.split])
            .flatten();
        for event in state.free.iter().copied().chain(pending) {
            // SAFETY: each event was created by this recorder and is destroyed once.
            unsafe { ffi::cudaEventDestroy(event) };
        }
    }
}

fn query_limits() -> Result<DeviceLimits, CudaError> {
    let mut device = 0i32;
    // SAFETY: `device` is a valid out-parameter.
    check(unsafe { ffi::cudaGetDevice(&mut device) }, "cudaGetDevice")?;
    let attribute = |attr: i32| -> Result<i32, CudaError> {
        let mut value = 0i32;
        // SAFETY: `value` is a valid out-parameter.
        check(
            unsafe { ffi::cudaDeviceGetAttribute(&mut value, attr, device) },
            "cudaDeviceGetAttribute",
        )?;
        Ok(value)
    };
    Ok(DeviceLimits::from_attributes(Attributes {
        sm_count: attribute(ffi::CUDA_DEV_ATTR_MULTIPROCESSOR_COUNT)?,
        sm_clock_khz: attribute(ffi::CUDA_DEV_ATTR_CLOCK_RATE)?,
        memory_clock_khz: attribute(ffi::CUDA_DEV_ATTR_MEMORY_CLOCK_RATE)?,
        bus_width_bits: attribute(ffi::CUDA_DEV_ATTR_GLOBAL_MEMORY_BUS_WIDTH)?,
        major: attribute(ffi::CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MAJOR)?,
        minor: attribute(ffi::CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MINOR)?,
    }))
}

/// A way to read the table after the model has moved into a generator.
#[derive(Clone)]
pub struct ProfileHandle(pub(crate) Rc<Recorder>);

impl ProfileHandle {
    /// The table for everything recorded since the last [`reset`](Self::reset).
    pub fn report(&self) -> String {
        self.0.aggregate.borrow().render()
    }

    /// A copy of the aggregate, for callers that want the numbers.
    pub fn aggregate(&self) -> Aggregate {
        self.0.aggregate.borrow().clone()
    }

    /// Drops what was recorded, so a warm-up or earlier chat turn does not count.
    pub fn reset(&self) {
        self.0.reset();
    }

    /// Records whether CUDA graph replay was requested but suppressed by profiling.
    pub(crate) fn set_graph_replay_suppressed(&self, suppressed: bool) {
        self.0
            .aggregate
            .borrow_mut()
            .set_graph_replay_suppressed(suppressed);
    }
}

/// One timed operation. Dropping it closes the span and its NVTX range.
pub(crate) struct Span<'a> {
    cuda: &'a Cuda,
    index: Option<usize>,
    _range: nvtx::Range,
}

impl<'a> Span<'a> {
    /// Opens a span for `op`. `cost` runs only while profiling, and `label`
    /// only when an NVTX consumer is attached.
    pub(crate) fn new(
        cuda: &'a Cuda,
        op: Op,
        cost: impl FnOnce() -> Cost,
        label: impl FnOnce() -> String,
    ) -> Self {
        let index = match &cuda.profiler {
            Some(recorder) => recorder.start(op, cost()),
            None => None,
        };
        Self {
            cuda,
            index,
            _range: nvtx::Range::new(label),
        }
    }

    /// Asks the next batched launch that quantises its activations to mark the
    /// boundary, so the quantise and the GEMM are timed as two rows. `cost` is
    /// the quantise's.
    pub(crate) fn split_quantize(&self, cost: impl FnOnce() -> Cost) {
        if let (Some(index), Some(recorder)) = (self.index, &self.cuda.profiler) {
            recorder.arm_split(index, cost());
        }
    }
}

impl Drop for Span<'_> {
    fn drop(&mut self) {
        if let (Some(index), Some(recorder)) = (self.index, &self.cuda.profiler) {
            recorder.finish(index);
        }
    }
}

/// Times one pass of a phase. Dropping it drains the stream and resolves the
/// spans, so it must outlive every span of the pass.
pub(crate) struct StageGuard(Option<Rc<Recorder>>);

impl StageGuard {
    pub(crate) fn new(cuda: &Cuda, stage: Stage, tokens: usize) -> Self {
        let recorder = cuda.profiler.clone();
        if let Some(recorder) = &recorder {
            recorder.begin_stage(stage, tokens);
        }
        Self(recorder)
    }

    /// Updates the token count attributed to the outermost open stage, for
    /// speculative decode rounds whose emitted token count is known only after
    /// verification.
    pub(crate) fn set_tokens(&self, tokens: usize) {
        if let Some(recorder) = &self.0 {
            recorder.set_stage_tokens(tokens);
        }
    }
}

impl Drop for StageGuard {
    fn drop(&mut self) {
        if let Some(recorder) = &self.0 {
            recorder.end_stage();
        }
    }
}

/// `let _span = span!(cuda, Op::Rope, Cost::traffic(n), "L{layer} rope");`
/// opens a timed span and an NVTX range until the end of the scope. The cost
/// is evaluated only when profiling and the label only when a profiler is
/// attached.
macro_rules! span {
    ($cuda:expr, $op:expr, $cost:expr, $($arg:tt)*) => {
        $crate::profile::Span::new($cuda, $op, || $cost, || format!($($arg)*))
    };
}
pub(crate) use span;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DeviceBuffer, add_vectors_n};

    fn device() -> Option<Cuda> {
        match Cuda::new() {
            Ok(cuda) => Some(cuda),
            Err(error) if error.is_unavailable() => {
                mantle_testkit::skip!("skipping profile test: {error}");
                None
            }
            Err(error) => panic!("CUDA device exists but initialization failed: {error}"),
        }
    }

    fn adds(cuda: &Cuda, dst: &mut DeviceBuffer, src: &DeviceBuffer, n: usize, times: usize) {
        for _ in 0..times {
            add_vectors_n(cuda, dst, src, n).expect("add");
        }
    }

    #[test]
    fn nested_spans_split_time_and_fit_in_the_wall() {
        let _gpu = mantle_testkit::gpu_lock();
        let Some(cuda) = device() else { return };
        let cuda = cuda.with_profiler().expect("profiler");
        let handle = cuda.profile_handle().expect("handle");
        let n = 1 << 22;
        let mut dst = cuda.alloc_f32(n).expect("alloc");
        let src = cuda.alloc_f32(n).expect("alloc");

        // Outside a stage nothing is recorded.
        drop(span!(&cuda, Op::Embed, Cost::traffic(0), "outside"));
        assert!(handle.aggregate().is_empty());

        {
            let _stage = StageGuard::new(&cuda, Stage::Decode, 1);
            let outer = span!(&cuda, Op::Recurrent, Cost::traffic(0), "outer");
            adds(&cuda, &mut dst, &src, n, 2);
            {
                let _inner = span!(&cuda, Op::Residual, Cost::traffic(3 * 4 * n), "inner");
                adds(&cuda, &mut dst, &src, n, 40);
            }
            drop(outer);
            let _second = span!(&cuda, Op::Residual, Cost::traffic(3 * 4 * n), "second");
            adds(&cuda, &mut dst, &src, n, 5);
        }

        let table = handle.aggregate();
        assert_eq!(table.calls(Stage::Decode, Op::Recurrent), 1);
        assert_eq!(table.calls(Stage::Decode, Op::Residual), 2);
        let outer = table.seconds(Stage::Decode, Op::Recurrent);
        let residual = table.seconds(Stage::Decode, Op::Residual);
        // 40 + 5 adds inside the residual spans against 2 in the outer one.
        assert!(
            residual > 4.0 * outer,
            "the outer span kept {outer} s that belong to the inner one ({residual} s)"
        );
        let timed = table.timed_seconds(Stage::Decode);
        let wall = table.wall_seconds(Stage::Decode);
        assert!(
            timed > 0.0 && timed <= wall,
            "timed {timed} s, wall {wall} s"
        );
        let text = handle.report();
        assert!(text.contains("Decode: 1 pass, 1 tokens"), "{text}");
        assert!(text.contains("untimed gap"), "{text}");

        handle.reset();
        assert!(handle.aggregate().is_empty());
    }

    #[test]
    fn a_stage_inside_a_stage_belongs_to_the_outer_one() {
        let _gpu = mantle_testkit::gpu_lock();
        let Some(cuda) = device() else { return };
        let cuda = cuda.with_profiler().expect("profiler");
        let handle = cuda.profile_handle().expect("handle");
        let mut dst = cuda.alloc_f32(1024).expect("alloc");
        let src = cuda.alloc_f32(1024).expect("alloc");
        {
            let _prefill = StageGuard::new(&cuda, Stage::Prefill, 8);
            {
                let _decode = StageGuard::new(&cuda, Stage::Decode, 1);
                let _span = span!(&cuda, Op::Residual, Cost::traffic(0), "fallback token");
                adds(&cuda, &mut dst, &src, 1024, 1);
            }
        }
        let table = handle.aggregate();
        assert_eq!(table.calls(Stage::Prefill, Op::Residual), 1);
        assert_eq!(table.calls(Stage::Decode, Op::Residual), 0);
        assert!(!handle.report().contains("Decode:"));
    }

    #[test]
    fn spans_do_nothing_without_a_profiler() {
        let _gpu = mantle_testkit::gpu_lock();
        let Some(cuda) = device() else { return };
        assert!(cuda.profile_handle().is_none());
        let evaluated = std::cell::Cell::new(false);
        {
            let _stage = StageGuard::new(&cuda, Stage::Decode, 1);
            let _span = Span::new(
                &cuda,
                Op::Embed,
                || {
                    evaluated.set(true);
                    Cost::traffic(0)
                },
                String::new,
            );
        }
        assert!(!evaluated.get(), "the cost is only computed when profiling");
    }

    #[test]
    fn stage_guard_set_tokens_updates_outermost_token_count() {
        let _gpu = mantle_testkit::gpu_lock();
        let Some(cuda) = device() else { return };
        let cuda = cuda.with_profiler().expect("profiler");
        let handle = cuda.profile_handle().expect("handle");
        let mut dst = cuda.alloc_f32(1024).expect("alloc");
        let src = cuda.alloc_f32(1024).expect("alloc");
        {
            let outer = StageGuard::new(&cuda, Stage::Decode, 0);
            {
                let inner = StageGuard::new(&cuda, Stage::Decode, 1);
                inner.set_tokens(99);
            }
            let _span = span!(&cuda, Op::SidecarDraft, Cost::traffic(0), "draft");
            adds(&cuda, &mut dst, &src, 1024, 1);
            outer.set_tokens(4);
        }
        let text = handle.report();
        assert!(text.contains("Decode: 1 pass, 4 tokens"), "{text}");
        assert!(text.contains("sidecar draft"), "{text}");
    }
}
