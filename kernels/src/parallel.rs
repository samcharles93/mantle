//! Row-parallel wrappers around the single-threaded kernels.
//!
//! Rows are independent and each kernel writes only its own row, so splitting
//! the row range cannot change any result. These wrappers are what the decode
//! and prefill loops call; the serial kernels remain the reference and handle
//! small work, where a thread handoff costs more than it saves.
//!
//! `rayon` is used for its persistent pool: decode issues thousands of matvecs
//! per second, so spawning scoped threads per call would dominate the runtime.

use crate::gemm::quant_act::{QuantOutputs, quantize_activation_blocks};
use crate::quant::{
    BLOCK, DecodedWeights, Nq4PlanesRef, Q8Weights, QuantVec, WScales, fill_nq4_planes,
};
use crate::{bf16, cpu, quant};
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, Once, OnceLock};
use std::time::Instant;

static BATCH_WORKER_TIMING: AtomicBool = AtomicBool::new(false);
static BATCH_WORKER_NANOS: AtomicU64 = AtomicU64::new(0);

/// Enables or disables worker-side kernel timing inside
/// [`quant_matvec_decoded_batch`].
pub fn set_batch_worker_timing(enabled: bool) {
    BATCH_WORKER_TIMING.store(enabled, Ordering::Relaxed);
}

/// Resets and returns the accumulated worker kernel nanoseconds across all
/// pool threads, together with the active pool thread count.
pub fn take_batch_worker_nanos() -> (u64, usize) {
    init();
    (
        BATCH_WORKER_NANOS.swap(0, Ordering::Relaxed),
        rayon::current_num_threads().max(1),
    )
}

/// Below this many multiply-accumulate operations a single thread is faster.
pub const MIN_WORK: usize = 1 << 18;

/// Build the global pool once, capped at physical cores.
///
/// On a hybrid CPU with SMT, the logical count is larger than the physical
/// count and the extra siblings contend for caches. Measured on the
/// i5-12500H: 12 threads beat 16 by 15 to 25% on both matvec kernels.
///
/// Call this before any other rayon use if you want the cap applied; the
/// first rayon call otherwise fixes the pool size.
pub fn init() {
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        let logical = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let threads = pool_threads(logical, cpu::physical_cores());
        #[cfg_attr(
            not(all(target_os = "android", target_arch = "aarch64")),
            allow(unused_mut)
        )]
        let mut builder = rayon::ThreadPoolBuilder::new().num_threads(threads);
        #[cfg(all(target_os = "android", target_arch = "aarch64"))]
        if let Some(perf_ids) = cpu::performance_cpu_ids()
            && perf_ids.len() < logical
        {
            cpu::pin_current_thread(&perf_ids);
            builder = builder.start_handler(move |_| cpu::pin_current_thread(&perf_ids));
        }
        // An error means rayon's global pool already exists; keep its size.
        let _ = builder.build_global();
    });
}

/// The pool size `init` asks for: physical cores when the platform reports them,
/// never more than the logical count the affinity mask allows.
///
/// Split out because the pool itself is process-global: a test that read
/// `rayon::current_num_threads()` would pass or fail depending on which test
/// touched rayon first.
fn pool_threads(logical: usize, physical: Option<usize>) -> usize {
    physical.unwrap_or(logical).clamp(1, logical.max(1))
}

fn workers_for(rows: usize) -> usize {
    let hw = rayon::current_num_threads().max(1);
    hw.min(rows).max(1)
}

/// BF16 matvec split across the row range.
pub fn bf16_matvec(dst: &mut [f32], raw: &[u16], stride: usize, cols: usize, x: &[f32]) {
    let rows = dst.len();
    if rows < 2 || rows.saturating_mul(cols) < MIN_WORK {
        return bf16::matvec(dst, raw, stride, cols, x);
    }
    assert!(x.len() >= cols, "activation shorter than cols");
    assert!(stride >= cols, "stride shorter than cols");
    assert!(
        raw.len() >= (rows - 1) * stride + cols,
        "weight buffer too small"
    );

    // Oversplit so work stealing can balance P-cores and E-cores. Equal static
    // chunks leave the fast cores idle while the slow ones finish, which cost
    // about a third of the speedup on an Alder Lake hybrid.
    init();
    let per = rows.div_ceil(workers_for(rows) * 4);
    dst.par_chunks_mut(per).enumerate().for_each(|(i, out)| {
        let r0 = i * per;
        let end = r0 + out.len();
        let sub = &raw[r0 * stride..(end - 1) * stride + cols];
        bf16::matvec(out, sub, stride, cols, x);
    });
}

/// F32 matvec split across the row range; each row is computed exactly as
/// [`crate::f32::matvec`] computes it, so the split does not change results.
pub fn f32_matvec(dst: &mut [f32], w: &[f32], stride: usize, cols: usize, x: &[f32]) {
    let rows = dst.len();
    if rows < 2 || rows.saturating_mul(cols) < MIN_WORK {
        return crate::f32::matvec(dst, w, stride, cols, x);
    }
    assert!(stride >= cols, "stride shorter than cols");
    assert!(
        w.len() >= (rows - 1) * stride + cols,
        "weight buffer too small"
    );
    init();
    let per = rows.div_ceil(workers_for(rows) * 4);
    dst.par_chunks_mut(per).enumerate().for_each(|(i, out)| {
        let r0 = i * per;
        let end = r0 + out.len();
        crate::f32::matvec(
            out,
            &w[r0 * stride..(end - 1) * stride + cols],
            stride,
            cols,
            x,
        );
    });
}

/// Quantized cached matvec split across the row range.
pub fn quant_matvec(
    dst: &mut [f32],
    q: &[i8],
    w_scales: WScales<'_>,
    blocks_per_row: usize,
    x: &QuantVec<'_>,
    cols: usize,
) {
    assert!(
        q.len() >= dst.len() * blocks_per_row * BLOCK,
        "quant cache too short"
    );
    assert!(
        w_scales.len() >= dst.len() * blocks_per_row,
        "weight scales too short"
    );
    quant_matvec_rows(dst, blocks_per_row, cols, |out, r0| {
        quant::matvec_cached(
            out,
            &q[r0 * blocks_per_row * BLOCK..],
            w_scales.offset(r0 * blocks_per_row),
            blocks_per_row,
            x,
            cols,
        );
    });
}

/// On-disk `q8` matvec split across the row range.
pub fn quant_matvec_raw_q8(
    dst: &mut [f32],
    w: &Q8Weights<'_>,
    blocks_per_row: usize,
    x: &QuantVec<'_>,
    cols: usize,
) {
    quant_matvec_rows(dst, blocks_per_row, cols, |out, r0| {
        quant::matvec_raw_q8(
            out,
            &w.slice_rows(r0, blocks_per_row),
            blocks_per_row,
            x,
            cols,
        );
    });
}

/// Builds `nq4`/`aq4` activation byte planes inside thread-local scratch so
/// decode matvecs avoid per-call heap allocations while staying safe under
/// nested Rayon work-stealing.
fn with_nq4_planes<R>(
    wants_planes: bool,
    x: &QuantVec<'_>,
    blocks_per_row: usize,
    f: impl FnOnce(Option<Nq4PlanesRef<'_>>) -> R,
) -> R {
    if !wants_planes {
        return f(None);
    }
    let need = quant::nq4_planes_bytes(blocks_per_row);
    if need == 0 {
        return f(None);
    }
    thread_local! {
        static NQ4_PLANES: std::cell::Cell<Vec<u8>> = const { std::cell::Cell::new(Vec::new()) };
    }
    struct PlanesGuard(Vec<u8>);
    impl Drop for PlanesGuard {
        fn drop(&mut self) {
            let buf = std::mem::take(&mut self.0);
            let _ = NQ4_PLANES.try_with(|cell| {
                let prev = cell.take();
                cell.set(if buf.capacity() >= prev.capacity() {
                    buf
                } else {
                    prev
                });
            });
        }
    }
    let mut guard = PlanesGuard(NQ4_PLANES.with(std::cell::Cell::take));
    if guard.0.len() < need {
        guard.0.resize(need, 0);
    }
    let planes_ref = fill_nq4_planes(&mut guard.0[..need], x, blocks_per_row);
    f(planes_ref)
}

/// On-disk `k6` or `nq4` matvec split across the row range.
pub fn quant_matvec_decoded(
    dst: &mut [f32],
    w: &DecodedWeights<'_>,
    blocks_per_row: usize,
    x: &QuantVec<'_>,
    cols: usize,
) {
    // Every row chunk reads the same activation, so split it once here.
    with_nq4_planes(w.wants_planes(), x, blocks_per_row, |planes_ref| {
        quant_matvec_rows(dst, blocks_per_row, cols, |out, r0| {
            w.slice_rows(r0, blocks_per_row).matvec_prepared(
                out,
                blocks_per_row,
                x,
                cols,
                planes_ref,
            );
        });
    });
}

fn quant_matvec_rows<F>(dst: &mut [f32], blocks_per_row: usize, cols: usize, run: F)
where
    F: Fn(&mut [f32], usize) + Sync,
{
    let rows = dst.len();
    if rows < 2 || rows.saturating_mul(cols) < MIN_WORK {
        return run(dst, 0);
    }
    assert!(blocks_per_row > 0, "blocks_per_row must be positive");
    assert_eq!(
        cols,
        blocks_per_row * BLOCK,
        "fused quant path needs whole 32-element blocks"
    );

    init();
    let per = rows.div_ceil(workers_for(rows) * 4);
    dst.par_chunks_mut(per).enumerate().for_each(|(i, out)| {
        run(out, i * per);
    });
}

/// One pool dispatch over the row ranges of `N` dense BF16 matrices that share
/// the activation `x`.
///
/// Rows are independent and each destination slice disjoint, so a chunk belongs
/// to exactly one matrix and the split cannot change a result: every row is
/// computed by the same kernel with the same order as
/// [`bf16_matvec`]. Fusing saves the per-call pool handoff and keeps `x` hot.
pub fn bf16_matvec_group<const N: usize>(
    dst: [&mut [f32]; N],
    raw: [&[u16]; N],
    stride: usize,
    cols: usize,
    x: &[f32],
) {
    let total: usize = dst.iter().map(|d| d.len()).sum();
    if N < 2 || total.saturating_mul(cols) < MIN_WORK {
        for ((out, w), _) in dst.into_iter().zip(raw).zip(0..N) {
            bf16::matvec(out, w, stride, cols, x);
        }
        return;
    }
    init();
    let per = total.div_ceil(workers_for(total) * 4).max(1);
    let mut jobs = Vec::with_capacity(total.div_ceil(per) + N);
    for (out, w) in dst.into_iter().zip(raw) {
        for (i, chunk) in out.chunks_mut(per).enumerate() {
            jobs.push((w, chunk, i * per));
        }
    }
    jobs.into_par_iter().for_each(|(w, out, r0)| {
        let sub = &w[r0 * stride..(r0 + out.len() - 1) * stride + cols];
        bf16::matvec(out, sub, stride, cols, x);
    });
}

/// [`quant_matvec`] over `N` matrices that share one quantized activation, with
/// one pool dispatch. Same reasoning as [`bf16_matvec_group`].
pub fn quant_matvec_group<const N: usize>(
    dst: [&mut [f32]; N],
    q: [&[i8]; N],
    w_scales: [WScales<'_>; N],
    blocks_per_row: usize,
    x: &QuantVec<'_>,
    cols: usize,
) {
    quant_matvec_group_with(
        dst,
        blocks_per_row,
        cols,
        |idx, r0| (q[idx], w_scales[idx], r0),
        |(qr, sr, r0), out| {
            quant::matvec_cached(
                out,
                &qr[r0 * cols..],
                sr.offset(r0 * blocks_per_row),
                blocks_per_row,
                x,
                cols,
            );
        },
    );
}

/// [`quant_matvec_raw_q8`] over `N` matrices that share one quantized
/// activation, with one pool dispatch.
pub fn quant_matvec_raw_q8_group<const N: usize>(
    dst: [&mut [f32]; N],
    w: [Q8Weights<'_>; N],
    blocks_per_row: usize,
    x: &QuantVec<'_>,
    cols: usize,
) {
    quant_matvec_group_with(
        dst,
        blocks_per_row,
        cols,
        |idx, r0| w[idx].slice_rows(r0, blocks_per_row),
        |sub, out| quant::matvec_raw_q8(out, &sub, blocks_per_row, x, cols),
    );
}

/// [`quant_matvec_decoded`] over `N` matrices that share one quantized
/// activation.
pub fn quant_matvec_decoded_group<const N: usize>(
    dst: [&mut [f32]; N],
    w: [DecodedWeights<'_>; N],
    blocks_per_row: usize,
    x: &QuantVec<'_>,
    cols: usize,
) {
    let wants = w.iter().any(DecodedWeights::wants_planes);
    with_nq4_planes(wants, x, blocks_per_row, |planes_ref| {
        quant_matvec_group_with(
            dst,
            blocks_per_row,
            cols,
            |idx, r0| w[idx].slice_rows(r0, blocks_per_row),
            |sub, out| sub.matvec_prepared(out, blocks_per_row, x, cols, planes_ref),
        );
    });
}

/// One slot in a [`quant_matvec_decoded_batch`] call: its starting weight rows,
/// its quantized activation, and optional pre-built `nq4` byte planes.
#[derive(Clone, Copy, Debug)]
pub struct DecodedMatvecSlot<'a> {
    pub weights: DecodedWeights<'a>,
    pub x: QuantVec<'a>,
    pub planes: Option<Nq4PlanesRef<'a>>,
}

/// Evaluates `slots.len()` decoded quantized matvecs (`rows` rows each) in one
/// pool dispatch into a contiguous `dst` buffer (`slots.len() * rows`).
///
/// Each row runs [`DecodedWeights::matvec_prepared`] on the same weight slice
/// and activation as [`quant_matvec_decoded`], so every output bit matches
/// calling [`quant_matvec_decoded`] per slot without allocating a job vector.
pub fn quant_matvec_decoded_batch(
    dst: &mut [f32],
    rows: usize,
    blocks_per_row: usize,
    cols: usize,
    slots: &[DecodedMatvecSlot<'_>],
) {
    let k = slots.len();
    assert_eq!(dst.len(), k * rows, "batched dst length mismatch");
    assert!(blocks_per_row > 0, "blocks_per_row must be positive");
    assert_eq!(
        cols,
        blocks_per_row * BLOCK,
        "fused quant path needs whole 32-element blocks"
    );
    let total = dst.len();
    if total == 0 {
        return;
    }
    if total < 2 || total.saturating_mul(cols) < MIN_WORK {
        for (slot, out) in slots.iter().zip(dst.chunks_mut(rows)) {
            slot.weights
                .matvec_prepared(out, blocks_per_row, &slot.x, cols, slot.planes);
        }
        return;
    }
    init();
    let time_workers = BATCH_WORKER_TIMING.load(Ordering::Relaxed);
    let per = total.div_ceil(workers_for(total) * 4).max(1);
    dst.par_chunks_mut(per)
        .enumerate()
        .for_each(|(chunk_idx, mut out)| {
            let started = time_workers.then(Instant::now);
            let mut pos = chunk_idx * per;
            while !out.is_empty() {
                let slot_idx = pos / rows;
                let r0 = pos % rows;
                let take = out.len().min(rows - r0);
                let (head, tail) = out.split_at_mut(take);
                let slot = &slots[slot_idx];
                slot.weights.slice_rows(r0, blocks_per_row).matvec_prepared(
                    head,
                    blocks_per_row,
                    &slot.x,
                    cols,
                    slot.planes,
                );
                pos += take;
                out = tail;
            }
            if let Some(t0) = started {
                BATCH_WORKER_NANOS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
        });
}

/// Maximum active routed slots in one [`moe_fused_schedule`] or
/// [`moe_fused_decoded_batch`] call.
pub const MAX_FUSED_MOE_SLOTS: usize = 64;

/// Per-slot decoded weight slices for [`moe_fused_decoded_batch`].
#[derive(Clone, Copy, Debug)]
pub struct FusedMoeSlotWeights<'a> {
    /// The `gu_rows` gate/up rows, or only the `width` gate rows when `up` is
    /// set.
    pub gate_up: DecodedWeights<'a>,
    /// An expert stored as separate gate and up matrices: its `width` up rows,
    /// which follow the gate rows as the second half of the gate/up output.
    pub up: Option<DecodedWeights<'a>>,
    pub down: DecodedWeights<'a>,
}

impl FusedMoeSlotWeights<'_> {
    /// Rows `r0..r0 + out.len()` of the slot's gate/up output, splitting a
    /// chunk that crosses from the gate rows into separate up rows.
    fn gate_up_rows(&self, out: &mut [f32], r0: usize, spec: &FusedMoeSpec<'_>) {
        let run = |w: &DecodedWeights<'_>, row: usize, dst: &mut [f32]| {
            if !dst.is_empty() {
                w.slice_rows(row, spec.gu_bpr).matvec_prepared(
                    dst,
                    spec.gu_bpr,
                    &spec.gu_qx,
                    spec.gu_cols,
                    spec.gu_planes,
                );
            }
        };
        let Some(up) = &self.up else {
            run(&self.gate_up, r0, out);
            return;
        };
        let split = spec.width.saturating_sub(r0).min(out.len());
        let (gate, up_rows) = out.split_at_mut(split);
        run(&self.gate_up, r0, gate);
        run(up, (r0 + split).saturating_sub(spec.width), up_rows);
    }
}

/// Layer geometry and prepared `gate_up` input for [`moe_fused_decoded_batch`].
pub struct FusedMoeSpec<'a> {
    pub gu_rows: usize,
    pub gu_bpr: usize,
    pub gu_cols: usize,
    pub gu_qx: QuantVec<'a>,
    pub gu_planes: Option<Nq4PlanesRef<'a>>,
    pub width: usize,
    pub dn_rows: usize,
    pub dn_bpr: usize,
    pub dn_cols: usize,
    pub dn_plane_bytes: usize,
}

/// Caller-owned scratch buffers across all `k` slots for [`moe_fused_decoded_batch`].
pub struct FusedMoeBuffers<'a> {
    pub gate_up: &'a mut [f32],
    pub act: &'a mut [f32],
    pub down_q16: &'a mut [i16],
    pub down_scales: &'a mut [f32],
    pub dn_planes: &'a mut [u8],
    pub expert_out: &'a mut [f32],
}

/// Raw pointer wrapper for disjoint per-slot / per-chunk slices inside
/// [`moe_fused_schedule`], where atomic tickets partition mutable regions and
/// `AcqRel`/`Release`-`Acquire` fences order stage handoffs.
pub struct DisjointPtr<T>(pub *mut T);

// SAFETY: only constructed around disjoint per-slot / per-chunk buffers
// synchronized by [`moe_fused_schedule`]'s atomic tickets and fences.
unsafe impl<T: Send> Send for DisjointPtr<T> {}
unsafe impl<T: Send> Sync for DisjointPtr<T> {}

impl<T> Clone for DisjointPtr<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for DisjointPtr<T> {}

impl<T> DisjointPtr<T> {
    /// # Safety
    /// Caller upholds bounds and exclusive ownership of `[offset..offset+len]`.
    #[inline]
    pub unsafe fn slice_mut<'a>(self, offset: usize, len: usize) -> &'a mut [T] {
        // SAFETY: caller upholds bounds and exclusive ownership of `[offset..offset+len]`.
        unsafe { std::slice::from_raw_parts_mut(self.0.add(offset), len) }
    }

    /// # Safety
    /// Caller upholds bounds and absence of concurrent writers on `[offset..offset+len]`.
    #[inline]
    pub unsafe fn slice_ref<'a>(self, offset: usize, len: usize) -> &'a [T] {
        // SAFETY: caller upholds bounds and absence of concurrent writers on `[offset..offset+len]`.
        unsafe { std::slice::from_raw_parts(self.0.add(offset), len) }
    }

    /// # Safety
    /// Caller upholds in-bounds pointer arithmetic and synchronization across workers.
    #[inline]
    pub unsafe fn ptr_add(self, offset: usize) -> *mut T {
        // SAFETY: caller upholds in-bounds pointer arithmetic.
        unsafe { self.0.add(offset) }
    }
}

/// Runs a two-stage lock-free MoE batch on the persistent worker pool:
/// workers claim `gate_up` row chunks (`run_gu(slot, r0, len)`), the worker
/// finishing a slot's final chunk immediately runs `finish_slot(slot)` while
/// its output is hot in L1 and publishes `slot` into the `down` ring, and
/// workers claim `down` row chunks (`run_dn(slot, r0, len)`) without waiting
/// at a global barrier.
pub fn moe_fused_schedule<FG, FF, FD>(
    k: usize,
    gu_rows: usize,
    dn_rows: usize,
    total_macs: usize,
    run_gu: FG,
    finish_slot: FF,
    run_dn: FD,
) where
    FG: Fn(usize, usize, usize) + Sync,
    FF: Fn(usize) + Sync,
    FD: Fn(usize, usize, usize) + Sync,
{
    if k == 0 {
        return;
    }
    assert!(
        k <= MAX_FUSED_MOE_SLOTS,
        "active slots exceed MAX_FUSED_MOE_SLOTS"
    );
    assert!(gu_rows > 0 && dn_rows > 0);
    if total_macs < MIN_WORK {
        for s in 0..k {
            run_gu(s, 0, gu_rows);
            finish_slot(s);
            run_dn(s, 0, dn_rows);
        }
        return;
    }

    init();
    let threads = rayon::current_num_threads().max(1);
    let time_workers = BATCH_WORKER_TIMING.load(Ordering::Relaxed);
    let target_chunks = (threads * 16).max(k);
    let gu_align = if gu_rows >= 8 { 8 } else { 4 };
    let gu_chunk_rows = ((k * gu_rows).div_ceil(target_chunks).div_ceil(gu_align) * gu_align)
        .clamp(gu_align.min(gu_rows), gu_rows);
    let gu_chunks_per_slot = gu_rows.div_ceil(gu_chunk_rows).max(1);
    let total_gu = k * gu_chunks_per_slot;

    let dn_align = if dn_rows >= 8 { 8 } else { 4 };
    let dn_chunk_rows = ((k * dn_rows).div_ceil(target_chunks).div_ceil(dn_align) * dn_align)
        .clamp(dn_align.min(dn_rows), dn_rows);
    let dn_chunks_per_slot = dn_rows.div_ceil(dn_chunk_rows).max(1);
    let total_dn = k * dn_chunks_per_slot;

    let gu_next = AtomicUsize::new(0);
    let gu_rem: [AtomicUsize; MAX_FUSED_MOE_SLOTS] =
        std::array::from_fn(|_| AtomicUsize::new(gu_chunks_per_slot));
    let dn_ring: [AtomicUsize; MAX_FUSED_MOE_SLOTS] =
        std::array::from_fn(|_| AtomicUsize::new(usize::MAX));
    let dn_published = AtomicUsize::new(0);
    let dn_cursor = AtomicUsize::new(0);

    run_on_moe_pool(threads, || {
        let started = time_workers.then(Instant::now);
        loop {
            let ticket = gu_next.fetch_add(1, Ordering::Relaxed);
            if ticket >= total_gu {
                break;
            }
            let s = ticket / gu_chunks_per_slot;
            let c = ticket % gu_chunks_per_slot;
            let r0 = c * gu_chunk_rows;
            let len = (gu_rows - r0).min(gu_chunk_rows);
            run_gu(s, r0, len);

            if gu_rem[s].fetch_sub(1, Ordering::AcqRel) == 1 {
                finish_slot(s);
                let pos = dn_published.fetch_add(1, Ordering::Relaxed);
                dn_ring[pos].store(s, Ordering::Release);
            }
        }

        loop {
            let ticket = dn_cursor.fetch_add(1, Ordering::Relaxed);
            if ticket >= total_dn {
                break;
            }
            let ring_pos = ticket / dn_chunks_per_slot;
            let c = ticket % dn_chunks_per_slot;
            let mut spins = 0u32;
            let mut s = dn_ring[ring_pos].load(Ordering::Acquire);
            while s == usize::MAX {
                if spins < 64 {
                    std::hint::spin_loop();
                    spins += 1;
                } else {
                    std::thread::yield_now();
                }
                s = dn_ring[ring_pos].load(Ordering::Acquire);
            }
            let r0 = c * dn_chunk_rows;
            let len = (dn_rows - r0).min(dn_chunk_rows);
            run_dn(s, r0, len);
        }

        if let Some(t0) = started {
            BATCH_WORKER_NANOS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    });
}

/// Evaluates `gate_up`, gated activation, `down` input quantisation + plane
/// build, and `down` across `slots.len()` routed experts in a single Rayon
/// dispatch with lock-free per-expert pipelining.
///
/// The worker that finishes the final `gate_up` row-chunk of slot `s`
/// immediately activates and quantises slot `s` while its `gate_up` output is
/// warm in L1 cache and publishes `s` into `dn_ring`, so fast cores begin
/// `down` chunks of completed experts without waiting at a global barrier.
/// Every row and element executes the exact same arithmetic as the two-stage
/// path, preserving bit-identity.
pub fn moe_fused_decoded_batch<A>(
    spec: &FusedMoeSpec<'_>,
    slots: &[FusedMoeSlotWeights<'_>],
    bufs: FusedMoeBuffers<'_>,
    activate_slot: A,
) where
    A: Fn(&mut [f32], &[f32]) + Sync,
{
    let k = slots.len();
    if k == 0 {
        return;
    }
    assert!(
        k <= MAX_FUSED_MOE_SLOTS,
        "active slots exceed MAX_FUSED_MOE_SLOTS"
    );
    assert!(spec.gu_rows > 0 && spec.width > 0 && spec.dn_rows > 0);
    assert!(spec.gu_bpr > 0 && spec.gu_cols == spec.gu_bpr * BLOCK);
    assert!(spec.dn_bpr > 0 && spec.dn_cols == spec.dn_bpr * BLOCK);
    let dn_n16 = spec.dn_bpr * BLOCK;
    assert!(bufs.gate_up.len() >= k * spec.gu_rows);
    assert!(bufs.act.len() >= k * spec.width);
    assert!(bufs.down_q16.len() >= k * dn_n16);
    assert!(bufs.down_scales.len() >= k * spec.dn_bpr);
    assert!(bufs.dn_planes.len() >= k * spec.dn_plane_bytes);
    assert!(bufs.expert_out.len() >= k * spec.dn_rows);

    let total_macs = k
        .saturating_mul(spec.gu_rows)
        .saturating_mul(spec.gu_cols)
        .saturating_add(k.saturating_mul(spec.dn_rows).saturating_mul(spec.dn_cols));

    let gu_ptr = DisjointPtr(bufs.gate_up.as_mut_ptr());
    let act_ptr = DisjointPtr(bufs.act.as_mut_ptr());
    let q16_ptr = DisjointPtr(bufs.down_q16.as_mut_ptr());
    let sc_ptr = DisjointPtr(bufs.down_scales.as_mut_ptr());
    let pl_ptr = DisjointPtr(bufs.dn_planes.as_mut_ptr());
    let out_ptr = DisjointPtr(bufs.expert_out.as_mut_ptr());

    moe_fused_schedule(
        k,
        spec.gu_rows,
        spec.dn_rows,
        total_macs,
        |s, r0, len| {
            // SAFETY: `(s, r0..r0+len)` is uniquely assigned by `moe_fused_schedule`.
            let gu_chunk = unsafe { gu_ptr.slice_mut(s * spec.gu_rows + r0, len) };
            slots[s].gate_up_rows(gu_chunk, r0, spec);
        },
        |s| {
            // SAFETY: all `gate_up` chunks for slot `s` finished before this call.
            unsafe {
                let gu_s = gu_ptr.slice_ref(s * spec.gu_rows, spec.gu_rows);
                let act_s = act_ptr.slice_mut(s * spec.width, spec.width);
                activate_slot(act_s, gu_s);
                if slots[s].down.wants_rht64() {
                    crate::quant::rht64_forward_in_place(act_s);
                }
                let q16_s = q16_ptr.slice_mut(s * dn_n16, dn_n16);
                let sc_s = sc_ptr.slice_mut(s * spec.dn_bpr, spec.dn_bpr);
                quantize_activation_blocks(
                    act_s,
                    spec.dn_bpr,
                    sc_s,
                    QuantOutputs {
                        q16: Some(q16_s),
                        ..Default::default()
                    },
                );
                if spec.dn_plane_bytes > 0 {
                    let qx = QuantVec {
                        q16: q16_s,
                        scales: sc_s,
                    };
                    let pl_s = pl_ptr.slice_mut(s * spec.dn_plane_bytes, spec.dn_plane_bytes);
                    let _ = fill_nq4_planes(pl_s, &qx, spec.dn_bpr);
                }
            }
        },
        |s, r0, len| {
            // SAFETY: `finish_slot(s)` published slot `s` before `run_dn` runs.
            unsafe {
                let q16_s = q16_ptr.slice_ref(s * dn_n16, dn_n16);
                let sc_s = sc_ptr.slice_ref(s * spec.dn_bpr, spec.dn_bpr);
                let qx = QuantVec {
                    q16: q16_s,
                    scales: sc_s,
                };
                let planes = if spec.dn_plane_bytes > 0 {
                    quant::nq4_planes_ref(
                        pl_ptr.slice_ref(s * spec.dn_plane_bytes, spec.dn_plane_bytes),
                        spec.dn_bpr,
                    )
                } else {
                    None
                };
                let out_chunk = out_ptr.slice_mut(s * spec.dn_rows + r0, len);
                slots[s].down.slice_rows(r0, spec.dn_bpr).matvec_prepared(
                    out_chunk,
                    spec.dn_bpr,
                    &qx,
                    spec.dn_cols,
                    planes,
                );
            }
        },
    );
}

fn moe_spin_us() -> u64 {
    static SPIN_US: OnceLock<u64> = OnceLock::new();
    *SPIN_US.get_or_init(|| {
        std::env::var("MANTLE_MOE_SPIN_US")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(0)
    })
}

struct MoeJobSlot {
    invoke: unsafe fn(*const ()),
    data: *const (),
    panic: Mutex<Option<Box<dyn std::any::Any + Send>>>,
}

// SAFETY: `invoke` and `data` point to a stack-pinned `F: Fn() + Sync` for the
// duration of one synchronous `run_on_moe_pool` call; workers only read them
// between `gen` Acquire and `done` Release.
unsafe impl Send for MoeJobSlot {}
unsafe impl Sync for MoeJobSlot {}

struct MoeWorkerPool {
    workers: usize,
    run_lock: Mutex<()>,
    generation: AtomicU64,
    done: AtomicUsize,
    parked: AtomicUsize,
    job: AtomicPtr<MoeJobSlot>,
    park_lock: Mutex<()>,
    park_cv: Condvar,
    spin_us: u64,
    prewake_seq: AtomicU64,
    spin_armed: AtomicU64,
}

struct LeakedMoePool(&'static MoeWorkerPool);

fn moe_pool(threads: usize) -> &'static MoeWorkerPool {
    static POOL: OnceLock<LeakedMoePool> = OnceLock::new();
    POOL.get_or_init(|| {
        let spin_us = moe_spin_us();
        let workers = threads.saturating_sub(1);
        let pool = Box::leak(Box::new(MoeWorkerPool {
            workers,
            run_lock: Mutex::new(()),
            generation: AtomicU64::new(0),
            done: AtomicUsize::new(0),
            parked: AtomicUsize::new(0),
            job: AtomicPtr::new(std::ptr::null_mut()),
            park_lock: Mutex::new(()),
            park_cv: Condvar::new(),
            spin_us,
            prewake_seq: AtomicU64::new(0),
            spin_armed: AtomicU64::new(0),
        }));
        for id in 0..workers {
            let p: &'static MoeWorkerPool = pool;
            std::thread::Builder::new()
                .name(format!("mantle-moe-{id}"))
                .spawn(move || p.worker_loop())
                .expect("spawn mantle-moe worker");
        }
        LeakedMoePool(pool)
    })
    .0
}

/// Initializes the global thread pool and returns the worker count to use for
/// up to `max_workers` parallel tasks.
pub fn moe_pool_threads(max_workers: usize) -> usize {
    init();
    rayon::current_num_threads().max(1).min(max_workers).max(1)
}

/// Wakes parked MoE worker threads ahead of an imminent dispatch (e.g. while
/// waiting on a D2H copy) so wakeup latency overlaps with device transfer.
pub fn prewake_moe_pool() {
    if std::env::var_os("MANTLE_MOE_USE_RAYON").is_some() {
        return;
    }
    init();
    let threads = rayon::current_num_threads().max(1);
    if threads <= 1 {
        return;
    }
    moe_pool(threads).prewake();
}

impl MoeWorkerPool {
    fn prewake(&self) {
        if self.workers == 0 {
            return;
        }
        let seq = self.prewake_seq.fetch_add(1, Ordering::Relaxed) + 1;
        self.spin_armed.store(seq, Ordering::SeqCst);
        if self.parked.load(Ordering::SeqCst) > 0 {
            let _guard = self.park_lock.lock().expect("moe park lock");
            self.park_cv.notify_all();
        }
    }

    fn worker_loop(&self) {
        let mut my_gen = 0u64;
        loop {
            let mut cur_gen = self.generation.load(Ordering::Acquire);
            while cur_gen == my_gen {
                let armed_seq = self.spin_armed.load(Ordering::Acquire);
                let budget_us = if armed_seq != 0 {
                    self.spin_us.max(250)
                } else {
                    self.spin_us
                };
                if budget_us > 0 {
                    let start = Instant::now();
                    let mut spins = 0u32;
                    loop {
                        cur_gen = self.generation.load(Ordering::Acquire);
                        if cur_gen != my_gen {
                            break;
                        }
                        std::hint::spin_loop();
                        spins += 1;
                        if spins.is_multiple_of(64) {
                            let cur_budget = if self.spin_armed.load(Ordering::Relaxed) != 0 {
                                self.spin_us.max(250)
                            } else {
                                self.spin_us
                            };
                            if start.elapsed().as_micros() as u64 >= cur_budget {
                                if armed_seq != 0 {
                                    let _ = self.spin_armed.compare_exchange(
                                        armed_seq,
                                        0,
                                        Ordering::AcqRel,
                                        Ordering::Relaxed,
                                    );
                                }
                                break;
                            }
                        }
                    }
                }
                if cur_gen == my_gen {
                    self.parked.fetch_add(1, Ordering::SeqCst);
                    let mut guard = self.park_lock.lock().expect("moe park lock");
                    loop {
                        cur_gen = self.generation.load(Ordering::Acquire);
                        if cur_gen != my_gen || self.spin_armed.load(Ordering::Acquire) != 0 {
                            break;
                        }
                        guard = self.park_cv.wait(guard).expect("moe park wait");
                    }
                    drop(guard);
                    self.parked.fetch_sub(1, Ordering::Relaxed);
                }
            }
            my_gen = cur_gen;
            let slot = self.job.load(Ordering::Acquire);
            if !slot.is_null() {
                // SAFETY: `slot` points to a live `MoeJobSlot` on the caller's
                // stack until `self.done` reaches `self.workers`.
                let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
                    let s = &*slot;
                    (s.invoke)(s.data);
                }));
                if let Err(payload) = res {
                    // SAFETY: `slot` stays alive until `self.done` reaches `self.workers`.
                    let s = unsafe { &*slot };
                    let mut guard = s.panic.lock().unwrap_or_else(|e| e.into_inner());
                    if guard.is_none() {
                        *guard = Some(payload);
                    }
                }
            }
            self.done.fetch_add(1, Ordering::Release);
        }
    }

    fn run<F: Fn() + Sync>(&self, f: &F) {
        if self.workers == 0 {
            f();
            return;
        }
        let _run_guard = self.run_lock.lock().expect("moe run lock");
        unsafe fn call<F: Fn() + Sync>(ptr: *const ()) {
            // SAFETY: `ptr` is `&F` valid for the synchronous `run` call.
            unsafe { (&*(ptr.cast::<F>()))() }
        }
        let mut slot = MoeJobSlot {
            invoke: call::<F>,
            data: (f as *const F).cast(),
            panic: Mutex::new(None),
        };
        self.spin_armed.store(0, Ordering::Release);
        self.done.store(0, Ordering::Release);
        self.job.store(&raw mut slot, Ordering::Release);
        self.generation.fetch_add(1, Ordering::SeqCst);
        if self.parked.load(Ordering::SeqCst) > 0 {
            let _guard = self.park_lock.lock().expect("moe park lock");
            self.park_cv.notify_all();
        }
        let caller_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
        while self.done.load(Ordering::Acquire) < self.workers {
            std::hint::spin_loop();
        }
        self.job.store(std::ptr::null_mut(), Ordering::Release);
        if let Err(payload) = caller_res {
            std::panic::resume_unwind(payload);
        }
        if let Some(payload) = slot.panic.into_inner().unwrap_or_else(|e| e.into_inner()) {
            std::panic::resume_unwind(payload);
        }
    }
}

fn run_on_moe_pool<F: Fn() + Sync>(threads: usize, f: F) {
    if threads <= 1 {
        f();
        return;
    }
    if std::env::var_os("MANTLE_MOE_USE_RAYON").is_some() {
        init();
        (0..threads).into_par_iter().for_each(|_| f());
        return;
    }
    init();
    let pool_threads = rayon::current_num_threads().max(1);
    let cap = threads.min(pool_threads);
    if cap <= 1 {
        f();
        return;
    }
    if cap == pool_threads {
        moe_pool(pool_threads).run(&f);
    } else {
        // Limit active workers to `cap` while keeping `moe_pool` initialized at
        // full `pool_threads` width across calls.
        let claimed = AtomicUsize::new(0);
        moe_pool(pool_threads).run(&|| {
            if claimed.fetch_add(1, Ordering::Relaxed) < cap {
                f();
            }
        });
    }
}

/// Runs `f(idx)` for each `idx` in `0..task_count` across up to `workers`
/// persistent MoE pool threads using a lock-free ticket counter.
///
/// Falls back to inline execution when `workers <= 1 || task_count <= 1`, and
/// respects `MANTLE_MOE_USE_RAYON`.
pub fn moe_pool_for_each<F>(workers: usize, task_count: usize, f: F)
where
    F: Fn(usize) + Sync,
{
    let _ = moe_pool_try_for_each(workers, task_count, |idx| {
        f(idx);
        Ok::<(), std::convert::Infallible>(())
    });
}

/// Runs `f(idx)` for each `idx` in `0..task_count` across up to `workers`
/// persistent MoE pool threads using a lock-free ticket counter, stopping early
/// on the first error with zero locking on the happy path.
///
/// Falls back to inline execution when `workers <= 1 || task_count <= 1`, and
/// respects `MANTLE_MOE_USE_RAYON`.
pub fn moe_pool_try_for_each<E, F>(workers: usize, task_count: usize, f: F) -> Result<(), E>
where
    E: Send,
    F: Fn(usize) -> Result<(), E> + Sync,
{
    if task_count == 0 {
        return Ok(());
    }
    if workers <= 1 || task_count <= 1 {
        for idx in 0..task_count {
            f(idx)?;
        }
        return Ok(());
    }
    let active = workers.min(task_count);
    let next = AtomicUsize::new(0);
    let stop = AtomicBool::new(false);
    let first_err: Mutex<Option<E>> = Mutex::new(None);
    run_on_moe_pool(active, || {
        while !stop.load(Ordering::Relaxed) {
            let idx = next.fetch_add(1, Ordering::Relaxed);
            if idx >= task_count {
                break;
            }
            if let Err(err) = f(idx) {
                stop.store(true, Ordering::Relaxed);
                let mut guard = first_err.lock().unwrap_or_else(|e| e.into_inner());
                if guard.is_none() {
                    *guard = Some(err);
                }
                break;
            }
        }
    });
    match first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
        Some(err) => Err(err),
        None => Ok(()),
    }
}

fn quant_matvec_group_with<const N: usize, J: Send, M, F>(
    dst: [&mut [f32]; N],
    blocks_per_row: usize,
    cols: usize,
    make_job: M,
    run: F,
) where
    M: Fn(usize, usize) -> J,
    F: Fn(J, &mut [f32]) + Sync,
{
    assert!(blocks_per_row > 0, "blocks_per_row must be positive");
    assert_eq!(
        cols,
        blocks_per_row * BLOCK,
        "fused quant path needs whole 32-element blocks"
    );
    let total: usize = dst.iter().map(|d| d.len()).sum();
    if N < 2 || total.saturating_mul(cols) < MIN_WORK {
        for (idx, out) in dst.into_iter().enumerate() {
            let job = make_job(idx, 0);
            run(job, out);
        }
        return;
    }
    init();
    let per = total.div_ceil(workers_for(total) * 4).max(1);
    let mut jobs = Vec::with_capacity(total.div_ceil(per) + N);
    for (idx, out) in dst.into_iter().enumerate() {
        for (i, chunk) in out.chunks_mut(per).enumerate() {
            jobs.push((make_job(idx, i * per), chunk));
        }
    }
    jobs.into_par_iter().for_each(|(job, out)| {
        run(job, out);
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bf16_pattern(len: usize) -> Vec<u16> {
        (0..len)
            .map(|i| {
                let sign = ((i % 2) as u16) << 15;
                let exp = (120 + (i % 11) as u16) << 7;
                sign | exp | ((i % 128) as u16)
            })
            .collect()
    }

    #[test]
    fn parallel_bf16_matches_serial() {
        let rows = 256;
        let cols = 1024;
        let raw = bf16_pattern(rows * cols);
        let x: Vec<f32> = (0..cols).map(|i| (i as f32) * 0.001 - 0.5).collect();
        let mut serial = vec![0.0f32; rows];
        let mut parallel = vec![0.0f32; rows];
        bf16::matvec(&mut serial, &raw, cols, cols, &x);
        bf16_matvec(&mut parallel, &raw, cols, cols, &x);
        for (r, (a, b)) in serial.iter().zip(&parallel).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "row {r}");
        }
    }

    /// Above `MIN_WORK`, so the chunked branch runs, and the rows do not divide
    /// the chunk size evenly, so the tail path runs too.
    #[test]
    fn bf16_matvec_group_matches_separate_calls() {
        let cols = 256;
        let (rows_a, rows_b) = (1024usize, 1024usize);
        let raw_a = bf16_pattern(rows_a * cols);
        let raw_b = bf16_pattern(rows_b * cols);
        let x: Vec<f32> = (0..cols).map(|i| (i as f32) * 0.001 - 0.5).collect();

        let mut sep_a = vec![0.0f32; rows_a];
        let mut sep_b = vec![0.0f32; rows_b];
        bf16_matvec(&mut sep_a, &raw_a, cols, cols, &x);
        bf16_matvec(&mut sep_b, &raw_b, cols, cols, &x);

        let mut got_a = vec![0.0f32; rows_a];
        let mut got_b = vec![0.0f32; rows_b];
        bf16_matvec_group(
            [&mut got_a[..], &mut got_b[..]],
            [&raw_a, &raw_b],
            cols,
            cols,
            &x,
        );
        for (r, (a, b)) in sep_a.iter().zip(&got_a).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "matrix a row {r}");
        }
        for (r, (a, b)) in sep_b.iter().zip(&got_b).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "matrix b row {r}");
        }
    }

    #[test]
    fn quant_matvec_group_matches_separate_calls() {
        let bpr = 8;
        let cols = bpr * BLOCK;
        let (rows_a, rows_b) = (1024usize, 1024usize);
        let mk_q = |rows: usize| -> Vec<i8> {
            (0..rows * cols)
                .map(|i| ((i % 255) as i32 - 127) as i8)
                .collect()
        };
        let mk_s = |rows: usize| -> Vec<f32> {
            (0..rows * bpr).map(|i| 0.001 + i as f32 * 1e-6).collect()
        };
        let (qa, qb, sa, sb) = (mk_q(rows_a), mk_q(rows_b), mk_s(rows_a), mk_s(rows_b));
        let x16: Vec<i16> = (0..cols)
            .map(|i| ((i * 37 % 65535) as i32 - 32767) as i16)
            .collect();
        let xs: Vec<f32> = (0..bpr).map(|i| 0.002 + i as f32 * 1e-5).collect();
        let qx = QuantVec {
            q16: &x16,
            scales: &xs,
        };

        let mut sep_a = vec![0.0f32; rows_a];
        let mut sep_b = vec![0.0f32; rows_b];
        quant::matvec_cached(&mut sep_a, &qa, WScales::F32(&sa), bpr, &qx, cols);
        quant::matvec_cached(&mut sep_b, &qb, WScales::F32(&sb), bpr, &qx, cols);

        let mut got_a = vec![0.0f32; rows_a];
        let mut got_b = vec![0.0f32; rows_b];
        quant_matvec_group(
            [&mut got_a[..], &mut got_b[..]],
            [&qa, &qb],
            [WScales::F32(&sa), WScales::F32(&sb)],
            bpr,
            &qx,
            cols,
        );
        for (r, (a, b)) in sep_a.iter().zip(&got_a).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "matrix a row {r}");
        }
        for (r, (a, b)) in sep_b.iter().zip(&got_b).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "matrix b row {r}");
        }
    }

    #[test]
    fn parallel_quant_matches_serial() {
        let rows = 256;
        let bpr = 32;
        let cols = bpr * BLOCK;
        let q: Vec<i8> = (0..rows * cols)
            .map(|i| ((i % 255) as i32 - 127) as i8)
            .collect();
        let ws: Vec<f32> = (0..rows * bpr).map(|i| 0.001 + i as f32 * 1e-6).collect();
        let x16: Vec<i16> = (0..cols)
            .map(|i| ((i * 37 % 65535) as i32 - 32767) as i16)
            .collect();
        let xs: Vec<f32> = (0..bpr).map(|i| 0.002 + i as f32 * 1e-5).collect();
        let qx = QuantVec {
            q16: &x16,
            scales: &xs,
        };
        let mut serial = vec![0.0f32; rows];
        let mut parallel = vec![0.0f32; rows];
        quant::matvec_cached(&mut serial, &q, WScales::F32(&ws), bpr, &qx, cols);
        quant_matvec(&mut parallel, &q, WScales::F32(&ws), bpr, &qx, cols);
        for (r, (a, b)) in serial.iter().zip(&parallel).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "row {r}");
        }
    }

    #[test]
    fn quant_matvec_decoded_batch_matches_per_slot_nq4_and_tq() {
        use crate::gemm::layout::{grouped_regions, quant_layout};
        use crate::quant::{Nq4Weights, TqWeights, fill_nq4_planes, nq4_planes_bytes};

        let experts = 5usize;
        let rows = 137usize;
        let cols = 512usize;
        let bpr = cols / BLOCK;
        // `5 * 137 * 512 = 350_720 > MIN_WORK`, and 137 is prime so chunks
        // cross slot boundaries on both parallel and tail paths.
        let vals: Vec<f32> = (0..experts * rows * cols)
            .map(|i| (((i * 29 + 7) % 199) as f32 / 99.0 - 1.0) * 0.4)
            .collect();

        let (nq_dtype, nq_raw) =
            mcf::encode_nq_tensor(&vals, experts * rows, cols, 64).expect("encode nq4");
        let nq_layout =
            quant_layout(experts * rows, cols, nq_dtype, nq_raw.len()).expect("nq4 layout");
        let nq_regions =
            grouped_regions(&nq_raw, &nq_layout, experts * rows, bpr * 16).expect("nq4 regions");
        let nq_decoded = DecodedWeights::Nq4(Nq4Weights {
            data: nq_regions.data,
            scales: nq_regions.scales,
            groups_per_row: nq_regions.groups_per_row,
            blocks_per_group: nq_regions.blocks_per_group,
        });

        let (tq_dtype, tq_raw) =
            mcf::encode_tq_tensor(&vals, experts * rows, cols, 64).expect("encode tq");
        let tq_layout =
            quant_layout(experts * rows, cols, tq_dtype, tq_raw.len()).expect("tq layout");
        let supers_per_row = bpr.div_ceil(8);
        let tq_regions = grouped_regions(
            &tq_raw,
            &tq_layout,
            experts * rows,
            supers_per_row * mcf::TQ_SUPER_BYTES,
        )
        .expect("tq regions");
        let tq_decoded = DecodedWeights::Tq(TqWeights {
            data: tq_regions.data,
            scales: tq_regions.scales,
            groups_per_row: tq_regions.groups_per_row,
            blocks_per_group: tq_regions.blocks_per_group,
            supers_per_row,
        });

        let x16s: Vec<Vec<i16>> = (0..experts)
            .map(|s| {
                (0..cols)
                    .map(|i| ((((i * 37 + s * 131) % 65535) as i32) - 32767) as i16)
                    .collect()
            })
            .collect();
        let xss: Vec<Vec<f32>> = (0..experts)
            .map(|s| {
                (0..bpr)
                    .map(|i| 0.002 + (i + s * 3) as f32 * 1e-5)
                    .collect()
            })
            .collect();

        for (label, decoded) in [("nq4-64", nq_decoded), ("tq-64", tq_decoded)] {
            let plane_bytes = if decoded.wants_planes() {
                nq4_planes_bytes(bpr)
            } else {
                0
            };
            let mut planes_buf = vec![0x55u8; experts * plane_bytes];
            let mut plane_chunks = (plane_bytes > 0).then(|| planes_buf.chunks_mut(plane_bytes));
            let slots: Vec<DecodedMatvecSlot<'_>> = (0..experts)
                .map(|s| {
                    let x = QuantVec {
                        q16: &x16s[s],
                        scales: &xss[s],
                    };
                    let planes = plane_chunks
                        .as_mut()
                        .and_then(|it| fill_nq4_planes(it.next().expect("chunk"), &x, bpr));
                    DecodedMatvecSlot {
                        weights: decoded.slice_rows(s * rows, bpr),
                        x,
                        planes,
                    }
                })
                .collect();

            let mut batched = vec![0.0f32; experts * rows];
            quant_matvec_decoded_batch(&mut batched, rows, bpr, cols, &slots);

            let mut ref_out = vec![0.0f32; rows];
            for s in 0..experts {
                let w = decoded.slice_rows(s * rows, bpr);
                quant_matvec_decoded(&mut ref_out, &w, bpr, &slots[s].x, cols);
                for (r, (a, b)) in ref_out
                    .iter()
                    .zip(&batched[s * rows..(s + 1) * rows])
                    .enumerate()
                {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "{label} slot {s} row {r}: {a} vs {b}"
                    );
                }
            }
        }
    }

    /// An expert stored as separate gate and up matrices gives the same bits
    /// as the same rows stored as one gate/up matrix: chunk by chunk, including
    /// chunks that cross from the gate rows into the up rows, and through the
    /// whole fused dispatch.
    #[test]
    fn fused_moe_split_gate_up_matches_one_gate_up_matrix() {
        use crate::gemm::layout::{grouped_regions, quant_layout};
        use crate::quant::Nq4Weights;

        let (experts, width, hidden) = (4usize, 96usize, 256usize);
        let encode = |rows: usize, cols: usize, seed: usize| {
            let vals: Vec<f32> = (0..rows * cols)
                .map(|i| (((i * 29 + seed * 7) % 199) as f32 / 99.0 - 1.0) * 0.4)
                .collect();
            mcf::encode_nq_tensor(&vals, rows, cols, 32).expect("encode nq4")
        };
        fn decoded(raw: &[u8], dtype: mcf::DType, rows: usize, cols: usize) -> DecodedWeights<'_> {
            let layout = quant_layout(rows, cols, dtype, raw.len()).expect("layout");
            let r = grouped_regions(raw, &layout, rows, (cols / BLOCK) * 16).expect("regions");
            DecodedWeights::Nq4(Nq4Weights {
                data: r.data,
                scales: r.scales,
                groups_per_row: r.groups_per_row,
                blocks_per_group: r.blocks_per_group,
            })
        }
        let (gu_dtype, gu_raw) = encode(experts * 2 * width, hidden, 1);
        let (dn_dtype, dn_raw) = encode(experts * hidden, width, 2);
        let gate_up = decoded(&gu_raw, gu_dtype, experts * 2 * width, hidden);
        let down = decoded(&dn_raw, dn_dtype, experts * hidden, width);
        let (gu_bpr, dn_bpr) = (hidden / BLOCK, width / BLOCK);

        let x: Vec<f32> = (0..hidden)
            .map(|i| ((i * 13 % 41) as f32 * 0.05 - 1.0).sin())
            .collect();
        let mut q16 = vec![0i16; hidden];
        let mut scales = vec![0.0f32; gu_bpr];
        quantize_activation_blocks(
            &x,
            gu_bpr,
            &mut scales,
            QuantOutputs {
                q16: Some(&mut q16),
                ..Default::default()
            },
        );
        let spec = FusedMoeSpec {
            gu_rows: 2 * width,
            gu_bpr,
            gu_cols: hidden,
            gu_qx: QuantVec {
                q16: &q16,
                scales: &scales,
            },
            gu_planes: None,
            width,
            dn_rows: hidden,
            dn_bpr,
            dn_cols: width,
            dn_plane_bytes: 0,
        };
        let one = |e: usize| FusedMoeSlotWeights {
            gate_up: gate_up.slice_rows(e * 2 * width, gu_bpr),
            up: None,
            down: down.slice_rows(e * hidden, dn_bpr),
        };
        let split = |e: usize| FusedMoeSlotWeights {
            up: Some(gate_up.slice_rows(e * 2 * width + width, gu_bpr)),
            ..one(e)
        };

        // Chunks of 40 rows start at 0, 40 and 80; the last crosses row 96.
        for e in 0..experts {
            for r0 in (0..2 * width).step_by(40) {
                let len = 40.min(2 * width - r0);
                let (mut want, mut got) = (vec![0.0f32; len], vec![0.0f32; len]);
                one(e).gate_up_rows(&mut want, r0, &spec);
                split(e).gate_up_rows(&mut got, r0, &spec);
                let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
                assert_eq!(
                    bits(&got),
                    bits(&want),
                    "expert {e} rows {r0}..{}",
                    r0 + len
                );
            }
        }
        // The up rows really differ from the gate rows, so a split that read
        // the gate matrix twice would fail above.
        let (mut gate, mut up) = (vec![0.0f32; width], vec![0.0f32; width]);
        one(0).gate_up_rows(&mut gate, 0, &spec);
        one(0).gate_up_rows(&mut up, width, &spec);
        assert_ne!(gate, up);

        let run = |slots: &[FusedMoeSlotWeights<'_>]| {
            let k = slots.len();
            let mut gu = vec![0.0f32; k * 2 * width];
            let mut act = vec![0.0f32; k * width];
            let mut dq = vec![0i16; k * dn_bpr * BLOCK];
            let mut ds = vec![0.0f32; k * dn_bpr];
            let mut out = vec![0.0f32; k * hidden];
            moe_fused_decoded_batch(
                &spec,
                slots,
                FusedMoeBuffers {
                    gate_up: &mut gu,
                    act: &mut act,
                    down_q16: &mut dq,
                    down_scales: &mut ds,
                    dn_planes: &mut [],
                    expert_out: &mut out,
                },
                |a: &mut [f32], g: &[f32]| {
                    for (i, v) in a.iter_mut().enumerate() {
                        *v = g[i] * (g[width + i] / (1.0 + (-g[width + i]).exp()));
                    }
                },
            );
            out.iter().map(|f| f.to_bits()).collect::<Vec<_>>()
        };
        let ones: Vec<_> = (0..experts).map(one).collect();
        let splits: Vec<_> = (0..experts).map(split).collect();
        assert_eq!(run(&splits), run(&ones));
    }
}

#[cfg(test)]
mod pool_tests {
    use super::pool_threads;

    /// The pool must be capped at the physical-core count, not the logical one:
    /// SMT siblings cost on these kernels.
    #[test]
    fn the_pool_is_capped_at_physical_cores() {
        assert_eq!(pool_threads(16, Some(12)), 12, "the i5-12500H case");
        assert_eq!(pool_threads(16, None), 16, "no topology: use logical");
        assert_eq!(
            pool_threads(4, Some(12)),
            4,
            "never above the affinity mask"
        );
        assert_eq!(pool_threads(0, Some(0)), 1, "never zero");
    }

    #[test]
    fn this_host_reports_a_physical_count() {
        // A hybrid laptop has one; a container without topology may not. Either
        // is fine, but the value has to be sane.
        let logical = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        if let Some(physical) = crate::cpu::physical_cores() {
            assert!(
                physical >= 1 && physical <= logical,
                "{physical} of {logical}"
            );
            println!("this host: {physical} physical, {logical} logical");
        }
    }

    #[test]
    fn prewake_disarms_and_reparks_when_no_job_follows() {
        use std::sync::atomic::Ordering;
        use std::time::{Duration, Instant};

        super::init();
        let threads = rayon::current_num_threads().max(1);
        if threads <= 1 {
            return;
        }
        let pool = super::moe_pool(threads);
        let _guard = pool.run_lock.lock().expect("moe run lock");
        let before = pool.prewake_seq.load(Ordering::Acquire);
        pool.prewake();
        assert!(pool.prewake_seq.load(Ordering::Acquire) > before);
        let deadline = Instant::now() + Duration::from_millis(250);
        while Instant::now() < deadline {
            if pool.spin_armed.load(Ordering::Acquire) == 0
                && pool.parked.load(Ordering::Acquire) == pool.workers
            {
                return;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        panic!(
            "prewake left workers spinning without a job: spin_armed={}, parked={}/{}",
            pool.spin_armed.load(Ordering::Acquire),
            pool.parked.load(Ordering::Acquire),
            pool.workers
        );
    }

    #[test]
    fn moe_pool_threads_clamps_to_pool_size() {
        super::init();
        let hw = rayon::current_num_threads().max(1);
        assert_eq!(super::moe_pool_threads(0), 1);
        assert_eq!(super::moe_pool_threads(1), 1);
        assert_eq!(super::moe_pool_threads(usize::MAX), hw);
        if hw >= 2 {
            assert_eq!(super::moe_pool_threads(2), 2);
        }
    }

    #[test]
    fn moe_pool_for_each_covers_all_items_once() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let max_w = super::moe_pool_threads(64);
        for &workers in &[1usize, 2, max_w] {
            for &task_count in &[0usize, 1, 2, 7, 64, 513] {
                let seen: Vec<AtomicUsize> = (0..task_count).map(|_| AtomicUsize::new(0)).collect();
                super::moe_pool_for_each(workers, task_count, |idx| {
                    seen[idx].fetch_add(1, Ordering::Relaxed);
                });
                for (idx, count) in seen.iter().enumerate() {
                    assert_eq!(
                        count.load(Ordering::Relaxed),
                        1,
                        "workers={workers} task_count={task_count} idx={idx}"
                    );
                }
            }
        }
    }

    #[test]
    fn moe_pool_try_for_each_propagates_errors_and_happy_path() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        // Empty and single-item paths.
        assert_eq!(
            super::moe_pool_try_for_each(4, 0, |_| Err::<(), usize>(99)),
            Ok(())
        );
        assert_eq!(
            super::moe_pool_try_for_each(4, 1, |idx| Ok::<(), usize>(()).map(|_| {
                let _ = idx;
            })),
            Ok(())
        );
        assert_eq!(super::moe_pool_try_for_each(4, 1, Err::<(), usize>), Err(0));

        // Happy path visits every index exactly once.
        let task_count = 128usize;
        let seen: Vec<AtomicUsize> = (0..task_count).map(|_| AtomicUsize::new(0)).collect();
        let workers = super::moe_pool_threads(task_count);
        let res: Result<(), usize> = super::moe_pool_try_for_each(workers, task_count, |idx| {
            seen[idx].fetch_add(1, Ordering::Relaxed);
            Ok(())
        });
        assert_eq!(res, Ok(()));
        for (idx, count) in seen.iter().enumerate() {
            assert_eq!(count.load(Ordering::Relaxed), 1, "idx={idx}");
        }

        // Error path stops and surfaces a failing item's error.
        let ran = AtomicUsize::new(0);
        let err = super::moe_pool_try_for_each(workers, 256, |idx| {
            ran.fetch_add(1, Ordering::Relaxed);
            if idx >= 11 { Err(idx) } else { Ok(()) }
        })
        .expect_err("expected failure");
        assert!((11..256).contains(&err), "unexpected error index {err}");
        assert!(ran.load(Ordering::Relaxed) <= 256);
    }
}
