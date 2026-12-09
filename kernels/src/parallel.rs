//! Row-parallel wrappers around the single-threaded kernels.
//!
//! Rows are independent and each kernel writes only its own row, so splitting
//! the row range cannot change any result. These wrappers are what the decode
//! and prefill loops call; the serial kernels remain the reference and handle
//! small work, where a thread handoff costs more than it saves.
//!
//! `rayon` is used for its persistent pool: decode issues thousands of matvecs
//! per second, so spawning scoped threads per call would dominate the runtime.

use crate::quant::{BLOCK, DecodedWeights, Nq4Planes, Nq4PlanesRef, QuantVec, WScales};
use crate::{bf16, cpu, quant};
use rayon::prelude::*;
use std::sync::Once;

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

/// On-disk `k6` or `nq4` matvec split across the row range.
pub fn quant_matvec_decoded(
    dst: &mut [f32],
    w: &DecodedWeights<'_>,
    blocks_per_row: usize,
    x: &QuantVec<'_>,
    cols: usize,
) {
    // Every row chunk reads the same activation, so split it once here.
    let planes = if w.wants_planes() {
        quant::nq4_planes(x, blocks_per_row)
    } else {
        None
    };
    let planes_ref = planes.as_ref().map(Nq4Planes::as_ref_planes);
    quant_matvec_rows(dst, blocks_per_row, cols, |out, r0| {
        w.slice_rows(r0, blocks_per_row)
            .matvec_prepared(out, blocks_per_row, x, cols, planes_ref);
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

/// [`quant_matvec_decoded`] over `N` matrices that share one quantized
/// activation.
pub fn quant_matvec_decoded_group<const N: usize>(
    dst: [&mut [f32]; N],
    w: [DecodedWeights<'_>; N],
    blocks_per_row: usize,
    x: &QuantVec<'_>,
    cols: usize,
) {
    let planes = if w.iter().any(DecodedWeights::wants_planes) {
        quant::nq4_planes(x, blocks_per_row)
    } else {
        None
    };
    let planes_ref = planes.as_ref().map(Nq4Planes::as_ref_planes);
    quant_matvec_group_with(
        dst,
        blocks_per_row,
        cols,
        |idx, r0| w[idx].slice_rows(r0, blocks_per_row),
        |sub, out| sub.matvec_prepared(out, blocks_per_row, x, cols, planes_ref),
    );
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
    let per = total.div_ceil(workers_for(total) * 4).max(1);
    dst.par_chunks_mut(per)
        .enumerate()
        .for_each(|(chunk_idx, mut out)| {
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
        });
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
}

#[cfg(test)]
mod pool_tests {
    use super::pool_threads;

    /// The pool must be capped at the physical-core count, not the logical one:
    /// SMT siblings cost on these kernels (see `rust/NOTES.md`).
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
}
