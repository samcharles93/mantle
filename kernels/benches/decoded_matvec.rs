//! Decode matvec over `nq4-32` and `tq-128` weights: the packed payload
//! decoded in the kernel against the int8 cache it replaces, at a Qwen3.5-2B
//! MLP shape.
//!
//! Decode streams every weight from memory once per token, so the streamed
//! case walks `COPIES` distinct matrices, far more than the last-level cache
//! holds. The cache-resident case reuses one matrix and so measures the
//! arithmetic, which is the in-kernel decode's cost.
//!
//! ```sh
//! cargo bench -p mantle-kernels --bench decoded_matvec
//! ```

use std::hint::black_box;
use std::time::Instant;

use mantle_kernels::gemm::layout::{QuantLayout, quant_layout};
use mantle_kernels::gemm::quant::{QuantMat, build_quant_cache};
use mantle_kernels::parallel;
use mantle_kernels::quant::{
    BLOCK, DecodedWeights, NQ4_BLOCK_BYTES, Nq4Weights, QuantVec, TqWeights, WScales, matvec_cached,
};

/// Distinct matrices per streamed pass: 32 x 14 MB of int8 at this shape.
const COPIES: usize = 32;

/// Best mean seconds per call of `f` over five timed batches of `iters`.
fn best_of<F: FnMut()>(iters: usize, mut f: F) -> f64 {
    for _ in 0..iters / 10 + 1 {
        f();
    }
    let mut best = f64::MAX;
    for _ in 0..5 {
        let start = Instant::now();
        for _ in 0..iters {
            f();
        }
        best = best.min(start.elapsed().as_secs_f64() / iters as f64);
    }
    best
}

/// The `nq4` regions of a payload laid out as `layout` describes.
fn nq4_view<'a>(p: &'a [u8], layout: &QuantLayout, rows: usize) -> DecodedWeights<'a> {
    let bpr = layout.blocks_per_row;
    DecodedWeights::Nq4(Nq4Weights {
        data: &p[layout.data_off..layout.data_off + rows * bpr * NQ4_BLOCK_BYTES],
        scales: &p[layout.scale_off..layout.scale_off + rows * layout.groups_per_row * 2],
        groups_per_row: layout.groups_per_row,
        blocks_per_group: layout.group / BLOCK,
    })
}

/// The `tq` regions of a payload laid out as `layout` describes.
fn tq_view<'a>(p: &'a [u8], layout: &QuantLayout, rows: usize) -> DecodedWeights<'a> {
    let supers_per_row = layout.blocks_per_row.div_ceil(8);
    DecodedWeights::Tq(TqWeights {
        data: &p[layout.data_off..layout.data_off + rows * supers_per_row * mcf::TQ_SUPER_BYTES],
        scales: &p[layout.scale_off..layout.scale_off + rows * layout.groups_per_row * 2],
        groups_per_row: layout.groups_per_row,
        blocks_per_group: layout.group / BLOCK,
        supers_per_row,
    })
}

fn report(label: &str, cache: f64, packed: f64) {
    println!(
        "{label:30} cache {:8.1} us  packed {:8.1} us  ({:.2}x)",
        cache * 1e6,
        packed * 1e6,
        cache / packed
    );
}

type View = for<'a> fn(&'a [u8], &QuantLayout, usize) -> DecodedWeights<'a>;

/// Times one packed format against its int8 cache, `name` labelling the run.
fn bench(name: &str, (dtype, raw): (mcf::DType, Vec<u8>), view: View, rows: usize, cols: usize) {
    let bpr = cols / BLOCK;
    let layout = quant_layout(rows, cols, dtype, raw.len()).expect("layout");
    let built = build_quant_cache(&QuantMat {
        rows,
        cols,
        dtype,
        raw: &raw,
        cache: None,
        packed4x8: None,
    })
    .expect("cache");
    let decoded = view(&raw, &layout, rows);
    let q16: Vec<i16> = (0..cols).map(|i| ((i * 37 % 2001) as i16) - 1000).collect();
    let xs: Vec<f32> = (0..bpr).map(|i| 0.001 + i as f32 * 1e-6).collect();
    let x = QuantVec {
        q16: &q16,
        scales: &xs,
    };
    let mut out = vec![0.0f32; rows];
    println!(
        "{rows}x{cols} {name}: int8 cache {} B, packed {} B",
        built.q.len() + built.scales.len() * 4,
        raw.len()
    );

    let scales = WScales::F32(&built.scales);
    report(
        "one thread, cache-resident",
        best_of(20, || {
            matvec_cached(black_box(&mut out), &built.q, scales, bpr, &x, cols)
        }),
        best_of(20, || decoded.matvec(black_box(&mut out), bpr, &x, cols)),
    );
    report(
        "all threads, cache-resident",
        best_of(200, || {
            parallel::quant_matvec(black_box(&mut out), &built.q, scales, bpr, &x, cols)
        }),
        best_of(200, || {
            parallel::quant_matvec_decoded(black_box(&mut out), &decoded, bpr, &x, cols)
        }),
    );

    let caches: Vec<(Vec<i8>, Vec<f32>)> = (0..COPIES)
        .map(|_| (built.q.clone(), built.scales.clone()))
        .collect();
    let packed: Vec<Vec<u8>> = (0..COPIES).map(|_| raw.clone()).collect();
    let views: Vec<DecodedWeights<'_>> = packed.iter().map(|p| view(p, &layout, rows)).collect();
    report(
        "all threads, streamed",
        best_of(4, || {
            for (q, s) in &caches {
                parallel::quant_matvec(black_box(&mut out), q, WScales::F32(s), bpr, &x, cols);
            }
        }) / COPIES as f64,
        best_of(4, || {
            for v in &views {
                parallel::quant_matvec_decoded(black_box(&mut out), v, bpr, &x, cols);
            }
        }) / COPIES as f64,
    );
}

fn main() {
    let (rows, cols) = (6144usize, 2048usize);
    let src: Vec<f32> = (0..rows * cols)
        .map(|i| ((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40) as f32 / 8e6 - 1.0)
        .collect();
    bench(
        "nq4-32",
        mcf::encode_nq_tensor(&src, rows, cols, 32).expect("encode nq4"),
        nq4_view,
        rows,
        cols,
    );
    bench(
        "tq-128",
        mcf::encode_tq_tensor(&src, rows, cols, 128).expect("encode tq"),
        tq_view,
        rows,
        cols,
    );
}
