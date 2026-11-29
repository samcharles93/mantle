//! Row-parallel wrappers around the single-threaded kernels.
//!
//! Rows are independent and each kernel writes only its own row, so splitting
//! the row range cannot change any result. These wrappers are what the decode
//! and prefill loops call; the serial kernels remain the reference and handle
//! small work, where a thread handoff costs more than it saves.
//!
//! `rayon` is used for its persistent pool: decode issues thousands of matvecs
//! per second, so spawning scoped threads per call would dominate the runtime.

use crate::quant::{BLOCK, QuantVec};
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
        let threads = cpu::physical_cores().unwrap_or(logical).clamp(1, logical);
        // An error means rayon's global pool already exists; keep its size.
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build_global();
    });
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

/// Quantized cached matvec split across the row range.
pub fn quant_matvec(
    dst: &mut [f32],
    q: &[i8],
    w_scales: &[f32],
    blocks_per_row: usize,
    x: &QuantVec<'_>,
    cols: usize,
) {
    let rows = dst.len();
    if rows < 2 || rows.saturating_mul(cols) < MIN_WORK {
        return quant::matvec_cached(dst, q, w_scales, blocks_per_row, x, cols);
    }
    assert!(blocks_per_row > 0, "blocks_per_row must be positive");
    assert_eq!(
        cols,
        blocks_per_row * BLOCK,
        "fused quant path needs whole 32-element blocks"
    );
    assert!(
        q.len() >= rows * blocks_per_row * BLOCK,
        "quant cache too short"
    );
    assert!(
        w_scales.len() >= rows * blocks_per_row,
        "scale cache too short"
    );

    init();
    let per = rows.div_ceil(workers_for(rows) * 4);
    dst.par_chunks_mut(per).enumerate().for_each(|(i, out)| {
        let base = i * per * blocks_per_row;
        quant::matvec_cached(
            out,
            &q[base * BLOCK..],
            &w_scales[base..],
            blocks_per_row,
            x,
            cols,
        );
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
        quant::matvec_cached(&mut serial, &q, &ws, bpr, &qx, cols);
        quant_matvec(&mut parallel, &q, &ws, bpr, &qx, cols);
        for (r, (a, b)) in serial.iter().zip(&parallel).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "row {r}");
        }
    }
}
