//! Fuse-or-not: does one concatenated 4-bit matvec beat three separate ones?
//!
//! The decode loop issues seven matvecs per layer, three of which share one
//! activation (q, k, v) and two more share another (gate, up). Concatenating
//! those rows at load time is an exactly reversible weight transform: every
//! output element keeps its own dot product in the same order, so the result
//! is bit-identical. What changes is the number of pool dispatches, the number
//! of activation quantisations, and the number of cold DRAM streams per token.
//!
//! Payloads are synthetic but their shapes and byte layout are the model's, and
//! every call takes the same `matvec_packed4` path the engine takes. The
//! working set is larger than L3 so the comparison is not cache-resident.
//!
//! Usage: `fuse_split <cols> <rounds>` (default 1024 6)

use std::time::Instant;

use mantle_gemm::layout::quant_layout;
use mantle_gemm::quant::{Packed4x8Ref, QuantMat, build_packed4x8, matvec_packed4};
use mcf::DType;

struct Held {
    mat: QuantMat<'static>,
    rows: usize,
}

/// A synthetic but layout-valid 4-bit payload: unit scales, zero sub-scales,
/// and pseudo-random nibbles, so the matvec does real work on real bytes.
fn make(rows: usize, cols: usize) -> Held {
    let shape = [rows as u64, cols as u64];
    let size = mcf::quant_payload_size(&shape, DType::K4).expect("size") as usize;
    let mut raw = vec![0u8; size];
    let layout = quant_layout(rows, cols, DType::K4, size).expect("layout");
    for c in 0..layout.scale_count {
        let off = layout.scale_off + c * 2;
        raw[off..off + 2].copy_from_slice(&0x3c00u16.to_le_bytes()); // 1.0h
    }
    for i in layout.data_off..raw.len() {
        raw[i] = ((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15).to_le_bytes()[2]) & 0xFF;
    }
    let probe = QuantMat {
        rows,
        cols,
        dtype: DType::K4,
        raw: &raw,
        cache: None,
        packed4x8: None,
    };
    let packed = build_packed4x8(&probe).expect("repack");
    let data: &'static [u8] = Box::leak(packed.data.into_boxed_slice());
    // SAFETY: `raw` is leaked so the payload outlives the process-wide bench;
    // `data` and the name reference leaked buffers.
    let raw: &'static [u8] = Box::leak(raw.into_boxed_slice());
    let _ = layout;
    let mat = QuantMat {
        rows,
        cols,
        dtype: DType::K4,
        raw,
        cache: None,
        packed4x8: Some(Packed4x8Ref {
            data,
            groups: packed.groups,
            blocks_per_row: packed.blocks_per_row,
        }),
    };
    Held { mat, rows }
}

fn main() {
    let cols: usize = std::env::args()
        .nth(1)
        .and_then(|v| v.parse().ok())
        .unwrap_or(1024);
    let rounds: usize = std::env::args()
        .nth(2)
        .and_then(|v| v.parse().ok())
        .unwrap_or(6);
    // Qwen3-0.6B shapes for `cols = 1024`.
    let scale = cols / 1024;
    let (q_rows, kv_rows) = (2048 * scale, 1024 * scale);
    // Working set: rounds x (q + k + v) bytes, larger than L3.
    let fused: Vec<Held> = (0..rounds)
        .map(|_| make(q_rows + 2 * kv_rows, cols))
        .collect();
    let split: Vec<[Held; 3]> = (0..rounds)
        .map(|_| [make(q_rows, cols), make(kv_rows, cols), make(kv_rows, cols)])
        .collect();

    let mut x = vec![0.0f32; cols];
    for (i, v) in x.iter_mut().enumerate() {
        *v = ((i * 37 % 19) as f32 - 9.0) * 0.01;
    }
    let mut out = vec![0.0f32; q_rows + 2 * kv_rows];

    let mut fused_best = f64::INFINITY;
    for _ in 0..32 {
        let t = Instant::now();
        for f in &fused {
            matvec_packed4(&mut out[..f.rows], &f.mat, &x).expect("fused");
        }
        fused_best = fused_best.min(t.elapsed().as_secs_f64());
    }
    let mut split_best = f64::INFINITY;
    for _ in 0..32 {
        let t = Instant::now();
        for group in &split {
            let mut at = 0;
            for m in group {
                matvec_packed4(&mut out[at..at + m.rows], &m.mat, &x).expect("split");
                at += m.rows;
            }
        }
        split_best = split_best.min(t.elapsed().as_secs_f64());
    }
    let bytes: f64 = fused
        .iter()
        .map(|f| f.mat.packed4x8.unwrap().data.len())
        .sum::<usize>() as f64;
    let calls_fused = fused.len();
    let calls_split = split.len() * 3;
    println!(
        "cols={cols} rounds={rounds} working_set={:.1}MB  (L3 18MB)",
        bytes / 1e6
    );
    println!(
        "fused: {calls_fused} calls  {:.3}ms  {:.1}GB/s  {:.2}us/call",
        fused_best * 1e3,
        bytes / fused_best / 1e9,
        fused_best * 1e6 / calls_fused as f64
    );
    println!(
        "split: {calls_split} calls  {:.3}ms  {:.1}GB/s  {:.2}us/call",
        split_best * 1e3,
        bytes / split_best / 1e9,
        split_best * 1e6 / calls_split as f64
    );
    println!(
        "fused/split = {:.3}  (saving per layer-three-group: {:.2}us)",
        1.0 - fused_best / split_best,
        (split_best - fused_best) * 1e6 / rounds as f64
    );
}
