//! Is the FFN activation stage arithmetic, or cache handoff?
//!
//! `silu_vec` plus the elementwise multiply is 3072 elements per layer, which
//! cannot take the 55 us per layer the phase profiler attributes to it unless
//! the cost is memory, not maths. This times the same two loops on (a) buffers
//! this thread owns, and (b) buffers that a parallel matvec has just written
//! from all cores and that this thread has not touched since, which is the
//! state the forward pass is in.

use std::time::Instant;

use mantle_gemm::layout::quant_layout;
use mantle_gemm::quant::{Packed4x8Ref, QuantMat, build_packed4x8, matvec_packed4};
use mantle_ops::fastmath::silu_vec;
use mcf::DType;

fn act_stage(act: &mut [f32], gate: &[f32], up: &[f32]) {
    silu_vec(act, gate);
    for i in 0..act.len() {
        act[i] *= up[i];
    }
}

fn time(label: &str, reps: usize, mut f: impl FnMut()) {
    f();
    let t = Instant::now();
    for _ in 0..reps {
        f();
    }
    let per = t.elapsed().as_secs_f64() / reps as f64;
    println!(
        "{label:<44} {:>8.3} us/call  {:>6.2} ns/elem",
        per * 1e6,
        per * 1e9 / 3072.0
    );
}

fn main() {
    let n = 3072;
    let gate: Vec<f32> = (0..n).map(|i| ((i % 37) as f32 - 18.0) * 0.05).collect();
    let up: Vec<f32> = (0..n).map(|i| ((i % 23) as f32 - 11.0) * 0.07).collect();
    let mut act = vec![0.0f32; n];

    // (a) this thread owns every line.
    for v in act.iter_mut() {
        *v = 1.0;
    }
    let f = mantle_kernels::cpu::features();
    println!(
        "cpu: avx2={} fma={} avxvnni={} avx512f={}",
        f.avx2, f.fma, f.avxvnni, f.avx512f
    );
    time("copy loop only", 20_000, || {
        for i in 0..n {
            act[i] = gate[i];
        }
    });
    time("multiply loop only", 20_000, || {
        for i in 0..n {
            act[i] *= up[i];
        }
    });
    time("silu_vec only", 20_000, || silu_vec(&mut act, &gate));
    time("silu_vec + multiply (owned)", 20_000, || {
        act_stage(&mut act, &gate, &up)
    });

    // (b) matvec output written by all cores, then handed to one thread.
    let rows = n;
    let cols = 1024;
    let shape = [rows as u64, cols as u64];
    let size = mcf::quant_payload_size(&shape, DType::K4).expect("size") as usize;
    let mut raw = vec![0u8; size];
    let layout = quant_layout(rows, cols, DType::K4, size).expect("layout");
    for c in 0..layout.scale_count {
        let off = layout.scale_off + c * 2;
        raw[off..off + 2].copy_from_slice(&0x3c00u16.to_le_bytes());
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
    let raw: &'static [u8] = Box::leak(raw.into_boxed_slice());
    let w = QuantMat {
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
    let x = vec![0.25f32; cols];
    let mut dst = vec![0.0f32; rows];
    time("act stage after a 12-thread matvec wrote it", 2_000, || {
        matvec_packed4(&mut dst, &w, &x).expect("matvec");
        act_stage(&mut act, &dst, &up)
    });
    time("matvec alone (for subtraction)", 2_000, || {
        matvec_packed4(&mut dst, &w, &x).expect("matvec")
    });
}
