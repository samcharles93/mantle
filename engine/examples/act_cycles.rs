//! Cycle-level check of the FFN activation stage.
//!
//! The phase profiler says silu plus the elementwise multiply costs about 50 us
//! per layer, which is 68x what the instruction count allows. `rdtsc` gives
//! cycles per call, so the answer does not depend on guessing the clock, and
//! de-normal inputs are controlled explicitly: repeated in-place multiplication
//! decays operands into the de-normal range, where each vector multiply pays a
//! microcode assist.

use std::time::Instant;

use mantle_ops::fastmath::{gelu_vec, silu_vec};

fn cycles() -> u64 {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: rdtsc is unprivileged, ordered here with lfence.
    unsafe {
        core::arch::x86_64::_mm_lfence();
        core::arch::x86_64::_rdtsc()
    }
    #[cfg(not(target_arch = "x86_64"))]
    0
}

fn bench(label: &str, reps: usize, mut f: impl FnMut()) {
    f();
    let c0 = cycles();
    let t0 = Instant::now();
    for _ in 0..reps {
        f();
    }
    let c = cycles() - c0;
    let secs = t0.elapsed().as_secs_f64();
    let per = c as f64 / reps as f64;
    println!(
        "{label:<40} {:>8.0} cyc/call {:>7.2} cyc/elem {:>8.3} us/call  clock~{:.2}GHz",
        per,
        per / 3072.0,
        secs * 1e6 / reps as f64,
        c as f64 / secs / 1e9
    );
}

fn main() {
    let n = 3072;
    // Normal-range inputs only.
    let gate: Vec<f32> = (0..n).map(|i| ((i % 37) as f32 - 18.0) * 0.05).collect();
    let up: Vec<f32> = (0..n).map(|i| 1.0 + ((i % 23) as f32) * 0.01).collect();
    let mut act = vec![1.0f32; n];

    // Written as a loop on purpose: the point is to time the same memory walk
    // the activation stage does, not a library memcpy.
    #[allow(clippy::manual_memcpy)]
    let mut copy = || {
        bench("copy gate -> act", 20_000, || {
            for i in 0..n {
                act[i] = gate[i];
            }
        });
    };
    copy();
    bench("act = gate * up (fresh, normal)", 20_000, || {
        for i in 0..n {
            act[i] = gate[i] * up[i];
        }
    });
    bench("act *= up (in place, decays)", 20_000, || {
        for i in 0..n {
            act[i] *= up[i];
        }
    });
    bench("act *= up (in place, reset 1.0)", 20_000, || {
        act.fill(1.0);
        for i in 0..n {
            act[i] *= up[i];
        }
    });
    for n in [8usize, 64, 512, 3072, 12288] {
        let mut a = vec![0.0f32; n];
        let g: Vec<f32> = (0..n).map(|i| ((i % 37) as f32 - 18.0) * 0.05).collect();
        bench(&format!("silu_vec n={n}"), 20_000, || silu_vec(&mut a, &g));
    }
    bench("silu_vec(gate) -> act", 20_000, || {
        silu_vec(&mut act, &gate)
    });
    bench("gelu_vec(gate) -> act", 20_000, || {
        gelu_vec(&mut act, &gate)
    });
    // Denormal probe: multiply a de-normal by a normal.
    act.fill(f32::from_bits(1)); // smallest subnormal
    bench("denormal *= up", 20_000, || {
        for i in 0..n {
            act[i] *= up[i];
        }
    });
}
