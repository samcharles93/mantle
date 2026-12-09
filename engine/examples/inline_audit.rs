//! Cycle counts for the per-row attention kernels and the activation quantiser.
//!
//! These are the helpers the decode loop calls once per KV row (or once per
//! 32-element block), so a call that rustc emits out of line costs a fixed
//! fraction of every row. `rdtsc` makes the numbers independent of the CPU
//! clock, and the size is the real one: `head_dim` 128 with four heads per
//! pass, and 1024 activation elements.
//!
//! Usage: `inline_audit`

use std::time::Instant;

use mantle_kernels::gemm::quant_act::{QuantOutputs, quantize_activation_blocks};
use mantle_ops::attn::simd::{
    accumulate_scaled_f32_group, accumulate_scaled_q8_group, dot_f16_group,
};

fn cycles() -> u64 {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: rdtsc is unprivileged, ordered with lfence.
    unsafe {
        core::arch::x86_64::_mm_lfence();
        core::arch::x86_64::_rdtsc()
    }
    #[cfg(not(target_arch = "x86_64"))]
    0
}

fn bench<T>(label: &str, elems: usize, reps: usize, mut f: impl FnMut() -> T) {
    f();
    let c0 = cycles();
    let t0 = Instant::now();
    for _ in 0..reps {
        std::hint::black_box(f());
    }
    let c = cycles() - c0;
    let secs = t0.elapsed().as_secs_f64();
    let per = c as f64 / reps as f64;
    println!(
        "{label:<44} {:>9.0} cyc/call {:>6.3} cyc/elem {:>9.3} ns/call",
        per,
        per / elems as f64,
        secs * 1e9 / reps as f64
    );
}

fn main() {
    const G: usize = 4;
    const HD: usize = 128;
    const WIN: usize = 128;

    // f16 key dots, G heads at once over one KV row.
    let k16: Vec<u16> = (0..HD)
        .map(|i| mcf::float32_to_fp16(((i % 17) as f32 - 8.0) * 0.03))
        .collect();
    let q: Vec<f32> = (0..G * HD)
        .map(|i| ((i % 23) as f32 - 11.0) * 0.05)
        .collect();
    let qs: [&[f32]; G] = std::array::from_fn(|i| &q[i * HD..(i + 1) * HD]);
    bench("dot_f16_group::<4> (one KV row)", G * HD, 200_000, || {
        dot_f16_group(&qs, &k16)
    });

    // f32 value accumulation for one KV row.
    let v32: Vec<f32> = (0..HD).map(|i| ((i % 13) as f32 - 6.0) * 0.02).collect();
    let mut out = vec![0.0f32; G * HD];
    let probs = [0.25f32; G];
    bench("accumulate_scaled_f32_group::<4>", G * HD, 200_000, || {
        accumulate_scaled_f32_group(&mut out, HD, &probs, &v32)
    });

    // q8 value accumulation for one KV row.
    let v8: Vec<i8> = (0..HD).map(|i| ((i % 251) as i32 - 125) as i8).collect();
    bench("accumulate_scaled_q8_group::<4>", G * HD, 200_000, || {
        accumulate_scaled_q8_group(&mut out, HD, &probs, 0.007, &v8)
    });

    // Full attention-shaped sweep: WIN rows of the f32 value accumulate, which
    // is what one head pass over a 128-token context does.
    let mut ctx = vec![0.0f32; G * HD];
    bench(
        "f32 value sweep, 128 positions x 4 heads",
        WIN * G * HD,
        5_000,
        || {
            ctx.fill(0.0);
            for _ in 0..WIN {
                accumulate_scaled_f32_group(&mut ctx, HD, &probs, &v32);
            }
            std::hint::black_box(&ctx);
        },
    );

    // Activation quantisation, one matvec's worth.
    let x: Vec<f32> = (0..1024).map(|i| ((i % 29) as f32 - 14.0) * 0.03).collect();
    let mut scales = vec![0.0f32; 32];
    let mut q32 = vec![0i32; 32 * 8];
    let mut bias = vec![0i32; 32];
    bench(
        "quantize_activation_blocks (1024 elem)",
        1024,
        200_000,
        || {
            quantize_activation_blocks(
                &x,
                32,
                &mut scales,
                QuantOutputs {
                    q32: Some(&mut q32),
                    bias: Some(&mut bias),
                    ..Default::default()
                },
            )
        },
    );
}
