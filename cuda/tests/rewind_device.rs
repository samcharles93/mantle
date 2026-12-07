//! Rewinding the device model keeps a prefix of its KV cache, so a prompt that
//! changes partway prefills only its tail. The tail's logits must match a fresh
//! device prefill of the whole prompt, and must not match running the tail on
//! top of the old prompt, which is what a rewind that failed to move the
//! position would do.
//!
//! The tiny MiniCPM5 checkpoint is attention-only and rewinds; the tiny
//! LFM2-MoE checkpoint has short-conv layers and refuses. Both route their
//! experts on the host, which leaves the attention path on the device.
//!
//! Without a CUDA device the test prints why it skipped.

use std::path::{Path, PathBuf};

use mantle_cuda::{Cuda, DeviceModel, DeviceOptions};
use mantle_engine::generate::Model;

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../oracle")
        .join(name)
        .join("tiny-model/tiny.mcf")
}

fn load(name: &str) -> DeviceModel {
    let options = DeviceOptions {
        max_context: 64,
        host_routed_experts: true,
        ..DeviceOptions::default()
    };
    DeviceModel::load(Cuda::new().expect("CUDA"), fixture(name), &options).expect("device load")
}

fn tokens(seed: i32, n: i32) -> Vec<i32> {
    (0..n).map(|i| (seed + i * 7) % 60 + 2).collect()
}

/// Largest absolute difference over the largest reference magnitude.
fn relative(got: &[f32], want: &[f32]) -> f32 {
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-30);
    mantle_testkit::max_abs_diff_checked(got, want, "logits") / scale
}

#[test]
fn a_rewound_device_prefill_matches_a_fresh_one() {
    if Cuda::new().is_err() {
        eprintln!("skip: no CUDA device");
        return;
    }
    let _gpu_guard = mantle_testkit::gpu_lock();
    let (kept, dropped, tail) = (tokens(1, 12), tokens(30, 10), tokens(50, 8));

    let mut fresh = load("minicpm5_moe");
    let want = Model::prefill(&mut fresh, &[kept.as_slice(), &tail].concat()).expect("fresh");
    drop(fresh);

    let mut model = load("minicpm5_moe");
    Model::prefill(&mut model, &[kept.as_slice(), &dropped].concat()).expect("first prefill");
    assert!(
        Model::rewind(&mut model, kept.len()),
        "an attention-only model rewinds"
    );
    let got = Model::prefill(&mut model, &tail).expect("tail prefill");
    assert!(
        !Model::rewind(&mut model, 64),
        "a position past the current one"
    );
    drop(model);

    let mut stale = load("minicpm5_moe");
    Model::prefill(&mut stale, &[kept.as_slice(), &dropped].concat()).expect("first prefill");
    let wrong = Model::prefill(&mut stale, &tail).expect("stale tail");

    let residual = relative(&got, &want);
    let without_rewind = relative(&wrong, &want);
    eprintln!("rewound {residual:.2e}, without the rewind {without_rewind:.2e}");
    // Measured 0 on an RTX 3050 Laptop (sm_86). The bound leaves room for a
    // prefill path that attends to the kept rows before rounding them into the
    // F16 cache, where the rewound prefill reads them back from it.
    assert!(residual < 5e-3, "rewound residual {residual:.2e}");
    assert!(
        without_rewind > 5e-2,
        "the check cannot tell: {without_rewind:.2e}"
    );
}

#[test]
fn a_recurrent_device_model_refuses_to_rewind() {
    if Cuda::new().is_err() {
        eprintln!("skip: no CUDA device");
        return;
    }
    let _gpu_guard = mantle_testkit::gpu_lock();
    let mut model = load("lfm2_moe");
    Model::prefill(&mut model, &tokens(1, 12)).expect("prefill");
    assert!(
        !Model::rewind(&mut model, 4),
        "short-conv state has no earlier copy"
    );
}
