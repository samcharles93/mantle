//! Routed experts run on the CPU from host memory while the trunk runs on the
//! device, against the engine's CPU forward on the tiny LFM2-MoE checkpoint.
//!
//! The checkpoint has a dense layer below `num_dense_layers`, three routed
//! layers above it, short-conv and attention mixers, a nonzero expert bias and
//! a route scale, so every hand-off between the device trunk and the host
//! block is crossed. The CPU forward is gated against the HF reference by the
//! engine's `lfm2_moe_matches_the_tiny_oracle`.
//!
//! Without a CUDA device the test prints why it skipped.

use std::path::{Path, PathBuf};

use mantle_cuda::{Cuda, DeviceError, DeviceModel, DeviceOptions};
use mantle_engine::forward::Model;
use mantle_engine::loader::{LoadOptions, load_model};

const PROMPT: [u32; 12] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../oracle/lfm2_moe/tiny-model/tiny.mcf")
}

fn options(host_routed_experts: bool) -> DeviceOptions {
    DeviceOptions {
        max_context: 64,
        host_routed_experts,
        ..DeviceOptions::default()
    }
}

fn cpu_logits() -> Vec<Vec<f32>> {
    let instance = load_model(fixture(), 64, &LoadOptions::default()).expect("cpu load");
    let mut model = Model::new(instance).expect("cpu model");
    PROMPT
        .iter()
        .map(|&token| model.forward_token(token as i32).expect("cpu token"))
        .collect()
}

/// Largest absolute difference over the largest reference magnitude.
fn relative(got: &[f32], want: &[f32]) -> f32 {
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-30);
    mantle_testkit::max_abs_diff_checked(got, want, "logits") / scale
}

#[test]
fn host_routed_experts_match_the_cpu_forward() {
    if Cuda::new().is_err() {
        eprintln!("skip: no CUDA device");
        return;
    }
    let _gpu_guard = mantle_testkit::gpu_lock();
    let want = cpu_logits();

    // Off, the routed layers are refused rather than run some other way.
    let cuda = Cuda::new().expect("cuda");
    match DeviceModel::load(cuda, fixture(), &options(false)) {
        Err(DeviceError::Unsupported(message)) => {
            assert!(message.contains("mixture-of-experts"), "{message}");
        }
        Err(other) => panic!("expected Unsupported, got {other:?}"),
        Ok(_) => panic!("routed layers loaded without host_routed_experts"),
    }

    let cuda = Cuda::new().expect("cuda");
    let mut device = DeviceModel::load(cuda, fixture(), &options(true)).expect("device load");
    let mut worst = 0.0f32;
    let mut wrong_position = f32::INFINITY;
    for (index, &token) in PROMPT.iter().enumerate() {
        let got = device.forward_token(token).expect("device token");
        worst = worst.max(relative(&got, &want[index]));
        if let Some(next) = want.get(index + 1) {
            wrong_position = wrong_position.min(relative(&got, next));
        }
    }
    eprintln!("decode: residual {worst:.2e}, against the next position {wrong_position:.2e}");
    // The F16 device KV cache is the only lossy step.
    assert!(worst < 5e-3, "decode residual {worst:.2e}");
    assert!(
        wrong_position > 100.0 * worst,
        "the residual cannot tell positions apart: {worst:.2e} vs {wrong_position:.2e}"
    );

    // Prefill takes the token-by-token path and lands on the same logits.
    device.reset().expect("reset");
    let last = device.prefill(&PROMPT).expect("prefill");
    let stats = device.last_prefill();
    assert!(!stats.batched, "{stats:?}");
    let reason = stats.fallback_reason.as_deref().unwrap_or_default();
    assert!(reason.contains("host-routed"), "{reason}");
    let residual = relative(&last, want.last().expect("logits"));
    eprintln!("prefill: residual {residual:.2e}");
    assert!(residual < 5e-3, "prefill residual {residual:.2e}");
}
