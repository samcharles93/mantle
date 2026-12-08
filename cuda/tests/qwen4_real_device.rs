//! Real-checkpoint CUDA vs CPU parity gate for Qwen4-35B-A3B (`nq4-32-q8`).
//!
//! Runs the shipped container with routed experts on host memory (`host_routed_experts: true`),
//! both on a short 64-token sequence and past the 2,048-token QSA sparse selection
//! threshold. Run on a GPU with at least ~10 GiB free VRAM (e.g. carina's RTX 3060):
//!
//! ```sh
//! cargo test --release --manifest-path cuda/Cargo.toml --features full-parity --test qwen4_real_device -- --nocapture
//! ```

#![cfg(feature = "full-parity")]

use std::path::PathBuf;

use mantle_cuda::{Cuda, DeviceModel, DeviceOptions};
use mantle_engine::forward::Model;
use mantle_engine::loader::{LoadOptions, load_model};
use mantle_testkit::{max_abs_diff_checked, model_dir};

const MODEL: &str = "Qwen4-35B-A3B.nq4-32-q8.mcf";
const SHORT_TOKENS: usize = 64;
const QSA_SPARSITY_TOKENS: usize = 2060;

fn resolve_model() -> PathBuf {
    if let Some(override_path) = std::env::var_os("MANTLE_QWEN4_Q8_MODEL") {
        let path = PathBuf::from(override_path);
        assert!(
            path.exists(),
            "MANTLE_QWEN4_Q8_MODEL points to missing file {}",
            path.display()
        );
        return path;
    }
    let primary = model_dir().join(MODEL);
    if primary.exists() {
        return primary;
    }
    let carina_fallback = PathBuf::from("/mnt/ai_models/mcf").join(MODEL);
    assert!(
        carina_fallback.exists(),
        "shipped Qwen4 container not found at {} or {}; set MANTLE_QWEN4_Q8_MODEL",
        primary.display(),
        carina_fallback.display()
    );
    carina_fallback
}

fn deterministic_tokens(count: usize) -> Vec<u32> {
    (0..count)
        .map(|i| 1000 + ((i * 131 + 17) % 10000) as u32)
        .collect()
}

fn relative(got: &[f32], want: &[f32]) -> f32 {
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-30);
    max_abs_diff_checked(got, want, "logits") / scale
}

fn argmax(values: &[f32]) -> usize {
    values
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .expect("non-empty logits")
        .0
}

fn run_cpu_vs_cuda(tokens: &[u32], context: usize, check_from: usize) {
    let model_path = resolve_model();
    let cuda = Cuda::new().expect("CUDA device required for qwen4_real_device");
    let _gpu_guard = mantle_testkit::gpu_lock();

    let cpu_instance = load_model(&model_path, context, &LoadOptions::default()).expect("cpu load");
    let mut cpu = Model::new(cpu_instance).expect("cpu model");

    let mut device = DeviceModel::load(
        cuda,
        &model_path,
        &DeviceOptions {
            max_context: context,
            host_routed_experts: true,
            ..DeviceOptions::default()
        },
    )
    .expect("device load");

    let mut worst = 0.0f32;
    let mut wrong_position = f32::INFINITY;
    let mut prev_cpu: Option<Vec<f32>> = None;
    let mut agreements = 0usize;
    let mut checked = 0usize;

    for (pos, &token) in tokens.iter().enumerate() {
        let want = cpu.forward_token(token as i32).expect("cpu token");
        let got = device.forward_token(token).expect("device token");
        if pos >= check_from {
            let r = relative(&got, &want);
            worst = worst.max(r);
            if argmax(&got) == argmax(&want) {
                agreements += 1;
            }
            checked += 1;
            if let Some(prev) = &prev_cpu {
                wrong_position = wrong_position.min(relative(&got, prev));
            }
        }
        prev_cpu = Some(want);
    }

    eprintln!(
        "qwen4 real device ({} tokens, checked {checked} from pos {check_from}): max residual {worst:.2e}, prev position {wrong_position:.2e}, argmax {agreements}/{checked}",
        tokens.len()
    );
    assert!(worst < 5e-3, "device vs cpu logit residual {worst:.2e}");
    assert!(
        wrong_position > 50.0 * worst,
        "residual cannot discriminate positions: {worst:.2e} vs {wrong_position:.2e}"
    );
    assert_eq!(agreements, checked, "greedy argmax mismatch");
}

#[test]
fn qwen4_real_device_matches_cpu_short() {
    let tokens = deterministic_tokens(SHORT_TOKENS);
    run_cpu_vs_cuda(&tokens, 256, 0);
}

#[test]
fn qwen4_real_device_matches_cpu_past_qsa_threshold() {
    let tokens = deterministic_tokens(QSA_SPARSITY_TOKENS);
    run_cpu_vs_cuda(&tokens, 2560, 2048);
}
