//! Qwen4-MoE device forward against the CPU engine on the tiny oracle.
//!
//! Covers hyper-connection residual streams, the DeltaNet sigmoid output gate,
//! the n-gram PLE block with its sharded table kept on storage, and host-routed
//! MoE experts. Milestone A caps QSA layers at the dense-exact threshold;
//! Milestone B lifts the cap with device QSA.

use std::path::{Path, PathBuf};

use mantle_cuda::{Cuda, DeviceError, DeviceModel, DeviceOptions};
use mantle_engine::forward::Model;
use mantle_engine::generate::Model as GenerateModel;
use mantle_engine::loader::{LoadOptions, load_model};

fn oracle(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../oracle/qwen4_moe")
        .join(name)
}

fn read_fixture() -> (Vec<u32>, usize) {
    let text = std::fs::read_to_string(oracle("tiny.json")).expect("tiny.json");
    let dense_key = "\"dense_positions\":";
    let dense_start = text.find(dense_key).expect("dense_positions") + dense_key.len();
    let dense_end = text[dense_start..]
        .find([',', '}'])
        .map_or(text.len(), |i| dense_start + i);
    let dense: usize = text[dense_start..dense_end]
        .trim()
        .parse()
        .expect("parse dense_positions");

    let ids_key = "\"input_ids\":[";
    let ids_start = text.find(ids_key).expect("input_ids") + ids_key.len();
    let ids_end = ids_start + text[ids_start..].find(']').expect("input_ids end");
    let ids = text[ids_start..ids_end]
        .split(',')
        .map(|s| s.trim().parse::<u32>().expect("token id"))
        .collect();
    (ids, dense)
}

fn options(host_routed_experts: bool) -> DeviceOptions {
    DeviceOptions {
        max_context: 64,
        host_routed_experts,
        ..DeviceOptions::default()
    }
}

fn cpu_logits(tokens: &[u32]) -> Vec<Vec<f32>> {
    let instance =
        load_model(oracle("tiny-model/tiny.mcf"), 64, &LoadOptions::default()).expect("cpu load");
    let mut model = Model::new(instance).expect("cpu model");
    tokens
        .iter()
        .map(|&token| model.forward_token(token as i32).expect("cpu token"))
        .collect()
}

fn relative(got: &[f32], want: &[f32]) -> f32 {
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-30);
    mantle_testkit::max_abs_diff_checked(got, want, "logits") / scale
}

#[test]
fn qwen4_dense_device_matches_cpu_and_manages_state() {
    if Cuda::new().is_err() {
        eprintln!("skip: no CUDA device");
        return;
    }
    let _gpu_guard = mantle_testkit::gpu_lock();
    let (ids, dense) = read_fixture();
    let dense_ids = &ids[..dense];
    let want = cpu_logits(dense_ids);

    // Without host_routed_experts, the non-native MoE layers are refused.
    let cuda = Cuda::new().expect("cuda");
    match DeviceModel::load(cuda, oracle("tiny-model/tiny.mcf"), &options(false)) {
        Err(DeviceError::Unsupported(message)) => {
            assert!(message.contains("mixture-of-experts"), "{message}");
        }
        Err(other) => panic!("expected Unsupported, got {other:?}"),
        Ok(_) => panic!("routed layers loaded without host_routed_experts"),
    }

    let cuda = Cuda::new().expect("cuda");
    let mut device =
        DeviceModel::load(cuda, oracle("tiny-model/tiny.mcf"), &options(true)).expect("load");
    let report = device.residency();
    assert!(report.weight_bytes > 0);
    assert!(report.kv_bytes > 0);
    assert!(report.scratch_bytes > 0);
    assert!(report.host_weight_bytes > 0);
    assert_eq!(
        report.total_needed,
        report.weight_bytes + report.kv_bytes + report.scratch_bytes
    );

    let mut worst = 0.0f32;
    let mut wrong_position = f32::INFINITY;
    let mut first_run_last = Vec::new();
    for (index, &token) in dense_ids.iter().enumerate() {
        let got = device.forward_token(token).expect("device token");
        worst = worst.max(relative(&got, &want[index]));
        if let Some(next) = want.get(index + 1) {
            wrong_position = wrong_position.min(relative(&got, next));
        }
        if index + 1 == dense_ids.len() {
            first_run_last = got;
        }
    }
    eprintln!("dense decode: residual {worst:.2e}, next position {wrong_position:.2e}");
    assert!(worst < 5e-3, "dense decode residual {worst:.2e}");
    assert!(
        wrong_position > 100.0 * worst,
        "residual cannot discriminate positions: {worst:.2e} vs {wrong_position:.2e}"
    );

    // Milestone A refuses sparse positions past the dense-exact threshold.
    match device.forward_token(ids[dense]) {
        Err(DeviceError::Unsupported(message)) => {
            assert!(message.contains("QSA"), "{message}");
        }
        Err(other) => panic!("expected Unsupported at sparse threshold, got {other:?}"),
        Ok(_) => panic!("expected sparse threshold cap in Milestone A"),
    }

    // Rewind must be refused because DeltaNet and n-gram PLE are stateful.
    assert!(!GenerateModel::rewind(&mut device, 4));

    // Reset must restore PLE history, PLE conv state and DeltaNet state.
    device.reset().expect("reset");
    let mut second_run_last = Vec::new();
    for &token in dense_ids {
        second_run_last = device.forward_token(token).expect("replay token");
    }
    let replay_diff = mantle_testkit::max_abs_diff_checked(
        &second_run_last,
        &first_run_last,
        "replay after reset",
    );
    assert!(
        replay_diff < 1e-6,
        "reset left stale state: {replay_diff:.2e}"
    );

    // Prefill falls back explicitly and lands on the same logits.
    device.reset().expect("reset before prefill");
    let prefilled = device.prefill(dense_ids).expect("prefill");
    let stats = device.last_prefill();
    assert!(!stats.batched, "{stats:?}");
    let reason = stats.fallback_reason.as_deref().unwrap_or_default();
    assert!(
        reason.contains("stream") || reason.contains("n-gram") || reason.contains("host-routed"),
        "{reason}"
    );
    let prefill_residual = relative(&prefilled, want.last().expect("want"));
    assert!(
        prefill_residual < 5e-3,
        "prefill residual {prefill_residual:.2e}"
    );
}
