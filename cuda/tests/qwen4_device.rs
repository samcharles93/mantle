//! Qwen4-MoE device forward against the CPU engine on the tiny oracle.
//!
//! Covers hyper-connection residual streams, the DeltaNet sigmoid output gate,
//! the n-gram PLE block with its sharded table kept on storage, host-routed
//! MoE experts, and query-selected attention (QSA) across both the dense prefix
//! and sparse selection past the compression budget.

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

fn options(host_routed_experts: bool, max_context: usize) -> DeviceOptions {
    DeviceOptions {
        max_context,
        host_routed_experts,
        ..DeviceOptions::default()
    }
}

fn cpu_logits(tokens: &[u32], strip_qsa: bool) -> Vec<Vec<f32>> {
    let mut instance =
        load_model(oracle("tiny-model/tiny.mcf"), 64, &LoadOptions::default()).expect("cpu load");
    if strip_qsa {
        for layer in &mut instance.layers {
            layer.qsa_indexer = None;
        }
    }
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

fn argmax(values: &[f32]) -> usize {
    values
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .expect("non-empty logits")
        .0
}

#[test]
fn qwen4_device_matches_cpu_across_qsa_threshold_and_manages_state() {
    if Cuda::new().is_err() {
        eprintln!("skip: no CUDA device");
        return;
    }
    let _gpu_guard = mantle_testkit::gpu_lock();
    let (ids, dense) = read_fixture();
    assert!(ids.len() > dense, "fixture must cross QSA threshold");
    let want = cpu_logits(&ids, false);
    let dense_only_cpu = cpu_logits(&ids, true);

    // Without host_routed_experts, the non-native MoE layers are refused.
    let cuda = Cuda::new().expect("cuda");
    match DeviceModel::load(cuda, oracle("tiny-model/tiny.mcf"), &options(false, 64)) {
        Err(DeviceError::Unsupported(message)) => {
            assert!(message.contains("mixture-of-experts"), "{message}");
        }
        Err(other) => panic!("expected Unsupported, got {other:?}"),
        Ok(_) => panic!("routed layers loaded without host_routed_experts"),
    }

    let cuda = Cuda::new().expect("cuda");
    let mut device =
        DeviceModel::load(cuda, oracle("tiny-model/tiny.mcf"), &options(true, 64)).expect("load");
    let report = device.residency();
    assert!(report.weight_bytes > 0);
    assert!(report.kv_bytes > 0);
    assert!(report.scratch_bytes > 0);
    assert!(report.host_weight_bytes > 0);
    assert_eq!(
        report.total_needed,
        report.weight_bytes + report.kv_bytes + report.scratch_bytes
    );

    let mut dense_worst = 0.0f32;
    let mut sparse_worst = 0.0f32;
    let mut dense_only_diff = 0.0f32;
    let mut wrong_position = f32::INFINITY;
    let mut first_run_last = Vec::new();
    for (index, &token) in ids.iter().enumerate() {
        let got = device.forward_token(token).expect("device token");
        let r = relative(&got, &want[index]);
        assert_eq!(
            argmax(&got),
            argmax(&want[index]),
            "greedy argmax mismatch at pos {index}"
        );
        if index < dense {
            dense_worst = dense_worst.max(r);
        } else {
            sparse_worst = sparse_worst.max(r);
            dense_only_diff = dense_only_diff.max(relative(&got, &dense_only_cpu[index]));
        }
        if let Some(next) = want.get(index + 1) {
            wrong_position = wrong_position.min(relative(&got, next));
        }
        if index + 1 == ids.len() {
            first_run_last = got;
        }
    }
    eprintln!(
        "qwen4 device ({} tokens, dense < {dense}): dense residual {dense_worst:.2e}, sparse QSA residual {sparse_worst:.2e}, dense-only diff {dense_only_diff:.2e}, next position {wrong_position:.2e}",
        ids.len()
    );
    assert!(
        dense_worst < 1e-3,
        "dense decode residual {dense_worst:.2e}"
    );
    assert!(
        sparse_worst < 1e-3,
        "sparse QSA residual {sparse_worst:.2e}"
    );
    assert!(
        wrong_position > 100.0 * dense_worst.max(sparse_worst),
        "residual cannot discriminate positions: sparse {sparse_worst:.2e} vs {wrong_position:.2e}"
    );
    assert!(
        dense_only_diff > 10.0 * sparse_worst,
        "sparse QSA did not diverge meaningfully from dense-only reference: {sparse_worst:.2e} vs {dense_only_diff:.2e}"
    );

    // Rewind must be refused because DeltaNet, n-gram PLE, and QSA compressed
    // key state have absorbed later positions.
    assert!(!GenerateModel::rewind(&mut device, 4));

    // Reset must restore PLE history, PLE conv state, DeltaNet state, and QSA tail.
    device.reset().expect("reset");
    let mut second_run_last = Vec::new();
    for &token in &ids {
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

    // Full 24-token batched prefill crosses the QSA threshold in one batch and matches decode.
    device.reset().expect("reset before prefill");
    let prefilled = device.prefill(&ids).expect("prefill");
    let stats = device.last_prefill();
    assert!(stats.batched, "{stats:?}");
    assert!(stats.fallback_reason.is_none(), "{stats:?}");
    let prefill_residual = relative(&prefilled, want.last().expect("want"));
    let prefill_dense_diff = relative(&prefilled, dense_only_cpu.last().expect("dense"));
    eprintln!(
        "qwen4 batched prefill ({} tokens): residual {prefill_residual:.2e}, dense-only diff {prefill_dense_diff:.2e}",
        ids.len()
    );
    assert!(
        prefill_residual < 1e-3,
        "prefill residual {prefill_residual:.2e}"
    );
    assert!(
        prefill_dense_diff > 10.0 * prefill_residual,
        "batched prefill did not preserve sparse QSA: {prefill_residual:.2e} vs {prefill_dense_diff:.2e}"
    );

    // Multi-chunk batched prefill across a mid-block boundary and the QSA threshold.
    device.reset().expect("reset before chunked prefill");
    device.prefill(&ids[..13]).expect("chunk 1");
    assert!(device.last_prefill().batched);
    let chunked = device.prefill(&ids[13..]).expect("chunk 2");
    assert!(device.last_prefill().batched);
    let chunked_residual = relative(&chunked, &first_run_last);
    eprintln!("qwen4 multi-chunk batched prefill: residual {chunked_residual:.2e}");
    assert!(
        chunked_residual < 1e-3,
        "chunked prefill residual {chunked_residual:.2e}"
    );

    // Batched prefill followed by token-by-token decode.
    device.reset().expect("reset before prefill+decode");
    device.prefill(&ids[..20]).expect("prefill prefix");
    assert!(device.last_prefill().batched);
    let mut mixed_last = Vec::new();
    for &token in &ids[20..] {
        mixed_last = device.forward_token(token).expect("decode suffix");
    }
    let mixed_residual = relative(&mixed_last, &first_run_last);
    eprintln!("qwen4 batched prefill + decode suffix: residual {mixed_residual:.2e}");
    assert!(
        mixed_residual < 1e-3,
        "prefill+decode residual {mixed_residual:.2e}"
    );
}
