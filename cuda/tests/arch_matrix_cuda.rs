//! Cross-checks `docs/architecture-matrix.json` CUDA capability flags against
//! real `DeviceModel` gates on the tiny oracle fixtures.
//!
//! Keeps `engine/tests/arch_matrix.rs` from drifting out of sync with actual
//! `mantle-cuda` continuous-batching and prefill support.

use std::path::Path;

use mantle_cuda::{Cuda, DeviceModel, DeviceOptions};
use serde::Deserialize;

#[derive(Deserialize)]
struct MatrixRow {
    spec: String,
    cuda_prefill: bool,
    cuda_cb: bool,
}

#[test]
fn cuda_capability_matrix_matches_real_device_gates() {
    let Ok(_) = Cuda::new() else {
        eprintln!("skip: no CUDA device");
        return;
    };
    let _guard = mantle_testkit::gpu_lock();

    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let json_path = manifest.join("../docs/architecture-matrix.json");
    let raw = std::fs::read_to_string(&json_path).expect("read docs/architecture-matrix.json");
    let rows: Vec<MatrixRow> =
        serde_json::from_str(&raw).expect("parse docs/architecture-matrix.json");

    let fixtures: &[(&str, &str)] = &[
        ("qwen35_spec", "../oracle/qwen3_5/tiny-model/tiny.mcf"),
        (
            "qwen35_moe_spec",
            "../oracle/qwen3_5_moe/tiny-model/tiny.mcf",
        ),
        ("qwen4_moe_spec", "../oracle/qwen4_moe/tiny-model/tiny.mcf"),
        ("agnes_moe_spec", "../oracle/agnes_moe/tiny-model/tiny.mcf"),
        ("lfm2_moe_spec", "../oracle/lfm2_moe/tiny-model/tiny.mcf"),
        (
            "minicpm5_moe_spec",
            "../oracle/minicpm5_moe/tiny-model/tiny.mcf",
        ),
        ("muse_glimmer_spec", "../oracle/muse_glimmer/tiny.mcf"),
        ("inkling2_spec", "../oracle/inkling/tiny-model/tiny.mcf"),
        ("zaya_spec", "../oracle/zaya/tiny-model/tiny.mcf"),
        ("dory2_spec", "../oracle/dory2/tiny-model/tiny.mcf"),
    ];

    let opts = DeviceOptions {
        max_context: 64,
        host_routed_experts: true,
        ..DeviceOptions::default()
    };

    for &(spec, rel_path) in fixtures {
        let row = rows
            .iter()
            .find(|r| r.spec == spec)
            .unwrap_or_else(|| panic!("missing {spec} in docs/architecture-matrix.json"));
        let cuda = Cuda::new().expect("cuda");
        let mut model = match DeviceModel::load(cuda, manifest.join(rel_path), &opts) {
            Ok(model) => model,
            Err(mantle_cuda::DeviceError::Unsupported(reason)) => {
                assert!(
                    !row.cuda_prefill && !row.cuda_cb,
                    "{spec}: docs/architecture-matrix.json claims cuda_prefill={}/cuda_cb={}, but DeviceModel::load returned Unsupported({reason})",
                    row.cuda_prefill,
                    row.cuda_cb,
                );
                continue;
            }
            Err(e) => panic!("DeviceModel::load failed for {spec}: {e}"),
        };

        assert_eq!(
            model.supports_continuous_batch(),
            row.cuda_cb,
            "{spec}: docs/architecture-matrix.json cuda_cb={} disagrees with DeviceModel::supports_continuous_batch()={}",
            row.cuda_cb,
            model.supports_continuous_batch(),
        );

        let _ = model
            .prefill(&[1, 2, 3, 4])
            .unwrap_or_else(|e| panic!("prefill failed for {spec}: {e}"));
        assert_eq!(
            model.last_prefill().batched,
            row.cuda_prefill,
            "{spec}: docs/architecture-matrix.json cuda_prefill={} disagrees with DeviceModel batched prefill={}",
            row.cuda_prefill,
            model.last_prefill().batched,
        );
    }
}
