//! Runtime verification that `ContinuousBatcher::supports` matches the
//! expected capabilities on the tiny oracle checkpoints.

use std::path::Path;

use mantle_engine::batch_decode::ContinuousBatcher;
use mantle_engine::forward::Model as DenseModel;
use mantle_engine::loader::{LoadOptions, load_model};

#[test]
fn continuous_batcher_support_matches_oracle_fixtures() {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));

    // Attention-only MoE (MiniCPM5): supported.
    let minicpm5 = DenseModel::new(
        load_model(
            manifest.join("../oracle/minicpm5_moe/tiny-model/tiny.mcf"),
            64,
            &LoadOptions::default(),
        )
        .expect("load minicpm5"),
    )
    .expect("dense minicpm5");
    assert!(ContinuousBatcher::supports(&minicpm5));

    // Hybrid short-conv + MoE (LFM2/LFM3 family): supported.
    let lfm2 = DenseModel::new(
        load_model(
            manifest.join("../oracle/lfm2_moe/tiny-model/tiny.mcf"),
            64,
            &LoadOptions::default(),
        )
        .expect("load lfm2"),
    )
    .expect("dense lfm2");
    assert!(ContinuousBatcher::supports(&lfm2));

    // DeltaNet + QSA (Qwen4): refused until delta_net/qsa batching lands.
    let qwen4 = DenseModel::new(
        load_model(
            manifest.join("../oracle/qwen4_moe/tiny-model/tiny.mcf"),
            64,
            &LoadOptions::default(),
        )
        .expect("load qwen4"),
    )
    .expect("dense qwen4");
    assert!(!ContinuousBatcher::supports(&qwen4));
}
