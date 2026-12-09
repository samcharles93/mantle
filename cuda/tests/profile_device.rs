//! The per-operation profile on a real model: one prefill and a few decode
//! tokens, with every operation kind present, call counts that follow from the
//! layer count, and times that fit inside the wall clock.
//!
//! Without a CUDA device or a container the test prints why it skipped.

// Model-loading tests: run with `--features full-parity`.
#![cfg(feature = "full-parity")]

use std::path::{Path, PathBuf};

use mantle_cuda::{Cuda, DeviceModel, DeviceOptions, Op, Stage};

const MODEL_DIR: &str = "/work/models/mcf";
const MODEL_FILE: &str = "Qwen3-0.6B.k4.mcf";
const PROMPT_TOKENS: usize = 96;
const DECODE_TOKENS: usize = 6;

fn load(profile: bool) -> Option<DeviceModel> {
    let dir = std::env::var("MANTLE_MODEL_DIR").unwrap_or_else(|_| MODEL_DIR.to_string());
    let path: PathBuf = Path::new(&dir).join(MODEL_FILE);
    if !path.exists() {
        mantle_testkit::skip!("skipping {MODEL_FILE}: {} does not exist", path.display());
        return None;
    }
    let cuda = match Cuda::new() {
        Ok(cuda) => cuda,
        Err(error) if error.is_unavailable() => {
            mantle_testkit::skip!("skipping profile device test: {error}");
            return None;
        }
        Err(error) => panic!("CUDA device exists but initialization failed: {error}"),
    };
    let options = DeviceOptions {
        max_context: 512,
        // Ambient `MANTLE_CUDA_GRAPHS` must not decide what this compares.
        graph_replay: false,
        profile,
        ..DeviceOptions::default()
    };
    Some(DeviceModel::load(cuda, &path, &options).expect("load"))
}

/// Prefill, then `DECODE_TOKENS` greedy-free steps over fixed token ids, so two
/// models can be compared without sampling.
fn run(model: &mut DeviceModel) -> Vec<f32> {
    let prompt: Vec<u32> = (100..100 + PROMPT_TOKENS as u32).collect();
    model.prefill(&prompt).expect("prefill");
    let mut logits = Vec::new();
    for step in 0..DECODE_TOKENS as u32 {
        logits = model.forward_token(1000 + step).expect("decode");
    }
    logits
}

#[test]
fn profile_table_covers_every_operation_of_a_dense_model() {
    let _gpu_guard = mantle_testkit::gpu_lock();
    let Some(mut model) = load(true) else { return };
    let layers = model.layer_count() as u64;
    let handle = model.profile_handle().expect("profiling was requested");
    run(&mut model);
    let table = handle.aggregate();
    eprintln!("{}", handle.report());

    let tokens = DECODE_TOKENS as u64;
    // Qwen3 projects Q, K and V separately, norms Q and K per head, and has no
    // projection bias, attention gate or recurrent block.
    let prefill = [
        (Op::Embed, 1),
        (Op::RmsNorm, 2 * layers + 1),
        (Op::QkvProj, 3 * layers),
        (Op::QkNormRope, 2 * layers),
        (Op::Attention, layers),
        (Op::OProj, layers),
        (Op::Residual, 2 * layers),
        (Op::GateUp, 2 * layers),
        (Op::Activation, layers),
        (Op::Down, layers),
        (Op::LmHead, 1),
    ];
    for (op, calls) in prefill {
        assert_eq!(table.calls(Stage::Prefill, op), calls, "prefill {op:?}");
    }
    // Decode fuses the Q, K and V matvecs into one timed group, and the gate
    // and up matvecs into another. Each residual add runs in one launch with
    // the norm after it (the next layer's, or the output norm after the last),
    // so only the first layer's norm stands alone. The activation and the
    // quantise ahead of the down projection share a launch too.
    let decode = [
        (Op::Embed, 1),
        (Op::RmsNorm, 1),
        (Op::ResidualNorm, 2 * layers),
        (Op::QkvProj, layers),
        (Op::QkNormRope, layers),
        (Op::Attention, layers),
        (Op::OProj, layers),
        (Op::Residual, 0),
        (Op::GateUp, layers),
        (Op::Activation, 0),
        (Op::ActivationQuant, layers),
        (Op::Down, layers),
        (Op::LmHead, 1),
    ];
    for (op, per_token) in decode {
        assert_eq!(
            table.calls(Stage::Decode, op),
            per_token * tokens,
            "decode {op:?}"
        );
    }
    assert!(
        table.calls(Stage::Prefill, Op::QuantizeActivations) > 0,
        "Prefill quantises its activations"
    );
    // Every dense decode producer (ResidualNorm, ActivationQuant, and fused
    // attention epilogue) now emits Q8 activations inline.
    assert_eq!(
        table.calls(Stage::Decode, Op::QuantizeActivations),
        0,
        "Decode fuses all activation quantisations into producers"
    );
    for stage in [Stage::Prefill, Stage::Decode] {
        assert_eq!(table.calls(stage, Op::Recurrent), 0);
    }

    for stage in [Stage::Prefill, Stage::Decode] {
        let timed = table.timed_seconds(stage);
        let wall = table.wall_seconds(stage);
        assert!(timed > 0.0, "{stage:?} recorded no device time");
        assert!(
            timed <= wall,
            "{stage:?}: operations sum to {timed} s but the phase took {wall} s"
        );
    }
    // A long prompt keeps the device busy; the untimed remainder is the host
    // gathering embeddings and allocating scratch.
    assert!(
        table.timed_seconds(Stage::Prefill) > 0.5 * table.wall_seconds(Stage::Prefill),
        "prefill spends most of its wall time in timed operations"
    );
}

#[test]
fn profiling_does_not_change_the_logits() {
    let _gpu_guard = mantle_testkit::gpu_lock();
    let Some(mut plain) = load(false) else { return };
    assert!(plain.profile_handle().is_none());
    let expected = run(&mut plain);
    drop(plain);
    let Some(mut profiled) = load(true) else {
        return;
    };
    let observed = run(&mut profiled);
    assert_eq!(expected.len(), observed.len());
    let differing = expected
        .iter()
        .zip(&observed)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert_eq!(
        differing, 0,
        "{differing} logits changed bits under profiling"
    );
}
