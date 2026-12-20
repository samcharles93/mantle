//! Handing a live single-sequence state to continuous batching keeps its
//! prefix: the moved sequence's next logits must match a single-sequence run
//! of the same tokens, and the model it left behind must restart cleanly.
//!
//! A control model that never saw the prompt's prefix must disagree, so the
//! check cannot pass on logits that ignore the carried state.

use std::path::{Path, PathBuf};

use mantle_cuda::{Cuda, DeviceModel, DeviceOptions, DeviceSequenceState};

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../oracle")
        .join(name)
        .join("tiny-model/tiny.mcf")
}

fn load(name: &str, host_routed_experts: bool) -> DeviceModel {
    let options = DeviceOptions {
        max_context: 128,
        host_routed_experts,
        ..DeviceOptions::default()
    };
    DeviceModel::load(Cuda::new().expect("CUDA"), fixture(name), &options).expect("device load")
}

/// Largest absolute difference over the largest reference magnitude.
fn relative(got: &[f32], want: &[f32]) -> f32 {
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-30);
    mantle_testkit::max_abs_diff_checked(got, want, "logits") / scale
}

fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(idx, _)| idx as u32)
        .unwrap_or(0)
}

fn check_transfer(name: &str, host_routed_experts: bool) {
    if Cuda::new().is_err() {
        eprintln!("skip: no CUDA device");
        return;
    }
    let _gpu_guard = mantle_testkit::gpu_lock();
    let prompt: Vec<u32> = vec![2, 3, 4, 5, 6, 7];
    let head: [u32; 2] = [8, 9];
    let rest: [u32; 2] = [10, 11];

    let mut reference = load(name, host_routed_experts);
    reference.prefill(&prompt).expect("ref prefill");
    for &tok in head.iter() {
        reference.forward_token(tok).expect("ref head forward");
    }
    reference.forward_token(rest[0]).expect("ref forward 0");
    let want = reference.forward_token(rest[1]).expect("ref forward 1");
    let want_token = argmax(&want);
    drop(reference);

    let mut model = load(name, host_routed_experts);
    model.prefill(&prompt).expect("model prefill");
    for &tok in head.iter() {
        model.forward_token(tok).expect("model solo forward");
    }
    let moved_at = prompt.len() + head.len();
    let mut seq = DeviceSequenceState::take_from(&mut model).expect("take_from");
    assert_eq!(seq.position(), moved_at, "{name}: sequence position moved");
    assert_eq!(model.position(), 0, "{name}: model restarts at position 0");

    let mut got = Vec::new();
    for &tok in rest.iter() {
        let mut seqs: Vec<&mut DeviceSequenceState> = vec![&mut seq];
        got = model.step_batch(&mut seqs, &[tok]).expect("batched step")[0].clone();
    }
    assert_eq!(seq.position(), moved_at + rest.len());

    let residual = relative(&got, &want);

    let mut control = load(name, host_routed_experts);
    control.prefill(&head).expect("control prefill");
    control.forward_token(rest[0]).expect("control forward 0");
    let control_logits = control.forward_token(rest[1]).expect("control forward 1");
    let without_prefix = relative(&got, &control_logits);
    eprintln!(
        "{name}: transfer residual {residual:.2e}, control {without_prefix:.2e}, argmax {}",
        argmax(&got) == want_token
    );
    assert!(
        without_prefix > 5e-2,
        "{name}: control without the prompt prefix is too close ({without_prefix:.2e})"
    );
    assert!(
        residual < 5e-3,
        "{name}: transferred state residual {residual:.2e} (control {without_prefix:.2e})"
    );
    assert_eq!(argmax(&got), want_token, "{name}: next token moved");
    drop(seq);
    drop(control);

    // The model left behind must restart from its fresh buffers rather than
    // replay a graph captured against the buffers it handed to the sequence.
    let mut fresh = load(name, host_routed_experts);
    fresh.prefill(&prompt).expect("fresh prefill");
    fresh.forward_token(head[0]).expect("fresh forward 0");
    let want_after = fresh.forward_token(head[1]).expect("fresh forward 1");

    model.reset().expect("reset after transfer");
    model.prefill(&prompt).expect("restart prefill");
    model.forward_token(head[0]).expect("restart forward 0");
    let got_after = model.forward_token(head[1]).expect("restart forward 1");
    let restart_residual = relative(&got_after, &want_after);
    eprintln!("{name}: restart residual {restart_residual:.2e}");
    assert!(
        restart_residual < 5e-3,
        "{name}: restart after transfer residual {restart_residual:.2e}"
    );
    assert_eq!(
        model.position(),
        prompt.len() + head.len(),
        "{name}: restart position"
    );
}

#[test]
fn cuda_attention_state_transfers_into_batching() {
    check_transfer("minicpm5_moe", true);
}

#[test]
fn cuda_shortconv_state_transfers_into_batching() {
    check_transfer("lfm2_moe", true);
}

#[test]
fn cuda_deltanet_state_transfers_into_batching() {
    check_transfer("qwen3_5", false);
}

#[test]
fn cuda_qwen4_state_transfers_into_batching() {
    check_transfer("qwen4_moe", true);
}
