//! Handing a live single-sequence state to continuous batching keeps its
//! prefix: the moved sequence's next logits must match a single-sequence run
//! of the same tokens, and the model it left behind must restart cleanly.
//!
//! A control model that never saw the prompt's prefix must disagree, so the
//! check cannot pass on logits that ignore the carried state.

use std::path::{Path, PathBuf};

use mantle_cuda::{
    Cuda, DEFAULT_PINNED_CHUNK_BYTES, DeviceKvType, DeviceModel, DeviceOptions,
    DeviceSequenceState, PinnedChunkPool,
};

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../oracle")
        .join(name)
        .join("tiny-model/tiny.mcf")
}

fn load_with_kv(name: &str, host_routed_experts: bool, kv_type: DeviceKvType) -> DeviceModel {
    let options = DeviceOptions {
        max_context: 128,
        host_routed_experts,
        kv_type,
        ..DeviceOptions::default()
    };
    DeviceModel::load(Cuda::new().expect("CUDA"), fixture(name), &options).expect("device load")
}

fn load(name: &str, host_routed_experts: bool) -> DeviceModel {
    load_with_kv(name, host_routed_experts, DeviceKvType::F16)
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

fn check_park_and_restore(name: &str, host_routed_experts: bool, kv_type: DeviceKvType) {
    check_park_and_restore_with_budget(name, host_routed_experts, kv_type, 64 * 1024 * 1024);
}

fn check_park_and_restore_with_budget(
    name: &str,
    host_routed_experts: bool,
    kv_type: DeviceKvType,
    pool_bytes: usize,
) {
    if Cuda::new().is_err() {
        eprintln!("skip: no CUDA device");
        return;
    }
    let _gpu_guard = mantle_testkit::gpu_lock();
    let mut model = load_with_kv(name, host_routed_experts, kv_type);
    let pool = PinnedChunkPool::new(pool_bytes, DEFAULT_PINNED_CHUNK_BYTES);

    let prompt_a_head: Vec<u32> = vec![2, 3, 4, 5];
    let prompt_a_mid: Vec<u32> = vec![6, 7, 8, 9, 10, 11, 12, 13];
    let cont_a: [u32; 2] = [14, 15];
    let prompt_b: Vec<u32> = (16..34).collect();

    // Reference sequence A without parking.
    let mut ref_seq = DeviceSequenceState::new(&model).expect("ref seq");
    model
        .prefill_sequence(&mut ref_seq, &prompt_a_head)
        .expect("ref head");
    for &tok in &prompt_a_mid {
        model
            .step_batch(&mut [&mut ref_seq], &[tok])
            .expect("ref mid");
    }
    let mut want = Vec::new();
    for &tok in &cont_a {
        want = model
            .step_batch(&mut [&mut ref_seq], &[tok])
            .expect("ref cont")[0]
            .clone();
    }
    drop(ref_seq);

    // Sequence A: park at short pos, advance, park again to verify host_bytes scales with pos.
    let mut slot = DeviceSequenceState::new(&model).expect("slot");
    model
        .prefill_sequence(&mut slot, &prompt_a_head)
        .expect("slot head");
    let footprint = model
        .estimate_parked_footprint(&slot, DEFAULT_PINNED_CHUNK_BYTES)
        .expect("estimate");
    let parked_short = model
        .park_sequence_async(&pool, &mut slot, &mut |_| {})
        .expect("park short");
    assert_eq!(parked_short.pos(), prompt_a_head.len());
    assert_eq!(footprint.host_bytes, parked_short.host_bytes());
    model.drain_copy_streams().expect("drain short park");

    for &tok in &prompt_a_mid {
        model
            .step_batch(&mut [&mut slot], &[tok])
            .expect("slot mid");
    }
    let estimate_a = model
        .estimate_parked_footprint(&slot, DEFAULT_PINNED_CHUNK_BYTES)
        .expect("estimate A");
    let parked_a = model
        .park_sequence_async(&pool, &mut slot, &mut |_| {})
        .expect("park A");
    assert_eq!(parked_a.pos(), prompt_a_head.len() + prompt_a_mid.len());
    assert_eq!(estimate_a.host_bytes, parked_a.host_bytes());
    assert!(
        parked_short.host_bytes() < parked_a.host_bytes(),
        "{name} ({kv_type:?}): expected host_bytes to scale with pos ({} < {})",
        parked_short.host_bytes(),
        parked_a.host_bytes()
    );

    // Re-admit the parked snapshot before the park D2H has been drained.
    let readmit = DeviceSequenceState::new(&model).expect("readmit slot");
    let pending_readmit = model
        .restore_parked_sequence_async(&pool, &parked_a, readmit)
        .expect("rapid readmit");
    let mut readmit = pending_readmit
        .attach_to_primary(&model)
        .expect("attach readmit");
    let mut got_readmit = Vec::new();
    for &tok in &cont_a {
        got_readmit = model
            .step_batch(&mut [&mut readmit], &[tok])
            .expect("readmit cont")[0]
            .clone();
    }
    let readmit_mismatch = got_readmit
        .iter()
        .zip(want.iter())
        .position(|(a, b)| a.to_bits() != b.to_bits());
    assert!(
        readmit_mismatch.is_none(),
        "{name} ({kv_type:?}): rapid readmit diverged at {:?}",
        readmit_mismatch
    );

    // Overwrite the same VRAM slot with sequence B.
    slot.reset();
    model
        .prefill_sequence(&mut slot, &prompt_b)
        .expect("prefill B");
    model.step_batch(&mut [&mut slot], &[34]).expect("decode B");
    model.drain_copy_streams().expect("drain B");

    // Restore parked A into the same recycled slot and continue decode.
    let pending = model
        .restore_parked_sequence_async(&pool, &parked_a, slot)
        .expect("restore A");
    slot = pending.attach_to_primary(&model).expect("attach A");
    assert_eq!(slot.position(), parked_a.pos());

    let mut got = Vec::new();
    for &tok in &cont_a {
        got = model
            .step_batch(&mut [&mut slot], &[tok])
            .expect("slot cont")[0]
            .clone();
    }

    assert_eq!(got.len(), want.len(), "{name} ({kv_type:?}): logits len");
    let mismatched = got
        .iter()
        .zip(want.iter())
        .enumerate()
        .find(|(_, (a, b))| a.to_bits() != b.to_bits());
    assert!(
        mismatched.is_none(),
        "{name} ({kv_type:?}): parked restore diverged at {:?}",
        mismatched.map(|(i, (a, b))| (i, *a, *b))
    );
    model.drain_copy_streams().expect("drain copy streams");
}

#[test]
fn cuda_attention_f16_park_and_restore_is_bit_identical() {
    check_park_and_restore("minicpm5_moe", true, DeviceKvType::F16);
}

#[test]
fn cuda_concurrent_snapshot_keeps_active_seq_and_seeds_peer_bit_identical() {
    let _gpu_guard = mantle_testkit::gpu_lock();
    let mut model = load_with_kv("minicpm5_moe", true, DeviceKvType::F16);
    let prefix = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    let suffix_a = [20u32, 21, 22];
    let suffix_b = [30u32, 31, 32];

    // Reference full prefills for both peers.
    let mut ref_a = DeviceSequenceState::new(&model).expect("ref a");
    let whole_a: Vec<u32> = [prefix.as_slice(), suffix_a.as_slice()].concat();
    let want_a = model
        .prefill_sequence(&mut ref_a, &whole_a)
        .expect("ref prefill a");
    let mut ref_b = DeviceSequenceState::new(&model).expect("ref b");
    let whole_b: Vec<u32> = [prefix.as_slice(), suffix_b.as_slice()].concat();
    let want_b = model
        .prefill_sequence(&mut ref_b, &whole_b)
        .expect("ref prefill b");

    // Live peer A prefills prefix, snapshots while staying active, and continues.
    let pool = PinnedChunkPool::new(8 * 1024 * 1024, DEFAULT_PINNED_CHUNK_BYTES);
    let mut seq_a = DeviceSequenceState::new(&model).expect("seq a");
    model
        .prefill_sequence(&mut seq_a, &prefix)
        .expect("prefill prefix");
    let mut noop_evict = |_: usize| {};
    let snap = model
        .snapshot_active_sequence_async(&pool, &mut seq_a, &mut noop_evict)
        .expect("snapshot active seq a");

    // Peer B restores from the live snapshot while A is still active and decodes.
    let seq_b_empty = DeviceSequenceState::new(&model).expect("seq b");
    let pending_b = model
        .restore_parked_sequence_async(&pool, &snap, seq_b_empty)
        .expect("restore peer b");
    let mut seq_b = pending_b.attach_to_primary(&model).expect("attach peer b");

    let got_a = model
        .prefill_sequence(&mut seq_a, &suffix_a)
        .expect("continue active a");
    let got_b = model
        .prefill_sequence(&mut seq_b, &suffix_b)
        .expect("continue seeded b");

    assert_eq!(
        got_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        want_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "active sequence diverged after live snapshot"
    );
    assert_eq!(
        got_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        want_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "concurrently seeded peer diverged from fresh prefill"
    );
    model.drain_copy_streams().expect("drain copy streams");
}

#[test]
fn cuda_attention_q8_park_and_restore_is_bit_identical() {
    check_park_and_restore("qwen3_5", false, DeviceKvType::Q8);
}

#[test]
fn cuda_shortconv_park_and_restore_is_bit_identical() {
    check_park_and_restore("lfm2_moe", true, DeviceKvType::F16);
}

#[test]
fn cuda_deltanet_park_and_restore_is_bit_identical() {
    check_park_and_restore("qwen3_5", false, DeviceKvType::F16);
}

#[test]
fn cuda_qwen4_park_and_restore_is_bit_identical() {
    check_park_and_restore("qwen4_moe", true, DeviceKvType::F16);
}

#[test]
fn cuda_park_and_restore_pageable_fallback_is_bit_identical() {
    check_park_and_restore_with_budget("minicpm5_moe", true, DeviceKvType::F16, 0);
}

#[test]
fn cuda_inkling2_state_transfers_into_batching() {
    check_transfer("inkling", true);
}

#[test]
fn cuda_dory2_state_transfers_into_batching() {
    check_transfer("dory2", false);
}

#[test]
fn cuda_inkling2_park_and_restore_is_bit_identical() {
    check_park_and_restore("inkling", true, DeviceKvType::F16);
}

#[test]
fn cuda_dory2_park_and_restore_is_bit_identical() {
    check_park_and_restore("dory2", false, DeviceKvType::F16);
}

fn check_multi_seq_step_batch(name: &str, host_routed_experts: bool, kv_type: DeviceKvType) {
    if Cuda::new().is_err() {
        eprintln!("skip: no CUDA device");
        return;
    }
    let _gpu_guard = mantle_testkit::gpu_lock();
    let prompts: [Vec<u32>; 3] = [
        vec![2, 3, 4],
        vec![5, 6, 7, 8, 9, 10, 11],
        vec![12, 13, 14, 15, 16],
    ];
    let step_toks: [[u32; 3]; 3] = [[17, 18, 19], [20, 21, 22], [23, 24, 25]];

    let mut ref_model = load_with_kv(name, host_routed_experts, kv_type);
    let mut want = vec![Vec::new(); prompts.len()];
    for s in 0..prompts.len() {
        ref_model.reset().expect("ref reset");
        ref_model.prefill(&prompts[s]).expect("ref prefill");
        for step in &step_toks {
            want[s] = ref_model.forward_token(step[s]).expect("ref forward");
        }
    }
    drop(ref_model);

    let mut batch_model = load_with_kv(name, host_routed_experts, kv_type);
    assert!(
        batch_model.supports_continuous_batch(),
        "{name} ({kv_type:?}): expected supports_continuous_batch() == true"
    );
    let mut seqs: Vec<DeviceSequenceState> = (0..prompts.len())
        .map(|_| DeviceSequenceState::new(&batch_model).expect("seq new"))
        .collect();
    for (seq, prompt) in seqs.iter_mut().zip(&prompts) {
        batch_model
            .prefill_sequence(seq, prompt)
            .expect("prefill_sequence");
    }
    let mut got = Vec::new();
    for step in &step_toks {
        let mut refs: Vec<&mut DeviceSequenceState> = seqs.iter_mut().collect();
        got = batch_model.step_batch(&mut refs, step).expect("step_batch");
    }
    for s in 0..prompts.len() {
        assert_eq!(
            seqs[s].position(),
            prompts[s].len() + step_toks.len(),
            "{name} ({kv_type:?}): seq {s} position"
        );
        let residual = relative(&got[s], &want[s]);
        let wrong = relative(&got[s], &want[(s + 1) % prompts.len()]);
        assert!(
            wrong > 1e-2,
            "{name} ({kv_type:?}): seq {s} discrimination too small ({wrong:.2e})"
        );
        assert!(
            residual < 5e-3,
            "{name} ({kv_type:?}): seq {s} batch residual {residual:.2e} (wrong {wrong:.2e})"
        );
        assert_eq!(
            argmax(&got[s]),
            argmax(&want[s]),
            "{name} ({kv_type:?}): seq {s} argmax mismatch"
        );
    }
}

#[test]
fn cuda_inkling2_continuous_batch_matches_serial_decode() {
    check_multi_seq_step_batch("inkling", true, DeviceKvType::F16);
}

#[test]
fn cuda_dory2_continuous_batch_matches_serial_decode() {
    check_multi_seq_step_batch("dory2", false, DeviceKvType::F16);
}
