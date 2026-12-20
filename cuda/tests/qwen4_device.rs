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
fn mixed_qsa_chunk_matches_a_split_at_the_first_sparse_row() {
    let Ok(cuda) = Cuda::new() else { return };
    let _guard = mantle_testkit::gpu_lock();
    let (ids, dense) = read_fixture();
    let mut model =
        DeviceModel::load(cuda, oracle("tiny-model/tiny.mcf"), &options(true, 64)).unwrap();
    for untiled in [false, true] {
        model.force_untiled_prefill_attention(untiled);
        for start in [0, dense / 2] {
            for end in [dense + 1, dense + 2, ids.len() - 1] {
                let mut run = |split| {
                    model.reset().unwrap();
                    if start > 0 {
                        model.prefill(&ids[..start]).unwrap();
                    }
                    if split {
                        model.prefill(&ids[start..dense]).unwrap();
                    }
                    let from = if split { dense } else { start };
                    let logits = model.prefill(&ids[from..end]).unwrap();
                    if !split {
                        assert!(model.last_prefill().batched);
                    }
                    let next = model.forward_token(ids[end]).unwrap();
                    (logits, next)
                };
                let (want, after) = run(true);
                let (got, next) = run(false);
                let residual = relative(&got, &want).max(relative(&next, &after));
                let wrong = relative(&got, &after);
                eprintln!(
                    "untiled={untiled} {start}..{end}: residual {residual:e}, wrong position {wrong:e}"
                );
                assert!(residual < 1e-3 && wrong > 10.0 * residual);
            }
        }
    }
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

#[test]
fn qwen4_engram_vram_cache_eviction_and_draft_prefetch_are_bit_exact() {
    if Cuda::new().is_err() {
        eprintln!("skip: no CUDA device");
        return;
    }
    let _gpu_guard = mantle_testkit::gpu_lock();
    let (ids, _) = read_fixture();

    let cuda = Cuda::new().expect("cuda");
    let mut device =
        DeviceModel::load(cuda, oracle("tiny-model/tiny.mcf"), &options(true, 64)).expect("load");

    // 1. Uncached pinned + madvise baseline (capacity = 0).
    device
        .set_engram_vram_cache_rows(0)
        .expect("disable engram cache");
    assert_eq!(device.engram_cache_stats().capacity_rows, 0);
    let mut uncached_decode = Vec::new();
    for &token in &ids {
        uncached_decode.push(device.forward_token(token).expect("uncached token"));
    }
    device.reset().expect("reset");
    let uncached_prefill = device.prefill(&ids).expect("uncached prefill");

    // 2. Tiny VRAM cache (capacity = 4 rows, smaller than one token's heads)
    // forces heavy CLOCK evictions and uncached overflow within a single batch.
    device
        .set_engram_vram_cache_rows(4)
        .expect("tiny engram cache");
    device.reset().expect("reset");
    for (pos, &token) in ids.iter().enumerate() {
        let got = device.forward_token(token).expect("tiny cache token");
        for (j, (&a, &b)) in got.iter().zip(&uncached_decode[pos]).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "tiny-cache decode diverged at pos={pos} idx={j}: {a} vs {b}"
            );
        }
    }
    let tiny_stats = device.engram_cache_stats();
    assert!(
        tiny_stats.evictions > 0,
        "expected CLOCK evictions under 4-row cache: {tiny_stats:?}"
    );
    device.reset().expect("reset");
    let tiny_prefill = device.prefill(&ids).expect("tiny cache prefill");
    for (j, (&a, &b)) in tiny_prefill.iter().zip(&uncached_prefill).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "tiny-cache prefill diverged at idx={j}: {a} vs {b}"
        );
    }

    // 3. Full VRAM cache + read-only draft prefetch: prefetching the first 8
    // tokens must populate VRAM slots without advancing history, turn the
    // subsequent decode of those 8 tokens into 100% VRAM hits, and match
    // uncached logits bit-for-bit.
    device
        .set_engram_vram_cache_rows(256)
        .expect("full engram cache");
    device.reset().expect("reset");
    device
        .prefetch_engram_tokens(&ids[..8])
        .expect("draft prefetch");
    let after_pf = device.engram_cache_stats();
    assert!(
        after_pf.prefetch_inserts > 0,
        "draft prefetch inserted no rows: {after_pf:?}"
    );
    assert_eq!(after_pf.misses, 0, "prefetch must not count as demand miss");

    for (pos, &token) in ids[..8].iter().enumerate() {
        let got = device.forward_token(token).expect("prefetched token");
        for (j, (&a, &b)) in got.iter().zip(&uncached_decode[pos]).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "prefetched decode diverged at pos={pos} idx={j}: {a} vs {b}"
            );
        }
    }
    let after_decode = device.engram_cache_stats();
    assert!(
        after_decode.hits >= after_pf.prefetch_inserts,
        "expected VRAM hits from prefetched rows: {after_decode:?}"
    );
    assert_eq!(
        after_decode.misses, 0,
        "all 8 prefetched tokens should hit VRAM with zero demand misses: {after_decode:?}"
    );

    // Negative discrimination check: consecutive positions must differ strongly.
    let diff_next = relative(&uncached_decode[0], &uncached_decode[1]);
    assert!(
        diff_next > 1e-2,
        "fixture positions did not discriminate: {diff_next:.2e}"
    );
}

/// Cycles the fixture ids into a prompt longer than the tiny indexer budget.
/// Every id stays inside the small vocabulary and both the device paths and
/// the CPU reference see the same stream, so any divergence is a path bug.
fn long_prompt(ids: &[u32], len: usize) -> Vec<u32> {
    (0..len).map(|i| ids[i % ids.len()]).collect()
}

fn cpu_logits_at(tokens: &[u32], context: usize) -> Vec<Vec<f32>> {
    let instance = load_model(
        oracle("tiny-model/tiny.mcf"),
        context,
        &LoadOptions::default(),
    )
    .expect("cpu load");
    let mut model = Model::new(instance).expect("cpu model");
    tokens
        .iter()
        .map(|&token| model.forward_token(token as i32).expect("cpu token"))
        .collect()
}

/// The batched prefill path must hold at prompts far past the QSA budget, and
/// the token-by-token fallback it can take must produce the same last-row
/// logits. A TTFT change rides on exactly this parity: forcing a scratch
/// allocation failure drives the serial path over one prompt, capping the row
/// count drives many chunks through one batched call, and both are held to
/// the CPU reference and to each other.
#[test]
fn qwen4_serial_fallback_and_row_capped_chunking_match_at_scale() {
    if Cuda::new().is_err() {
        eprintln!("skip: no CUDA device");
        return;
    }
    let _gpu_guard = mantle_testkit::gpu_lock();
    let (ids, dense) = read_fixture();
    assert!(
        dense > 0 && ids.len() > dense,
        "fixture must cross the QSA threshold"
    );

    // The tiny model's configured maximum context. A prompt several times the
    // indexer budget fits inside it with room for many chunk crossings.
    let context = 128;
    let prompt = long_prompt(&ids, 96);
    assert!(
        prompt.len() > 4 * dense,
        "prompt must run far past the QSA threshold"
    );

    let cuda = Cuda::new().expect("cuda");
    let mut device =
        DeviceModel::load(cuda, oracle("tiny-model/tiny.mcf"), &options(true, context))
            .expect("load");
    let want = cpu_logits_at(&prompt, context);
    let target = want.last().expect("last reference row");

    // A forced batch-scratch allocation failure sends the whole prompt through
    // the token-by-token path with a discriminating reason.
    device.reset().expect("reset before serial prefill");
    device.inject_batch_alloc_failure(true);
    let serial = device.prefill(&prompt).expect("serial prefill");
    device.inject_batch_alloc_failure(false);
    let stats = device.last_prefill();
    assert!(
        !stats.batched,
        "the injected failure forced the token-by-token path: {stats:?}"
    );
    let reason = stats.fallback_reason.clone().expect("fallback reason");
    assert!(
        reason.contains("allocate"),
        "unexpected fallback reason: {reason}"
    );
    let serial_residual = relative(&serial, target);
    eprintln!(
        "qwen4 serial prefill ({} tokens): residual {serial_residual:.2e}, reason: {reason}",
        prompt.len()
    );
    assert!(
        serial_residual < 1e-3,
        "serial prefill residual {serial_residual:.2e}"
    );

    // A low row cap splits one call into chunks that cross block boundaries
    // and the QSA budget repeatedly without a second load or reset.
    device.reset().expect("reset before capped chunked prefill");
    device.cap_prefill_batch_rows(16);
    let chunked = device.prefill(&prompt).expect("capped chunked prefill");
    device.cap_prefill_batch_rows(0);
    let stats = device.last_prefill();
    assert!(
        stats.batched,
        "row-capped prompt must stay batched: {stats:?}"
    );
    assert_eq!(stats.chunk_rows, 16);
    assert_eq!(stats.chunks, prompt.len().div_ceil(16), "chunk count");
    let chunked_residual = relative(&chunked, target);
    eprintln!(
        "qwen4 row-capped chunked prefill: {} chunks of {} rows, residual {chunked_residual:.2e}",
        stats.chunks, stats.chunk_rows
    );
    assert!(
        chunked_residual < 1e-3,
        "capped chunked prefill residual {chunked_residual:.2e}"
    );

    // The two paths must agree at the last position; this is the parity a TTFT
    // change on the batched path rides on.
    let cross = relative(&chunked, &serial);
    eprintln!("qwen4 batched-vs-serial last-row diff: {cross:.2e}");
    assert!(
        cross < 1e-3,
        "batched and serial prefill disagree: {cross:.2e}"
    );

    // Negative discrimination at this scale: the neighbouring position must be
    // far away relative to both residuals.
    let neighbour = want.get(want.len() - 2).expect("second-to-last row");
    assert!(
        relative(&chunked, neighbour) > 10.0 * cross.max(serial_residual),
        "residual cannot discriminate positions at this scale"
    );
}

/// A row-capped multi-chunk prefill whose chunks start at a non-zero position
/// and straddle the tiny model's sparse boundary inside one chunk must land on
/// the same logits as one uncapped call from position zero. The production
/// warm path slices prompts across calls, so chunk boundaries that begin mid-
/// history and cross the QSA threshold are a real combination, not a synthetic
/// one.
#[test]
fn qwen4_row_capped_prefill_after_position_offset_matches_single_call() {
    if Cuda::new().is_err() {
        eprintln!("skip: no CUDA device");
        return;
    }
    let _gpu_guard = mantle_testkit::gpu_lock();
    let (ids, dense) = read_fixture();
    assert!(
        dense > 0 && ids.len() > dense,
        "fixture must cross the QSA threshold"
    );

    // The tiny config's first sparse position is (budget/compress_ratio + 1)
    // * compress_ratio - 1 = 11; an 8-token prefix leaves rows past it inside
    // the second call, and a 4-row cap puts that crossing mid-chunk.
    let context = 64;
    assert!(ids.len() <= context);
    let cuda = Cuda::new().expect("cuda");
    let mut device =
        DeviceModel::load(cuda, oracle("tiny-model/tiny.mcf"), &options(true, context))
            .expect("load");

    device.reset().expect("reset before reference prefill");
    let want = cpu_logits_at(&ids, context);
    let target = want.last().expect("last reference row");

    // Reference: one uncapped call from position zero.
    device.reset().expect("reset before single prefill");
    let single = device.prefill(&ids).expect("single prefill");
    assert!(
        device.last_prefill().batched,
        "reference must take the batched path"
    );

    // Candidate: an 8-token prefix, then a row-capped continuation whose first
    // chunk already sits past position 8 and whose chunks cross 11 internally.
    device.reset().expect("reset before offset prefill");
    device.prefill(&ids[..8]).expect("prefix prefill");
    assert!(
        device.last_prefill().batched,
        "prefix must take the batched path"
    );
    device.cap_prefill_batch_rows(4);
    let offset = device.prefill(&ids[8..]).expect("offset chunked prefill");
    device.cap_prefill_batch_rows(0);
    let stats = device.last_prefill();
    assert!(
        stats.batched,
        "offset continuation must stay batched: {stats:?}"
    );
    assert_eq!(stats.chunk_rows, 4, "row cap must drive the chunk size");
    assert_eq!(stats.chunks, (ids.len() - 8).div_ceil(4), "chunk count");

    let single_residual = relative(&single, target);
    let offset_residual = relative(&offset, target);
    let cross = relative(&offset, &single);
    eprintln!(
        "qwen4 offset chunked prefill: {} chunks from pos 8, residual vs cpu {offset_residual:.2e}, vs single {cross:.2e}",
        stats.chunks
    );
    assert!(
        single_residual < 1e-3,
        "single prefill residual {single_residual:.2e}"
    );
    assert!(
        offset_residual < 1e-3,
        "offset chunked prefill residual {offset_residual:.2e}"
    );
    assert!(
        cross < 1e-3,
        "offset and single prefill disagree: {cross:.2e}"
    );
}
