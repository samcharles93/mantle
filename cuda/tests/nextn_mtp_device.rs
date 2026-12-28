//! Qwen4 `nextn_mtp` (`mtp.*`) device speculative decoding against plain CUDA
//! and CPU execution on the tiny oracle fixture.

use std::path::{Path, PathBuf};

use mantle_cuda::{Cuda, DeviceModel, DeviceOptions, VerifyRollbackMode, VerifyRollbackPolicy};
use mantle_decoding::sampler::{Sampler, SamplerConfig};
use mantle_engine::generate::{Decoder, Generator};
use mantle_engine::loader::{LoadOptions, load_model};
use mantle_engine::nextn_mtp::NextnMtpModel;

struct NoopDecoder;

impl Decoder for NoopDecoder {
    fn decode(&self, _ids: &[i32]) -> Result<String, String> {
        Ok(String::new())
    }
}

fn tiny_qwen4_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../oracle/qwen4_moe/tiny-model/tiny.mcf")
}

fn greedy_sampler() -> Sampler {
    Sampler::new(SamplerConfig {
        temperature: 0.0,
        seed: 42,
        ..SamplerConfig::default()
    })
}

#[test]
fn qwen4_nextn_mtp_cuda_matches_plain_greedy_across_steps() {
    let Ok(cuda) = Cuda::new() else {
        eprintln!("skip: no CUDA device");
        return;
    };
    let _guard = mantle_testkit::gpu_lock();
    let path = tiny_qwen4_path();
    let prompt = [5i32, 12, 3, 27, 8, 19];
    let limit = 16i64;

    let plain_opts = DeviceOptions {
        max_context: 64,
        host_routed_experts: true,
        ..DeviceOptions::default()
    };
    let plain_dev = DeviceModel::load(cuda, &path, &plain_opts).expect("load plain cuda");
    let mut plain_gen = Generator::new(plain_dev, greedy_sampler(), NoopDecoder, Vec::new());
    let (plain_ids, _) = plain_gen.run(&prompt, limit, None).expect("plain generate");
    drop(plain_gen);

    // Confirm wrong prompt diverges from `plain_ids` for discrimination.
    let cuda_wrong = Cuda::new().expect("cuda");
    let wrong_dev = DeviceModel::load(cuda_wrong, &path, &plain_opts).expect("load wrong cuda");
    let mut wrong_gen = Generator::new(wrong_dev, greedy_sampler(), NoopDecoder, Vec::new());
    let (wrong_ids, _) = wrong_gen
        .run(&[5, 12, 3, 27, 8, 20], limit, None)
        .expect("wrong generate");
    assert_ne!(
        wrong_ids[prompt.len()..],
        plain_ids[prompt.len()..],
        "wrong prompt did not diverge"
    );
    drop(wrong_gen);

    for steps in [1usize, 3] {
        let cuda_mtp = Cuda::new().expect("cuda");
        let mtp_opts = DeviceOptions {
            max_context: 64,
            host_routed_experts: true,
            mtp: true,
            mtp_steps: Some(steps),
            ..DeviceOptions::default()
        };
        let mtp_dev = DeviceModel::load(cuda_mtp, &path, &mtp_opts).expect("load mtp cuda");
        assert_eq!(mtp_dev.mtp_draft_tokens(), Some(steps));
        let mut mtp_gen = Generator::new(mtp_dev, greedy_sampler(), NoopDecoder, Vec::new());
        let (mtp_ids, stats) = mtp_gen.run(&prompt, limit, None).expect("mtp generate");
        eprintln!(
            "qwen4 cuda nextn_mtp steps={steps}: rounds={} drafted={} accepted={} mean={:.2}",
            stats.spec_rounds,
            stats.spec_drafted,
            stats.spec_accepted,
            if stats.spec_rounds > 0 {
                (stats.spec_accepted + stats.spec_rounds) as f64 / stats.spec_rounds as f64
            } else {
                0.0
            }
        );
        assert!(
            stats.spec_rounds > 0 && stats.spec_drafted > 0,
            "steps={steps} did not run speculative rounds: {stats:?}"
        );
        assert_eq!(
            mtp_ids, plain_ids,
            "CUDA nextn_mtp steps={steps} greedy mismatch"
        );

        // Reset and replay with token-by-token prefill fallback.
        mtp_gen.reset();
        mtp_gen.model_mut().inject_batch_alloc_failure(true);
        let (fallback_ids, fallback_stats) = mtp_gen
            .run(&prompt, limit, None)
            .expect("mtp fallback generate");
        assert!(
            !mtp_gen.model().last_prefill().batched,
            "expected token-by-token fallback prefill"
        );
        assert!(
            fallback_stats.spec_rounds > 0 && fallback_stats.spec_drafted > 0,
            "steps={steps} fallback did not run speculative rounds: {fallback_stats:?}"
        );
        assert_eq!(
            fallback_ids, plain_ids,
            "CUDA nextn_mtp steps={steps} fallback greedy mismatch"
        );

        // Stochastic sampling path.
        mtp_gen.reset();
        mtp_gen.model_mut().inject_batch_alloc_failure(false);
        mtp_gen.set_sampler(Sampler::new(SamplerConfig {
            seed: 42,
            temperature: 0.8,
            top_k: 40,
            top_p: 0.95,
            repeat_penalty: 1.0,
            ..Default::default()
        }));
        let (stoch_ids, stoch_stats) = mtp_gen
            .run(&prompt, limit, None)
            .expect("mtp stochastic generate");
        assert_eq!(stoch_ids.len(), prompt.len() + limit as usize);
        assert!(
            stoch_stats.spec_rounds > 0 && stoch_stats.spec_drafted > 0,
            "steps={steps} stochastic did not speculate: {stoch_stats:?}"
        );
    }
}

#[test]
fn qwen4_nextn_mtp_cuda_matches_cpu_and_supports_reset_and_checkpoints() {
    let Ok(cuda) = Cuda::new() else {
        eprintln!("skip: no CUDA device");
        return;
    };
    let _guard = mantle_testkit::gpu_lock();
    let path = tiny_qwen4_path();
    let prompt = [5i32, 12, 3, 27, 8, 19];
    let limit = 12i64;

    let cpu_opts = LoadOptions {
        load_mtp: true,
        ..LoadOptions::default()
    };
    let cpu_inst = load_model(&path, 64, &cpu_opts).expect("load cpu mtp");
    let cpu_model = NextnMtpModel::new(cpu_inst, Some(2)).expect("cpu nextn_mtp");
    let mut cpu_gen = Generator::new(cpu_model, greedy_sampler(), NoopDecoder, Vec::new());
    let (cpu_ids, _) = cpu_gen.run(&prompt, limit, None).expect("cpu generate");

    let cuda_opts = DeviceOptions {
        max_context: 64,
        host_routed_experts: true,
        mtp: true,
        mtp_steps: Some(2),
        ..DeviceOptions::default()
    };
    let device = DeviceModel::load(cuda, &path, &cuda_opts).expect("load cuda mtp");
    assert!(device.needs_checkpoint());
    let mut cuda_gen = Generator::new(device, greedy_sampler(), NoopDecoder, Vec::new());
    let (first_ids, first_stats) = cuda_gen.run(&prompt, limit, None).expect("cuda run 1");
    assert!(first_stats.spec_rounds > 0);
    assert_eq!(first_ids, cpu_ids, "CUDA nextn_mtp diverged from CPU");

    // Reset must clear nextn_mtp state cleanly for an identical replay.
    cuda_gen.reset();
    let (second_ids, _) = cuda_gen.run(&prompt, limit, None).expect("cuda run 2");
    assert_eq!(second_ids, first_ids, "reset left stale nextn_mtp state");

    // Checkpoint/rewind across a turn boundary must preserve MTP parity.
    cuda_gen.reset();
    {
        let device = cuda_gen.model_mut();
        let _ = device.prefill(&[5, 12, 3, 27]).expect("prefill prefix");
        device.checkpoint().expect("checkpoint");
        let _ = device.forward_token(8).expect("branch a");
        let _ = device.forward_token(19).expect("branch a 2");
        assert_eq!(device.rewind_to(4), Some(4));
    }
    let (cont_ids, cont_stats) = cuda_gen
        .run(&[8, 19], limit, None)
        .expect("continue from checkpoint");
    assert!(cont_stats.spec_rounds > 0);
    assert_eq!(
        cont_ids[2..],
        first_ids[prompt.len()..],
        "checkpoint rewind left stale nextn_mtp state"
    );
}

#[test]
fn qwen4_hybrid_replay_commit_block_matches_fresh_prefill() {
    let Ok(cuda) = Cuda::new() else {
        eprintln!("skip: no CUDA device");
        return;
    };
    let _guard = mantle_testkit::gpu_lock();
    let path = tiny_qwen4_path();
    let opts = DeviceOptions {
        max_context: 64,
        host_routed_experts: true,
        ..DeviceOptions::default()
    };
    let mut device = DeviceModel::load(cuda, &path, &opts).expect("load qwen4 cuda");

    let prefix = [5u32, 12, 3, 27, 8];
    let block = [19u32, 1, 15, 22, 7, 11, 2, 29];
    let probe = 9u32;
    let tail_follow = [13u32, 17, 23, 6, 14, 21];

    // Confirm Auto selects HybridSnapshot when VRAM headroom permits.
    let mut auto_dev = DeviceModel::load(Cuda::new().expect("cuda"), &path, &opts)
        .expect("load qwen4 auto rollback");
    let _ = auto_dev.prefill(&prefix).expect("auto prefix");
    let _ = auto_dev
        .forward_block(&block)
        .expect("auto forward_block")
        .expect("auto forward_block ok");
    assert_eq!(
        auto_dev.last_verify_rollback_mode(),
        VerifyRollbackMode::HybridSnapshot
    );
    auto_dev.commit_block(2).expect("auto commit 2");
    drop(auto_dev);

    for (policy, expected_mode) in [
        (
            VerifyRollbackPolicy::Replay,
            VerifyRollbackMode::HybridReplay,
        ),
        (
            VerifyRollbackPolicy::Snapshot,
            VerifyRollbackMode::HybridSnapshot,
        ),
    ] {
        device.set_verify_rollback_policy(policy);
        let mut prev_logits: Option<Vec<f32>> = None;
        let mut prev_sparse_logits: Option<Vec<f32>> = None;
        for keep in 0..=block.len() {
            device.reset().expect("reset ref");
            let mut ref_tokens = prefix.to_vec();
            ref_tokens.extend_from_slice(&block[..keep]);
            let _ = device.prefill(&ref_tokens).expect("ref prefill");
            let want = device.forward_token(probe).expect("ref probe");

            // For keep in {0, 1, 2} from prefix.len() == 5 (5 % 4 == 1), continue
            // decoding past pos >= 11 so restored VerifyDeviceState.qsa_tail[0]
            // (pos 4) is compressed into qsa_blocks[1] and scored sparsely.
            let want_sparse = if keep <= 2 {
                let mut last = want.clone();
                for &tok in &tail_follow {
                    last = device.forward_token(tok).expect("ref sparse follow");
                }
                Some(last)
            } else {
                None
            };

            device.reset().expect("reset test");
            let _ = device.prefill(&prefix).expect("test prefix");
            let _ = device
                .forward_block(&block)
                .expect("forward_block supported on qwen4")
                .expect("forward_block ok");
            assert_eq!(
                device.last_verify_rollback_mode(),
                expected_mode,
                "policy {policy:?} did not engage {expected_mode:?}"
            );
            device.commit_block(keep).expect("commit_block ok");
            let got = device.forward_token(probe).expect("test probe");

            let max_diff = want
                .iter()
                .zip(&got)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let wrong_diff = prev_logits
                .as_ref()
                .map(|prev| {
                    want.iter()
                        .zip(prev)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max)
                })
                .unwrap_or(0.0);
            eprintln!(
                "qwen4 {policy:?} keep={keep}/{}: max_diff={max_diff:.3e} wrong_prev_keep_diff={wrong_diff:.3e}",
                block.len()
            );
            assert!(
                max_diff < 1e-4,
                "{policy:?} keep={keep} diverged from fresh prefill: max_diff={max_diff}"
            );
            if keep > 0 {
                assert!(
                    wrong_diff > 1e-2,
                    "discrimination failed for {policy:?} keep={keep}: wrong_prev_keep_diff={wrong_diff}"
                );
            }
            if let Some(want_s) = want_sparse {
                let mut got_s = got;
                for &tok in &tail_follow {
                    got_s = device.forward_token(tok).expect("test sparse follow");
                }
                let sparse_diff = want_s
                    .iter()
                    .zip(&got_s)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    sparse_diff < 1e-4,
                    "{policy:?} keep={keep} sparse QSA tail follow diverged: max_diff={sparse_diff}"
                );
                if let Some(prev_s) = &prev_sparse_logits {
                    let s_wrong = want_s
                        .iter()
                        .zip(prev_s)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        s_wrong > 1e-2,
                        "sparse discrimination failed for {policy:?} keep={keep}: {s_wrong}"
                    );
                }
                prev_sparse_logits = Some(want_s);
            }
            prev_logits = Some(want);
        }

        // Verify a second consecutive block works cleanly after partial rollback
        // (no leaked armed flags or stale replay rows).
        device.reset().expect("reset consecutive");
        let _ = device.prefill(&prefix).expect("prefix 2");
        let _ = device
            .forward_block(&block)
            .expect("block 1")
            .expect("block 1 ok");
        assert_eq!(device.last_verify_rollback_mode(), expected_mode);
        device.commit_block(3).expect("commit 3");
        let block2 = [22u32, 7, 11, 2, 29, 6];
        let _ = device
            .forward_block(&block2)
            .expect("block 2")
            .expect("block 2 ok");
        assert_eq!(device.last_verify_rollback_mode(), expected_mode);
        device.commit_block(2).expect("commit 2");
        let got2 = device.forward_token(probe).expect("probe 2");

        device.reset().expect("reset ref 2");
        let mut seq = prefix.to_vec();
        seq.extend_from_slice(&block[..3]);
        seq.extend_from_slice(&block2[..2]);
        let _ = device.prefill(&seq).expect("ref prefill 2");
        let want2 = device.forward_token(probe).expect("ref probe 2");
        let diff2 = want2
            .iter()
            .zip(&got2)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("qwen4 {policy:?} consecutive blocks: max_diff={diff2:.3e}");
        assert!(diff2 < 1e-4, "consecutive {policy:?} diverged: {diff2}");
    }

    // Confirm EOS token (id 1) in block[1] alters logits vs non-EOS id 4.
    device.set_verify_rollback_policy(VerifyRollbackPolicy::Replay);
    device.reset().expect("reset eos check");
    let _ = device.prefill(&prefix).expect("eos prefix");
    let _ = device
        .forward_block(&[19, 1, 15, 22])
        .expect("eos block")
        .expect("eos block ok");
    device.commit_block(2).expect("eos commit");
    let eos_logits = device.forward_token(probe).expect("eos probe");
    device.reset().expect("reset non-eos check");
    let _ = device.prefill(&prefix).expect("non-eos prefix");
    let _ = device
        .forward_block(&[19, 4, 15, 22])
        .expect("non-eos block")
        .expect("non-eos block ok");
    device.commit_block(2).expect("non-eos commit");
    let non_eos_logits = device.forward_token(probe).expect("non-eos probe");
    let eos_diff = eos_logits
        .iter()
        .zip(&non_eos_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        eos_diff > 1e-2,
        "EOS vs non-EOS token in block did not discriminate: {eos_diff}"
    );
}

#[test]
fn qwen4_verify_alloc_failure_and_rewind_clear_rollback_state() {
    let Ok(cuda) = Cuda::new() else {
        eprintln!("skip: no CUDA device");
        return;
    };
    let _guard = mantle_testkit::gpu_lock();
    let path = tiny_qwen4_path();
    let opts = DeviceOptions {
        max_context: 64,
        host_routed_experts: true,
        draft_verify_rollback: VerifyRollbackPolicy::Replay,
        ..DeviceOptions::default()
    };

    // Finding 4: failing `take_decode_batch` on a fresh model must not leak `armed = true`.
    let mut fresh = DeviceModel::load(cuda, &path, &opts).expect("load fresh qwen4");
    let _ = fresh.prefill(&[5, 12, 3, 27]).expect("prefix");
    fresh.inject_batch_alloc_failure(true);
    let err = fresh
        .forward_block(&[19, 4, 15, 22])
        .expect("forward_block supported");
    assert!(err.is_err(), "expected injected batch alloc failure");
    fresh.inject_batch_alloc_failure(false);
    let _ = fresh
        .prefill(&[1u32; 16])
        .expect("prefill after failed verify block must not hit leaked armed flag");

    // Finding 6: rewind and direct forward_token invalidate pending verify blocks.
    let prefix = [5u32, 12, 3, 27, 8];
    let block_a = [19u32, 4, 15, 22, 7, 11, 2, 29];
    let block_b = [3u32, 6, 9, 12, 15, 18, 21, 24];
    fresh.reset().expect("reset");
    let _ = fresh.prefill(&prefix).expect("prefix");
    fresh.checkpoint().expect("checkpoint");
    let _ = fresh
        .forward_block(&block_a)
        .expect("block_a")
        .expect("block_a ok");
    assert!(fresh.rewind(prefix.len()), "rewind to checkpoint");
    let _ = fresh.prefill(&block_b).expect("block_b");
    assert!(
        fresh.commit_block(4).is_err(),
        "commit_block must fail after rewind + new prefill"
    );

    fresh.reset().expect("reset 2");
    let _ = fresh.prefill(&prefix).expect("prefix 2");
    let _ = fresh
        .forward_block(&block_a)
        .expect("block_a 2")
        .expect("block_a 2 ok");
    let _ = fresh.forward_token(3).expect("abandon with forward_token");
    assert!(
        fresh.commit_block(2).is_err(),
        "commit_block must fail after abandoning via forward_token"
    );
}
