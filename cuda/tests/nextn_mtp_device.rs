//! Qwen4 `nextn_mtp` (`mtp.*`) device speculative decoding against plain CUDA
//! and CPU execution on the tiny oracle fixture.

use std::path::{Path, PathBuf};

use mantle_cuda::{Cuda, DeviceModel, DeviceOptions};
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
