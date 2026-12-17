//! Rewinding the device model keeps a prefix of its KV cache, so a prompt that
//! changes partway prefills only its tail. The tail's logits must match a fresh
//! device prefill of the whole prompt, and must not match running the tail on
//! top of the old prompt, which is what a rewind that failed to move the
//! position would do.
//!
//! The tiny MiniCPM5 checkpoint is attention-only and rewinds; the tiny
//! LFM2-MoE checkpoint has short-conv layers and refuses. Both route their
//! experts on the host, which leaves the attention path on the device.
//!
//! Without a CUDA device the test prints why it skipped.

use std::path::{Path, PathBuf};

use mantle_cuda::{Cuda, DeviceKvType, DeviceModel, DeviceOptions};
use mantle_decoding::sampler::{Sampler, SamplerConfig};
use mantle_engine::generate::{Decoder, Generator, Model};

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../oracle")
        .join(name)
        .join("tiny-model/tiny.mcf")
}

fn load(name: &str) -> DeviceModel {
    let options = DeviceOptions {
        max_context: 64,
        host_routed_experts: true,
        ..DeviceOptions::default()
    };
    DeviceModel::load(Cuda::new().expect("CUDA"), fixture(name), &options).expect("device load")
}

fn tokens(seed: i32, n: i32) -> Vec<i32> {
    (0..n).map(|i| (seed + i * 7) % 60 + 2).collect()
}

/// Largest absolute difference over the largest reference magnitude.
fn relative(got: &[f32], want: &[f32]) -> f32 {
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-30);
    mantle_testkit::max_abs_diff_checked(got, want, "logits") / scale
}

#[test]
fn a_rewound_device_prefill_matches_a_fresh_one() {
    if Cuda::new().is_err() {
        eprintln!("skip: no CUDA device");
        return;
    }
    let _gpu_guard = mantle_testkit::gpu_lock();
    let (kept, dropped, tail) = (tokens(1, 12), tokens(30, 10), tokens(50, 8));

    let mut fresh = load("minicpm5_moe");
    let want = Model::prefill(&mut fresh, &[kept.as_slice(), &tail].concat()).expect("fresh");
    drop(fresh);

    let mut model = load("minicpm5_moe");
    Model::prefill(&mut model, &[kept.as_slice(), &dropped].concat()).expect("first prefill");
    assert!(
        Model::rewind(&mut model, kept.len()),
        "an attention-only model rewinds"
    );
    let got = Model::prefill(&mut model, &tail).expect("tail prefill");
    assert!(
        !Model::rewind(&mut model, 64),
        "a position past the current one"
    );
    drop(model);

    let mut stale = load("minicpm5_moe");
    Model::prefill(&mut stale, &[kept.as_slice(), &dropped].concat()).expect("first prefill");
    let wrong = Model::prefill(&mut stale, &tail).expect("stale tail");

    let residual = relative(&got, &want);
    let without_rewind = relative(&wrong, &want);
    eprintln!("rewound {residual:.2e}, without the rewind {without_rewind:.2e}");
    // Measured 0 on an RTX 3050 Laptop (sm_86). The bound leaves room for a
    // prefill path that attends to the kept rows before rounding them into the
    // F16 cache, where the rewound prefill reads them back from it.
    assert!(residual < 5e-3, "rewound residual {residual:.2e}");
    assert!(
        without_rewind > 5e-2,
        "the check cannot tell: {without_rewind:.2e}"
    );
}

#[test]
fn a_recurrent_device_model_refuses_to_rewind() {
    if Cuda::new().is_err() {
        eprintln!("skip: no CUDA device");
        return;
    }
    let _gpu_guard = mantle_testkit::gpu_lock();
    let mut model = load("lfm2_moe");
    Model::prefill(&mut model, &tokens(1, 12)).expect("prefill");
    assert!(
        !Model::rewind(&mut model, 4),
        "short-conv state has no earlier copy"
    );
}

fn check_checkpoint_rewind_gpu(name: &str, kept_len: usize, tol: f32) {
    if Cuda::new().is_err() {
        eprintln!("skip: no CUDA device");
        return;
    }
    let _gpu_guard = mantle_testkit::gpu_lock();
    let (kept, dropped, tail) = (tokens(3, kept_len as i32), tokens(29, 10), tokens(47, 8));

    let mut fresh = load(name);
    let want = Model::prefill(&mut fresh, &[kept.as_slice(), &tail].concat()).expect("fresh");
    drop(fresh);

    let mut model = load(name);
    assert!(
        Model::needs_checkpoint(&model),
        "{name} requires checkpointing"
    );
    Model::prefill(&mut model, &kept).expect("kept prefill");
    Model::checkpoint(&mut model);
    Model::prefill(&mut model, &dropped).expect("dropped prefill");
    // Uncheckpointed intermediate position refuses exact `rewind`, while
    // `rewind_to` lands cleanly on the saved checkpoint at `kept_len`.
    assert!(!Model::rewind(&mut model, kept_len + 3));
    assert_eq!(Model::rewind_to(&mut model, kept_len + 3), Some(kept_len));
    let got = Model::prefill(&mut model, &tail).expect("tail prefill");
    drop(model);

    let mut stale = load(name);
    Model::prefill(&mut stale, &[kept.as_slice(), &dropped].concat()).expect("stale prefill");
    let wrong = Model::prefill(&mut stale, &tail).expect("stale tail");

    let residual = relative(&got, &want);
    let without_rewind = relative(&wrong, &want);
    eprintln!("{name} gpu checkpoint rewind {residual:.2e}, stale {without_rewind:.2e}");
    assert!(residual < tol, "{name}: rewound residual {residual:.2e}");
    assert!(
        without_rewind > 1e-2,
        "{name}: check cannot tell ({without_rewind:.2e})"
    );
}

#[test]
fn checkpoints_enable_gpu_rewind_for_recurrent_qsa_and_looped() {
    check_checkpoint_rewind_gpu("lfm2_moe", 12, 5e-3);
    // kept_len=12 exceeds qwen4_moe's tiny indexer_budget (8), exercising DeltaNet + QSA + ngram.
    check_checkpoint_rewind_gpu("qwen4_moe", 12, 5e-3);
    // kept_len=12 wraps inkling's tiny sliding_window_size (8), exercising looped + conv + ring KV.
    check_checkpoint_rewind_gpu("inkling", 12, 5e-3);
}

struct StubDecoder;

impl Decoder for StubDecoder {
    fn decode(&self, _ids: &[i32]) -> Result<String, String> {
        Ok(String::new())
    }
}

#[test]
fn qwen4_generator_reuses_turn_checkpoint_when_thinking_tags_diverge() {
    if Cuda::new().is_err() {
        eprintln!("skip: no CUDA device");
        return;
    }
    let _gpu_guard = mantle_testkit::gpu_lock();
    let sampler = Sampler::new(SamplerConfig {
        temperature: 0.0,
        ..Default::default()
    });
    let mut generator = Generator::new(load("qwen4_moe"), sampler, StubDecoder, vec![]);

    // Turn 1: 24 tokens; Generator auto-checkpoints at 24 - 8 = 16, then generates 4 tokens.
    let turn1 = tokens(5, 24);
    let (ctx1, stats1) = generator.run(&turn1, 4, None).expect("turn1");
    assert_eq!(stats1.prompt_tokens, 24);
    assert_eq!(ctx1.len(), 28);

    // Turn 2 strips the last 6 tokens of turn 1 (simulating stripped `<think>` + generation
    // suffix) and appends 6 new user-turn tokens. The generator rewinds to checkpoint 16
    // rather than resetting all 22 common tokens.
    let mut turn2 = turn1[..22].to_vec();
    turn2.extend_from_slice(&tokens(40, 6));
    let (ctx2, stats2) = generator.run(&turn2, 2, None).expect("turn2");
    assert_eq!(ctx2.len(), turn2.len() + 2);
    assert_eq!(
        stats2.prompt_tokens,
        turn2.len() - 16,
        "must rewind to checkpoint 16 and prefill only suffix (got {})",
        stats2.prompt_tokens
    );
}

#[test]
fn device_excise_kv_compacts_attention_and_refuses_stateful_models() {
    if Cuda::new().is_err() {
        eprintln!("skip: no CUDA device");
        return;
    }
    let _gpu_guard = mantle_testkit::gpu_lock();
    let prefix = tokens(1, 6);
    let dropped = tokens(20, 8);
    let tail = tokens(40, 6);
    let suffix = tokens(55, 3);

    for kv_type in [DeviceKvType::F16, DeviceKvType::Q8] {
        let options = DeviceOptions {
            max_context: 64,
            host_routed_experts: true,
            kv_type,
            ..DeviceOptions::default()
        };
        let model = DeviceModel::load(
            Cuda::new().expect("CUDA"),
            fixture("minicpm5_moe"),
            &options,
        )
        .expect("device load");
        let sampler = Sampler::new(SamplerConfig {
            temperature: 0.0,
            ..Default::default()
        });
        let mut generator = Generator::new(model, sampler, StubDecoder, vec![]);
        let full = [prefix.as_slice(), &dropped, &tail].concat();
        let _ = generator.run(&full, 0, None).expect("full prefill");

        assert!(!generator.excise_range(0, 4), "sink tokens protected");
        assert!(
            generator.excise_range(prefix.len(), prefix.len() + dropped.len()),
            "minicpm5_moe {kv_type:?} KV excision should succeed"
        );
        let next = [prefix.as_slice(), &tail, &suffix].concat();
        let (_, stats) = generator.run(&next, 1, None).expect("post-excise run");
        assert_eq!(
            stats.prompt_tokens,
            suffix.len(),
            "post-excise run must prefill only the new suffix"
        );
    }

    for name in ["lfm2_moe", "qwen4_moe", "inkling"] {
        let mut model = load(name);
        Model::prefill(&mut model, &tokens(1, 12)).expect("prefill");
        assert!(
            !Model::excise_kv(&mut model, 4, 8),
            "{name} must refuse device KV excision"
        );
    }
}
