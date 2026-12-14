//! Prompt-lookup verify blocks on the device driver.
//!
//! A verify block runs several tokens as one causal batch and then keeps a
//! prefix. What is kept must leave the device where running that prefix alone
//! would: the KV position for attention, and the recurrent state for
//! short-conv layers, which a position move cannot undo. MiniCPM5 is
//! attention-only and LFM2-MoE has short-conv layers. Both route experts on
//! the host, which leaves attention on the device.
//!
//! Qwen4-MoE's output head mixes several residual streams, and the all-rows
//! head reads one normalised row each, so its blocks are declined and lookup
//! takes plain steps there.
//!
//! Without a CUDA device the tests print why they skipped.

use std::path::{Path, PathBuf};

use mantle_cuda::{Cuda, DeviceModel, DeviceOptions};
use mantle_decoding::sampler::{Sampler, SamplerConfig};
use mantle_engine::generate::{Decoder, Generator, Model, Stats};
use mantle_engine::lookup::PromptLookup;

const FIXTURES: [&str; 2] = ["minicpm5_moe", "lfm2_moe"];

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
fn a_kept_prefix_leaves_the_device_where_a_plain_run_would() {
    if Cuda::new().is_err() {
        eprintln!("skip: no CUDA device");
        return;
    }
    let _gpu_guard = mantle_testkit::gpu_lock();
    let (prefix, block, probe) = (tokens(1, 12), tokens(31, 6), 17);
    for name in FIXTURES {
        for keep in [0, 1, 3, block.len()] {
            let mut plain = load(name);
            Model::prefill(&mut plain, &prefix).expect("prefill");
            let mut want_rows = Vec::new();
            for &tok in &block {
                want_rows.push(Model::forward_token(&mut plain, tok).expect("forward"));
            }
            // A probe after the whole block is what a commit that kept
            // nothing back would leave.
            let wrong = Model::forward_token(&mut plain, probe).expect("probe");
            drop(plain);

            let mut fresh = load(name);
            Model::prefill(&mut fresh, &[prefix.as_slice(), &block[..keep]].concat())
                .expect("prefill");
            let want = Model::forward_token(&mut fresh, probe).expect("probe");
            drop(fresh);

            let mut model = load(name);
            Model::prefill(&mut model, &prefix).expect("prefill");
            let rows = Model::forward_block(&mut model, &block)
                .unwrap_or_else(|| panic!("{name}: the block took no batched path"))
                .expect("block");
            Model::commit_block(&mut model, keep).expect("commit");
            let got = Model::forward_token(&mut model, probe).expect("probe");
            drop(model);

            let row_residual = rows
                .iter()
                .zip(&want_rows)
                .map(|(got, want)| relative(got, want))
                .fold(0.0f32, f32::max);
            let residual = relative(&got, &want);
            let stale = relative(&wrong, &want);
            eprintln!(
                "{name} keep {keep}: rows {row_residual:.2e}, after commit {residual:.2e}, \
                 whole block kept {stale:.2e}"
            );
            // The block runs the batched prefill kernels and the reference
            // runs per-token decode, which round the F16 cache in a
            // different order; the bound matches the device rewind test.
            assert!(row_residual < 5e-3, "{name}: rows {row_residual:.2e}");
            assert!(residual < 5e-3, "{name} keep {keep}: {residual:.2e}");
            if keep < block.len() {
                assert!(
                    stale > 5e-2,
                    "{name} keep {keep}: the check cannot tell ({stale:.2e})"
                );
            }
        }
    }
}

#[test]
fn a_multi_stream_head_declines_without_touching_the_state() {
    if Cuda::new().is_err() {
        eprintln!("skip: no CUDA device");
        return;
    }
    let _gpu_guard = mantle_testkit::gpu_lock();
    let prefix = tokens(1, 12);
    let mut model = load("qwen4_moe");
    Model::prefill(&mut model, &prefix).expect("prefill");
    assert!(Model::forward_block(&mut model, &tokens(31, 6)).is_none());
    let got = Model::forward_token(&mut model, 17).expect("probe");
    drop(model);

    let mut fresh = load("qwen4_moe");
    Model::prefill(&mut fresh, &prefix).expect("prefill");
    let want = Model::forward_token(&mut fresh, 17).expect("probe");
    assert_eq!(got, want);
}

struct Silent;

impl Decoder for Silent {
    fn decode(&self, _ids: &[i32]) -> Result<String, String> {
        Ok(String::new())
    }
}

/// Two greedy turns, so a wrong end state after the first shows up in the
/// second.
fn two_turns(name: &str, lookup: Option<PromptLookup>) -> (Vec<i32>, Stats) {
    let sampler = Sampler::new(SamplerConfig {
        temperature: 0.0,
        ..Default::default()
    });
    let mut generator = Generator::new(load(name), sampler, Silent, vec![]);
    generator.set_lookup(lookup);
    let span = tokens(3, 6);
    let prompt = [span.as_slice(), &tokens(40, 5), &span[..3]].concat();
    let (first, mut stats) = generator.run(&prompt, 24, None).expect("first turn");
    let follow = [first.as_slice(), &span[..2]].concat();
    let (out, second) = generator.run(&follow, 16, None).expect("second turn");
    stats.spec_rounds += second.spec_rounds;
    stats.spec_drafted += second.spec_drafted;
    stats.spec_accepted += second.spec_accepted;
    (out, stats)
}

#[test]
fn greedy_device_output_is_unchanged_by_lookup() {
    if Cuda::new().is_err() {
        eprintln!("skip: no CUDA device");
        return;
    }
    let _gpu_guard = mantle_testkit::gpu_lock();
    let (mut accepted, mut rejected) = (0, 0);
    for name in FIXTURES {
        let (want, _) = two_turns(name, None);
        let (got, stats) = two_turns(name, Some(PromptLookup::new(5)));
        eprintln!(
            "{name}: {} rounds, {} drafted, {} accepted",
            stats.spec_rounds, stats.spec_drafted, stats.spec_accepted
        );
        assert_eq!(got, want, "{name}");
        accepted += stats.spec_accepted;
        rejected += stats.spec_drafted - stats.spec_accepted;
    }
    // As on the CPU, the tiny checkpoints repeat unevenly, so both outcomes
    // are required across fixtures rather than from each one.
    assert!(accepted > 0, "no fixture accepted a drafted token");
    assert!(rejected > 0, "no fixture rejected a drafted token");
}
