//! Prompt-lookup drafting through the production CPU driver.
//!
//! A verify block runs several tokens at once and then keeps only a prefix.
//! What is kept must leave the model exactly where running that prefix alone
//! would: the KV position for attention, and the recurrent and ring state for
//! short-conv, QSA and sliding-window layers, which a position move cannot
//! undo. The fixtures cover each kind: MiniCPM5 is attention-only, LFM2-MoE has
//! short-conv layers, Qwen4-MoE has QSA, and the windowed MiniCPM5 has a ring
//! small enough to wrap inside one block.

use std::path::{Path, PathBuf};

use mantle_decoding::sampler::{Sampler, SamplerConfig, argmax};
use mantle_engine::generate::{Decoder, Generator, Model, Stats};
use mantle_engine::kv::AttnCache;
use mantle_engine::loader::{LoadOptions, load_model};
use mantle_engine::lookup::PromptLookup;
use mantle_engine::runner::Runner;
use mantle_engine::runtime::Instance;

const CONTEXT: usize = 64;

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../oracle")
        .join(name)
        .join("tiny-model/tiny.mcf")
}

fn load(name: &str) -> Instance {
    load_model(fixture(name), CONTEXT, &LoadOptions::default()).expect("load")
}

/// MiniCPM5 with an 8-row sliding-window ring on every layer.
fn windowed() -> Instance {
    let mut instance = load("minicpm5_moe");
    let dtype = instance.config.cache_type;
    for layer in &mut instance.layers {
        layer.attn_type = "sliding_attention".to_string();
        layer.attn_window = 8;
        layer.attn_cache = AttnCache::new(dtype, layer.kv_stride(), 8);
    }
    instance
}

/// A labelled way to build a fresh fixture instance.
type Fixture = (&'static str, fn() -> Instance);

fn fixtures() -> Vec<Fixture> {
    vec![
        ("minicpm5_moe", || load("minicpm5_moe")),
        ("lfm2_moe", || load("lfm2_moe")),
        ("qwen4_moe", || load("qwen4_moe")),
        ("windowed", windowed),
    ]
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
fn recycling_masked_sampling_rows_preserves_every_logit() {
    let make = || Runner::load(load("lfm2_moe")).unwrap();
    let mut full = make();
    let mut recycled = make();
    let mut row = Vec::new();
    for id in tokens(3, 6) {
        row.fill(f32::NEG_INFINITY);
        recycled.forward_token_into(id, &mut row).unwrap();
        assert_eq!(row, full.forward_token(id).unwrap());
    }
    let last = row.clone();
    assert!(recycled.forward_token_into(-1, &mut row).is_err());
    assert_eq!(row, last);
}

#[test]
fn greedy_steps_match_full_logits_and_leave_the_same_state() {
    for (label, make) in fixtures() {
        let mut full = Runner::load(make()).expect("model");
        let mut fast = Runner::load(make()).expect("model");
        assert!(fast.forward_token_greedy(-1).unwrap().is_err());
        for id in tokens(3, 12) {
            let want = argmax(&full.forward_token(id).unwrap()) as i32;
            assert_eq!(
                fast.forward_token_greedy(id).unwrap().unwrap(),
                want,
                "{label}"
            );
        }
        assert_eq!(
            fast.forward_token(7).unwrap(),
            full.forward_token(7).unwrap(),
            "{label}"
        );
    }
}

#[test]
fn a_kept_prefix_leaves_the_state_a_plain_run_would() {
    let (prefix, block, probe) = (tokens(1, 12), tokens(31, 6), 17);
    for (label, make) in fixtures() {
        for keep in [1, 3, block.len()] {
            let mut plain = Runner::load(make()).expect("model");
            plain.prefill(&prefix).expect("prefill");
            let mut want_rows = Vec::new();
            for &tok in &block {
                want_rows.push(plain.forward_token(tok).expect("forward"));
            }
            let mut fresh = Runner::load(make()).expect("model");
            fresh
                .prefill(&[prefix.as_slice(), &block[..keep]].concat())
                .expect("prefill");
            let want = fresh.forward_token(probe).expect("probe");

            let mut model = Runner::load(make()).expect("model");
            model.prefill(&prefix).expect("prefill");
            let rows = model
                .forward_block(&block)
                .expect("block fits")
                .expect("block");
            model.commit_block(keep).expect("commit");
            let got = model.forward_token(probe).expect("probe");

            // Running the probe after the whole block is what a commit that
            // kept nothing back would leave.
            let wrong = plain.forward_token(probe).expect("probe");

            let row_residual = rows
                .iter()
                .zip(&want_rows)
                .map(|(got, want)| relative(got, want))
                .fold(0.0f32, f32::max);
            let residual = relative(&got, &want);
            let stale = relative(&wrong, &want);
            eprintln!(
                "{label} keep {keep}: rows {row_residual:.2e}, after commit {residual:.2e}, \
                 whole block kept {stale:.2e}"
            );
            assert!(row_residual < 1e-4, "{label}: rows {row_residual:.2e}");
            assert!(residual < 1e-4, "{label} keep {keep}: {residual:.2e}");
            if keep < block.len() {
                assert!(
                    stale > 1e-2,
                    "{label} keep {keep}: the check cannot tell ({stale:.2e})"
                );
            }
        }
    }
}

#[test]
fn a_block_past_the_context_is_declined_without_touching_the_state() {
    let make = || Runner::load(load("lfm2_moe")).expect("model");
    let mut model = make();
    let prefix = tokens(1, model.instance().max_context as i32 - 2);
    model.prefill(&prefix).expect("prefill");
    assert!(model.forward_block(&tokens(5, 3)).is_none());
    let got = model.forward_token(9).expect("probe");

    let mut fresh = make();
    fresh.prefill(&prefix).expect("prefill");
    let want = fresh.forward_token(9).expect("probe");
    assert_eq!(got, want);
}

struct Silent;

impl Decoder for Silent {
    fn decode(&self, _ids: &[i32]) -> Result<String, String> {
        Ok(String::new())
    }
}

fn greedy() -> Sampler {
    Sampler::new(SamplerConfig {
        temperature: 0.0,
        ..Default::default()
    })
}

/// Two turns, so a wrong end state after the first shows up in the second.
fn two_turns(make: fn() -> Instance, lookup: Option<PromptLookup>) -> (Vec<i32>, Stats) {
    let mut generator = Generator::new(
        Runner::load(make()).expect("model"),
        greedy(),
        Silent,
        vec![],
    );
    generator.set_lookup(lookup);
    // A repeated span gives the lookup something to propose.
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
fn greedy_output_is_unchanged_by_lookup() {
    let (mut accepted, mut rejected) = (0, 0);
    for (label, make) in fixtures() {
        let (want, _) = two_turns(make, None);
        let (got, stats) = two_turns(make, Some(PromptLookup::new(5)));
        eprintln!(
            "{label}: {} rounds, {} drafted, {} accepted",
            stats.spec_rounds, stats.spec_drafted, stats.spec_accepted
        );
        assert_eq!(got, want, "{label}");
        accepted += stats.spec_accepted;
        rejected += stats.spec_drafted - stats.spec_accepted;
    }
    // Random tiny checkpoints repeat unevenly: LFM2 settles into one-token
    // loops that lookup always predicts, and Qwen4 never repeats a 2-gram,
    // so it never drafts. Both outcomes have to occur somewhere for the
    // comparison to mean anything. Rollback after a rejection is checked per
    // fixture above, and rejection handling in the scripted tests in
    // `generate.rs`.
    assert!(accepted > 0, "no fixture accepted a drafted token");
    assert!(rejected > 0, "no fixture rejected a drafted token");
}
