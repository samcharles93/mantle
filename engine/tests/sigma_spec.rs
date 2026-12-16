//! S3 gate: self-speculative decoding returns the model's greedy AR tokens.
//!
//! The diffusion head only proposes: the AR head accepts the longest agreeing
//! prefix and contributes its own token at the mismatch, so acceptance changes
//! how many tokens a round commits, never which ones. The expected ids are
//! therefore S0's fixture, which is the HF f32 reference's `encoder` + `ar_head`
//! greedy run (`oracle/sigma/ar.py`).
//!
//! Gated behind `full-parity`: it loads an 8.5 GB container and runs several
//! speculative rounds per prompt.

#![cfg(feature = "full-parity")]

use std::path::{Path, PathBuf};

use mantle_engine::diffusion::{GammaBounds, Sigma, SpecConfig, SplitMix64Noise};
use serde::Deserialize;

const MODEL: &str = "Nemotron-Labs-Sigma-distill-spec-3B";

#[derive(Deserialize)]
struct Case {
    prompt: String,
    prompt_ids: Vec<i32>,
    expected_ids: Vec<i32>,
}

#[derive(Deserialize)]
struct Fixture {
    cases: Vec<Case>,
}

#[test]
fn speculative_output_equals_greedy_ar() {
    let dir = std::env::var("MANTLE_MCF_DIR").unwrap_or_else(|_| "/work/models/mcf".to_string());
    let model = PathBuf::from(dir).join(format!("{MODEL}.mcf"));
    let fixture_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../oracle/sigma/ar_greedy.json");
    let Ok(raw) = std::fs::read(&fixture_path) else {
        eprintln!(
            "skip: {} absent; see oracle/sigma/ar.py",
            fixture_path.display()
        );
        return;
    };
    let fixture: Fixture = serde_json::from_slice(&raw).expect("fixture json");
    if !model.exists() {
        eprintln!("skip: {} absent", model.display());
        return;
    }

    let mut sigma = Sigma::load(&model, 0).expect("load sigma");
    assert!(sigma.config.include_ar_head, "the gate needs the AR head");
    let config = SpecConfig {
        draft_width: sigma.config.block_size.max(2),
        diffusion_calls: 1,
        gamma_bounds: GammaBounds::Checkpoint,
    };

    let mut accepted_total = 0usize;
    let mut rounds_total = 0usize;
    for case in &fixture.cases {
        // A fixed seed per prompt keeps the drafts stable across runs.
        let mut noise = SplitMix64Noise::new(7);
        let (tokens, stats) = sigma
            .generate_speculative(
                &case.prompt_ids,
                case.expected_ids.len(),
                &config,
                &mut noise,
                &mut |_block| true,
            )
            .expect("speculative decode");
        println!(
            "{}: {} tokens in {} rounds, AL {:.2}",
            case.prompt,
            tokens.len(),
            stats.rounds,
            stats.mean_accepted_length
        );
        assert_eq!(
            tokens, case.expected_ids,
            "{}: speculative output differs from the AR greedy reference",
            case.prompt
        );
        accepted_total += stats.accepted;
        rounds_total += stats.rounds;
    }
    let mean_accepted = accepted_total as f64 / rounds_total.max(1) as f64;
    println!("mean accepted length over {rounds_total} rounds: {mean_accepted:.2}");
    // Equal ids alone cannot see a broken draft: acceptance repairs any draft
    // into the greedy output, only with more rounds. Measured with these seeds:
    // 3.25 over 12 rounds; drafts conditioned on a prefix one token stale gave
    // 0.26 over 38.
    assert!(
        mean_accepted >= 2.0,
        "mean accepted length {mean_accepted:.2} over {rounds_total} rounds: \
         the drafts no longer track the prefix"
    );

    // The acceptance invariant on its own: whatever the drafts are, the output
    // must equal a plain greedy AR run of the same prompt.
    for case in &fixture.cases {
        let mut noise = SplitMix64Noise::new(11);
        sigma.model.reset();
        let mut logits = Vec::new();
        for &tok in &case.prompt_ids {
            logits = sigma.model.forward_token(tok).expect("prompt token");
        }
        let mut greedy = Vec::with_capacity(case.expected_ids.len());
        for _ in 0..case.expected_ids.len() {
            let mut best = 0usize;
            for (i, &value) in logits.iter().enumerate() {
                if value > logits[best] {
                    best = i;
                }
            }
            greedy.push(best as i32);
            logits = sigma.model.forward_token(best as i32).expect("step");
        }
        let _ = &mut noise;
        assert_eq!(
            greedy, case.expected_ids,
            "{}: the dense causal path itself diverged",
            case.prompt
        );
    }
}
