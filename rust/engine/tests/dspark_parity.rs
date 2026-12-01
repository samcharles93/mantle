//! DSpark speculative decoding parity against the Go reference.
//!
//! Fixtures come from `tools/dspark-fixtures` in the frozen Go tree:
//!
//! ```sh
//! cd /work/apps/mantle-go && GOEXPERIMENT=simd go run ./tools/dspark-fixtures \
//!     --target /work/models/mcf/MiniCPM5-2B.mcf \
//!     --draft-model /work/models/mcf/MiniCPM5-2B-DSpark.mcf \
//!     --out /work/apps/mantle/rust/engine/fixtures/dspark
//! ```
//!
//! The test skips when the fixture or the two model files are absent, like the
//! other real-model suites in this workspace. It checks, per case, the draft
//! proposals and accepted prefix of every round, the target's verification
//! logits and hidden taps as raw bits, the final speculative stream, and greedy
//! equality with plain decoding.

// Model-loading parity: seconds to minutes per model and gigabytes of RSS.
// Run with `--features full-parity`.
#![cfg(feature = "full-parity")]

use std::path::{Path, PathBuf};
use std::time::Instant;

use mantle_decoding::sampler::{Sampler, SamplerConfig};
use mantle_engine::dspark::load_dspark_model;
use mantle_engine::generate::{Decoder, Generator};
use mantle_engine::loader::LoadOptions;
use serde::Deserialize;

#[derive(Deserialize)]
struct Fixture {
    target: String,
    draft: String,
    draft_tokens: usize,
    draft_confidence: f64,
    max_context: usize,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    prompt: Vec<i32>,
    steps: i64,
    plain_stream: Vec<i32>,
    spec_stream: Vec<i32>,
    generated: usize,
    rounds: Vec<Round>,
}

#[derive(Deserialize)]
struct Round {
    anchor: i32,
    drafted: Vec<i32>,
    accepted: Vec<i32>,
    #[serde(default)]
    row_logits: Vec<Vec<u32>>,
    #[serde(default)]
    next_logits: Vec<u32>,
    #[serde(default)]
    taps: Vec<u32>,
}

struct SilentDecoder;

impl Decoder for SilentDecoder {
    fn decode(&self, _ids: &[i32]) -> Result<String, String> {
        Ok(String::new())
    }
}

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures")
}

fn models_dir() -> PathBuf {
    std::env::var_os("MANTLE_MODELS_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/work/models/mcf"))
}

fn greedy() -> Sampler {
    Sampler::new(SamplerConfig {
        temperature: 0.0,
        ..Default::default()
    })
}

#[test]
fn dspark_matches_go() {
    // The BF16 pair, the quantized `.k4m` draft against the same base, and a
    // short-context pair that forces the plain-loop fallback at the edge.
    for name in ["dspark", "dspark-k4m", "dspark-edge"] {
        run_fixture(&fixture_dir().join(name));
    }
}

fn run_fixture(dir: &Path) {
    let path = dir.join("dspark_cases.json");
    let Ok(data) = std::fs::read(&path) else {
        mantle_testkit::skip!(
            "skip: {} absent; generate with tools/dspark-fixtures in the Go reference",
            path.display()
        );
        return;
    };
    let fixture: Fixture = serde_json::from_slice(&data).expect("parse dspark_cases.json");
    let target = models_dir().join(&fixture.target);
    let draft = models_dir().join(&fixture.draft);
    if !target.exists() || !draft.exists() {
        mantle_testkit::skip!("skip: {} or {} absent", target.display(), draft.display());
        return;
    }

    let model = load_dspark_model(
        &target,
        &draft,
        fixture.max_context,
        &LoadOptions::default(),
        fixture.draft_tokens,
        fixture.draft_confidence,
    )
    .unwrap_or_else(|err| panic!("load dspark pair: {err}"));
    let mut generator = Generator::new(model, greedy(), SilentDecoder, Vec::new());

    for case in &fixture.cases {
        // Speculative run, with every round recorded.
        generator.model_mut().set_speculation_enabled(true);
        generator.model_mut().enable_round_trace();
        generator.reset();
        let started = Instant::now();
        let (spec_out, spec_stats) = generator
            .run(&case.prompt, case.steps, None)
            .unwrap_or_else(|err| panic!("{}: speculative run: {err}", case.name));
        let spec_duration = started.elapsed();
        assert_eq!(
            spec_out, case.spec_stream,
            "{}: speculative stream",
            case.name
        );
        assert_eq!(
            spec_stats.tokens_generated, case.generated,
            "{}: generated",
            case.name
        );

        let rounds = generator.model().rounds().to_vec();
        assert_eq!(
            rounds.len(),
            case.rounds.len(),
            "{}: round count",
            case.name
        );
        for (index, (got, want)) in rounds.iter().zip(&case.rounds).enumerate() {
            let what = format!("{} round {index}", case.name);
            assert_eq!(got.anchor, want.anchor, "{what}: anchor");
            assert_eq!(got.drafted, want.drafted, "{what}: drafted");
            assert_eq!(got.accepted, want.accepted, "{what}: accepted");
            // The fixture records verification logits and next logits only for
            // the first configured rounds; the trace records every round.
            if !want.next_logits.is_empty() {
                assert_eq!(got.next_logits, want.next_logits, "{what}: next logits");
            }
            if !want.row_logits.is_empty() {
                assert_eq!(
                    got.row_logits.len(),
                    want.row_logits.len(),
                    "{what}: verification row count"
                );
                for (row, (got_bits, want_bits)) in
                    got.row_logits.iter().zip(&want.row_logits).enumerate()
                {
                    assert_eq!(got_bits, want_bits, "{what}: row {row} logits");
                }
            }
            if !want.taps.is_empty() {
                let taps = got.taps.as_deref().unwrap_or(&[]);
                assert_eq!(taps, want.taps, "{what}: target taps");
            }
        }

        // Plain run on the same model, for greedy equality.
        generator.model_mut().set_speculation_enabled(false);
        generator.reset();
        let started = Instant::now();
        let (plain_out, plain_stats) = generator
            .run(&case.prompt, case.steps, None)
            .unwrap_or_else(|err| panic!("{}: plain run: {err}", case.name));
        let plain_duration = started.elapsed();
        assert_eq!(plain_out, case.plain_stream, "{}: plain stream", case.name);
        assert_eq!(
            plain_out, spec_out,
            "{}: speculative output must equal plain output",
            case.name
        );

        let spec_tps = spec_stats.tokens_generated as f64 / spec_duration.as_secs_f64();
        let plain_tps = plain_stats.tokens_generated as f64 / plain_duration.as_secs_f64();
        println!(
            "{}: spec {:.2}s ({spec_tps:.1} tok/s), plain {:.2}s ({plain_tps:.1} tok/s), rounds {}",
            case.name,
            spec_duration.as_secs_f64(),
            plain_duration.as_secs_f64(),
            rounds.len(),
        );
    }

    // Leave the model usable for a following run.
    generator.model_mut().set_speculation_enabled(true);
}
