//! Parity against the Go sampler and reasoning splitter.
//!
//! Fixtures come from `tools/sampler-fixtures` and `tools/reasoning-fixtures`
//! in the frozen Go tree:
//!
//! ```sh
//! cd /work/apps/mantle-go
//! GOEXPERIMENT=simd go run ./tools/sampler-fixtures -out /work/apps/mantle/rust/decoding/fixtures
//! GOEXPERIMENT=simd go run ./tools/reasoning-fixtures -out /work/apps/mantle/rust/decoding/fixtures
//! ```

use mantle_decoding::reasoning::{Delta, DeltaKind, Splitter};
use mantle_decoding::sampler::{Rng, Sampler, SamplerConfig};
use serde::Deserialize;
use std::path::{Path, PathBuf};

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures")
}

// ---------- sampler ----------

#[derive(Deserialize)]
struct SamplerFile {
    cases: Vec<SamplerCase>,
}

#[derive(Deserialize)]
struct SamplerCase {
    name: String,
    config: ConfigJson,
    draws: Vec<f64>,
    calls: Vec<CallJson>,
}

#[derive(Deserialize)]
struct ConfigJson {
    seed: i64,
    temperature: u32,
    top_k: i32,
    top_p: u32,
    min_p: u32,
    repeat_penalty: u32,
    repeat_last_n: i32,
}

#[derive(Deserialize)]
struct CallJson {
    logits: Vec<u32>,
    recent: Vec<i32>,
    exclude: Vec<i32>,
    selected: usize,
    after: Vec<u32>,
}

/// Replays Go's `Float64` draws in order. Running out yields NaN so a
/// divergence in how many draws are consumed fails loudly.
struct Replay {
    values: std::vec::IntoIter<f64>,
}

impl Rng for Replay {
    fn next_f64(&mut self) -> f64 {
        self.values.next().unwrap_or(f64::NAN)
    }
}

fn load<T: for<'de> Deserialize<'de>>(name: &str) -> Option<T> {
    let path = fixture_dir().join(name);
    let Ok(data) = std::fs::read(&path) else {
        eprintln!(
            "skip: {} absent; regenerate from tools in /work/apps/mantle-go (see the module docs)",
            path.display()
        );
        return None;
    };
    Some(serde_json::from_slice(&data).unwrap_or_else(|e| panic!("parse {}: {e}", path.display())))
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn sampler_matches_go_on_replayed_draws() {
    let Some(file) = load::<SamplerFile>("sampler_cases.json") else {
        return;
    };
    assert!(!file.cases.is_empty(), "no sampler cases");

    for case in file.cases {
        let cfg = SamplerConfig {
            seed: case.config.seed,
            temperature: f32::from_bits(case.config.temperature),
            top_k: case.config.top_k,
            top_p: f32::from_bits(case.config.top_p),
            min_p: f32::from_bits(case.config.min_p),
            repeat_penalty: f32::from_bits(case.config.repeat_penalty),
            repeat_last_n: case.config.repeat_last_n,
        };
        let mut sampler = Sampler::with_rng(
            cfg,
            Box::new(Replay {
                values: case.draws.clone().into_iter(),
            }),
        );

        for (i, call) in case.calls.iter().enumerate() {
            let mut logits: Vec<f32> = call.logits.iter().map(|&b| f32::from_bits(b)).collect();
            let got = sampler.sample(&mut logits, &call.recent, &call.exclude);
            assert_eq!(
                got, call.selected,
                "{} call {i}: selected {got}, go selected {}",
                case.name, call.selected
            );
            let got_after = bits(&logits);
            if got_after != call.after {
                let first = got_after
                    .iter()
                    .zip(&call.after)
                    .position(|(a, b)| a != b)
                    .unwrap_or(0);
                panic!(
                    "{} call {i}: logits after penalty differ at {first}: rust {:08x} ({}), go {:08x} ({})",
                    case.name,
                    got_after[first],
                    f32::from_bits(got_after[first]),
                    call.after[first],
                    f32::from_bits(call.after[first])
                );
            }
        }
    }
}

// ---------- reasoning splitter ----------

#[derive(Deserialize)]
struct ReasoningFile {
    cases: Vec<ReasoningCase>,
}

#[derive(Deserialize)]
struct ReasoningCase {
    name: String,
    budget_set: bool,
    budget: i32,
    steps: Vec<StepJson>,
    flush: Vec<DeltaJson>,
    content: String,
    reasoning: String,
}

#[derive(Deserialize)]
struct StepJson {
    chunk: String,
    deltas: Vec<DeltaJson>,
}

#[derive(Deserialize)]
struct DeltaJson {
    kind: String,
    text: String,
}

fn kind_of(s: &str) -> DeltaKind {
    match s {
        "content" => DeltaKind::Content,
        "reasoning" => DeltaKind::Reasoning,
        other => panic!("unknown delta kind {other}"),
    }
}

fn expected(deltas: &[DeltaJson]) -> Vec<Delta> {
    deltas
        .iter()
        .map(|d| Delta {
            kind: kind_of(&d.kind),
            text: d.text.clone(),
        })
        .collect()
}

#[test]
fn splitter_matches_go_on_every_chunking() {
    let Some(file) = load::<ReasoningFile>("reasoning_cases.json") else {
        return;
    };
    assert!(!file.cases.is_empty(), "no reasoning cases");

    for case in file.cases {
        let mut splitter = Splitter::new();
        if case.budget_set {
            splitter.set_reasoning_budget(case.budget);
        }
        for (i, step) in case.steps.iter().enumerate() {
            let got = splitter.push(&step.chunk);
            assert_eq!(
                got,
                expected(&step.deltas),
                "{} step {i} chunk {:?}",
                case.name,
                step.chunk
            );
        }
        assert_eq!(
            splitter.flush(),
            expected(&case.flush),
            "{} flush",
            case.name
        );
        let result = splitter.result();
        assert_eq!(result.content, case.content, "{} content", case.name);
        assert_eq!(result.reasoning, case.reasoning, "{} reasoning", case.name);
    }
}
