//! Generation-loop parity against the Go implementation with a fake model.
//!
//! Fixtures come from `tools/generate-fixtures` in the frozen Go tree:
//!
//! ```sh
//! cd /work/apps/mantle-go && GOEXPERIMENT=simd go run ./tools/generate-fixtures \
//!     -out /work/apps/mantle/rust/engine/fixtures
//! ```

use std::cell::Cell;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use mantle_decoding::sampler::{Rng, Sampler, SamplerConfig};
use mantle_engine::generate::{Decoder, Generator, Model};
use serde::Deserialize;

#[derive(Deserialize)]
struct File {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    seq: Vec<Vec<u32>>,
    config: ConfigJson,
    stop: Vec<i32>,
    vocab: usize,
    draws: Vec<f64>,
    runs: Vec<Run>,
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
struct Run {
    tokens: Vec<i32>,
    steps: i64,
    out: Vec<i32>,
    generated: usize,
    stream: String,
    resets: usize,
}

struct Replay {
    values: std::vec::IntoIter<f64>,
}

impl Rng for Replay {
    fn next_f64(&mut self) -> f64 {
        // NaN makes a divergence in draw consumption fail loudly.
        self.values.next().unwrap_or(f64::NAN)
    }
}

struct FakeModel {
    seq: Vec<Vec<f32>>,
    i: usize,
    resets: Rc<Cell<usize>>,
}

impl Model for FakeModel {
    fn forward_token(&mut self, _id: i32) -> Result<Vec<f32>, String> {
        let out = self
            .seq
            .get(self.i)
            .cloned()
            .ok_or_else(|| "exhausted".to_string())?;
        self.i += 1;
        Ok(out)
    }

    fn reset(&mut self) {
        self.i = 0;
        self.resets.set(self.resets.get() + 1);
    }
}

struct FakeDecoder {
    vocab: Option<usize>,
}

impl Decoder for FakeDecoder {
    fn decode(&self, ids: &[i32]) -> Result<String, String> {
        Ok(format!("<{}>", ids[0]))
    }

    fn vocab_size(&self) -> Option<usize> {
        self.vocab
    }
}

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures")
}

fn f32s(bits: &[u32]) -> Vec<f32> {
    bits.iter().map(|&b| f32::from_bits(b)).collect()
}

#[test]
fn generation_matches_go() {
    let dir = fixture_dir();
    let path = dir.join("generate_cases.json");
    let Ok(data) = std::fs::read(&path) else {
        eprintln!(
            "skip: {} absent; generate with: cd /work/apps/mantle-go && \
             GOEXPERIMENT=simd go run ./tools/generate-fixtures -out {}",
            path.display(),
            dir.display()
        );
        return;
    };
    let file: File = serde_json::from_slice(&data).expect("parse generate_cases.json");
    assert!(!file.cases.is_empty(), "no generation cases");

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
        let sampler = Sampler::with_rng(
            cfg,
            Box::new(Replay {
                values: case.draws.clone().into_iter(),
            }),
        );
        let resets = Rc::new(Cell::new(0));
        let model = FakeModel {
            seq: case.seq.iter().map(|row| f32s(row)).collect(),
            i: 0,
            resets: Rc::clone(&resets),
        };
        let decoder = FakeDecoder {
            vocab: (case.vocab > 0).then_some(case.vocab),
        };
        let mut generator = Generator::new(model, sampler, decoder, case.stop.clone());

        for (ri, run) in case.runs.iter().enumerate() {
            let mut stream = String::new();
            let mut callback = |s: &str| stream.push_str(s);
            let (out, stats) = generator
                .run(&run.tokens, run.steps, Some(&mut callback))
                .unwrap_or_else(|e| panic!("{} run {ri}: {e}", case.name));
            assert_eq!(out, run.out, "{} run {ri}: tokens", case.name);
            assert_eq!(
                stats.tokens_generated, run.generated,
                "{} run {ri}: generated",
                case.name
            );
            assert_eq!(stream, run.stream, "{} run {ri}: stream", case.name);
            assert_eq!(
                generator.model().resets.get(),
                run.resets,
                "{} run {ri}: resets",
                case.name
            );
        }
    }
}
