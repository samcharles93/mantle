//! S0 gate: Sigma-distill-spec autoregressive greedy tokens.
//!
//! The decisive-spec checkpoint carries `ar_head.weight`, so the dense causal
//! path plus that head is the model's own AR readout: it is what
//! self-speculative decoding must reproduce (S3). The expected ids come from
//! the HF reference in f32 (`modeling_nemotron_labs_sigma.py`: `encoder` plus
//! `ar_head`, argmax, 16 tokens per prompt), which is also the numeric contract
//! the diffusion sampler is built against. `rust/oracle/sigma/ar.py` regenerates
//! the fixture. Skips when the container is absent.
//!
//! Gated behind `full-parity`: it loads an 8.5 GB container and takes about 15 s
//! in release.
#![cfg(feature = "full-parity")]

use std::path::{Path, PathBuf};

use mantle_engine::forward::Model;
use mantle_engine::loader::{LoadOptions, load_model};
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
    nfe_per_block: u32,
    cases: Vec<Case>,
}

fn model_path() -> PathBuf {
    let dir = std::env::var("MANTLE_MCF_DIR").unwrap_or_else(|_| "/work/models/mcf".to_string());
    PathBuf::from(dir).join(format!("{MODEL}.mcf"))
}

fn fixture() -> Fixture {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../oracle/sigma/ar_greedy.json");
    let raw = std::fs::read(path).expect("sigma fixture");
    serde_json::from_slice(&raw).expect("sigma fixture json")
}

fn argmax(x: &[f32]) -> i32 {
    let mut best = 0usize;
    for (i, &v) in x.iter().enumerate() {
        if v > x[best] {
            best = i;
        }
    }
    best as i32
}

#[test]
fn greedy_ar_tokens_match_the_reference() {
    let path = model_path();
    if !path.exists() {
        eprintln!(
            "skip: {} absent; pack it with the Go packer or see oracle/sigma/ar.py",
            path.display()
        );
        return;
    }
    let fixture = fixture();
    assert_eq!(fixture.nfe_per_block, 2);
    let instance = load_model(&path, 0, &LoadOptions::default()).expect("load");
    assert_eq!(instance.config.arch, "nemotron_labs_sigma");
    let mut model = Model::new(instance).expect("forward model");

    for case in &fixture.cases {
        model.reset();
        let mut logits = Vec::new();
        for &tok in &case.prompt_ids {
            logits = model.forward_token(tok).expect("prompt token");
        }
        let mut got = Vec::with_capacity(case.expected_ids.len());
        for _ in 0..case.expected_ids.len() {
            let next = argmax(&logits);
            got.push(next);
            logits = model.forward_token(next).expect("step");
        }
        assert_eq!(
            got, case.expected_ids,
            "{}: greedy ids diverged from the reference",
            case.prompt
        );
    }
}
