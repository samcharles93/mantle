//! `DeviceModel` behind the engine's generation loop, as `mantle run --backend
//! cuda` drives it. The generator's greedy tokens must equal a hand-driven
//! device loop (prefill, then argmax per token) bit for bit, and a second,
//! different prompt, which makes the generator reset the model, must produce
//! what a freshly loaded model produces: a reset that left device state behind
//! shows up as a mismatch. Device numerics against Go CUDA are gated by the
//! other device tests; this one gates the wiring.

// Model-loading parity: run with `--features full-parity`.
#![cfg(feature = "full-parity")]

use std::path::PathBuf;

use mantle_cuda::{Cuda, DeviceModel, DeviceOptions};
use mantle_decoding::sampler::{Sampler, SamplerConfig};
use mantle_engine::generate::{Decoder, Generator, Model};

struct NoText;

impl Decoder for NoText {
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

fn prompts() -> [Vec<i32>; 2] {
    [
        (0..23).map(|i| 1000 + i * 37).collect(),
        (0..9).map(|i| 2000 + i * 11).collect(),
    ]
}

/// Both prompts through one generator, so the second one forces a reset.
fn through_generator(model: DeviceModel) -> Vec<Vec<i32>> {
    let mut generator = Generator::new(model, greedy(), NoText, Vec::new());
    prompts()
        .iter()
        .map(|prompt| {
            let (tokens, _) = generator.run(prompt, 16, None).expect("generate");
            tokens[prompt.len()..].to_vec()
        })
        .collect()
}

fn argmax(x: &[f32]) -> i32 {
    x.iter()
        .enumerate()
        .fold((0, f32::NEG_INFINITY), |best, (i, &v)| {
            if v > best.1 { (i, v) } else { best }
        })
        .0 as i32
}

/// One prompt on a fresh model, driven by hand.
fn by_hand(mut model: DeviceModel, prompt: &[i32]) -> Vec<i32> {
    let mut logits = Model::prefill(&mut model, prompt).expect("prefill");
    let mut out = Vec::new();
    for _ in 0..16 {
        let next = argmax(&logits);
        out.push(next);
        logits = Model::forward_token(&mut model, next).expect("forward");
    }
    out
}

#[test]
fn device_generation_matches_manual_loop_and_resets() {
    let cuda_probe = match Cuda::new() {
        Ok(cuda) => cuda,
        Err(error) if error.is_unavailable() => {
            eprintln!("skip: {error}");
            return;
        }
        Err(error) => panic!("CUDA device exists but initialization failed: {error}"),
    };
    drop(cuda_probe);
    let dir: PathBuf = std::env::var("MANTLE_MCF_DIR")
        .unwrap_or_else(|_| "/work/models/mcf".into())
        .into();
    let mut checked = 0;
    for name in ["Qwen3-0.6B.k4.mcf", "LFM3-1.7B.q8.mcf"] {
        let path = dir.join(name);
        if !path.exists() {
            eprintln!("skip: {} not present", path.display());
            continue;
        }
        let options = DeviceOptions {
            max_context: 512,
            ..DeviceOptions::default()
        };
        let load = || {
            DeviceModel::load(Cuda::new().expect("cuda"), &path, &options)
                .expect("load device model")
        };
        let generated = through_generator(load());
        let manual: Vec<Vec<i32>> = prompts().iter().map(|p| by_hand(load(), p)).collect();
        assert_eq!(
            generated[0], manual[0],
            "{name}: generator differs from the hand-driven device loop"
        );
        assert_eq!(
            generated[1], manual[1],
            "{name}: after reset the generator differs from a fresh model"
        );
        checked += 1;
    }
    if checked == 0 {
        println!("no model present; skipping");
    }
}
