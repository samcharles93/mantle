//! Static FFN graph replay must not change any device model output.

// Model-loading parity: run with `--features full-parity`.
#![cfg(feature = "full-parity")]

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

use mantle_cuda::{Cuda, DeviceModel, DeviceOptions, GraphStats, PrefillStats};
use mantle_decoding::sampler::{Sampler, SamplerConfig};
use mantle_engine::generate::{Decoder, Generator};
use mantle_testkit::argmax;

const MODEL_PATH: &str = "/work/models/mcf/Qwen3-0.6B.k4.mcf";
const PROMPT: [u32; 7] = [89509, 3420, 278, 11622, 355, 6542, 22];
const GREEDY_STEPS: usize = 16;
const TIMED_STEPS: usize = 64;

/// The model and its graph captures do not fit together on a 4 GB card.
static GPU_LOCK: Mutex<()> = Mutex::new(());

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

struct Run {
    prompt_logits: Vec<f32>,
    greedy_logits: Vec<Vec<f32>>,
    greedy_tokens: Vec<u32>,
    argmax_tokens: Vec<u32>,
    taps: Vec<Vec<f32>>,
    prefill_logits: Vec<f32>,
    prefill_decision: PrefillStats,
    generated: Vec<Vec<i32>>,
    stats: GraphStats,
    seconds: f64,
}

/// Both prompts through one generator, so the second one forces a reset.
fn through_generator(model: DeviceModel) -> (Vec<Vec<i32>>, GraphStats) {
    let mut generator = Generator::new(model, greedy(), NoText, Vec::new());
    let generated = prompts()
        .iter()
        .map(|prompt| {
            let (tokens, _) = generator
                .run(prompt, GREEDY_STEPS as i64, None)
                .expect("generate");
            tokens[prompt.len()..].to_vec()
        })
        .collect();
    (generated, generator.model().graph_stats().clone())
}

fn run_model(path: &Path, graph_replay: bool) -> Run {
    let options = DeviceOptions {
        max_context: 256,
        graph_replay,
        ..DeviceOptions::default()
    };
    let mut model =
        DeviceModel::load(Cuda::new().expect("cuda"), path, &options).expect("load device model");

    let mut prompt_logits = Vec::new();
    let mut taps = Vec::new();
    for (index, &token) in PROMPT.iter().enumerate() {
        if index + 1 == PROMPT.len() {
            let (logits, captured) = model
                .forward_token_with_taps(token)
                .expect("prompt forward with taps");
            prompt_logits = logits;
            taps = captured;
        } else {
            prompt_logits = model.forward_token(token).expect("prompt forward");
        }
    }

    let mut greedy_logits = Vec::with_capacity(GREEDY_STEPS);
    let mut greedy_tokens = Vec::with_capacity(GREEDY_STEPS);
    let mut logits = prompt_logits.clone();
    for _ in 0..GREEDY_STEPS {
        let next = argmax(&logits) as u32;
        greedy_tokens.push(next);
        logits = model.forward_token(next).expect("greedy forward");
        greedy_logits.push(logits.clone());
    }
    model.reset().expect("reset");

    let started = Instant::now();
    let mut argmax_tokens = Vec::with_capacity(TIMED_STEPS);
    for index in 0..TIMED_STEPS {
        let token = (1000 + index * 37) as u32;
        argmax_tokens.push(
            model
                .forward_token_argmax(token)
                .expect("timed argmax forward"),
        );
    }
    let seconds = started.elapsed().as_secs_f64();
    model.reset().expect("reset");

    let prefill_logits = model.prefill(&PROMPT).expect("prefill");
    let prefill_decision = model.last_prefill().clone();
    model.reset().expect("reset");

    let (generated, stats) = through_generator(model);
    Run {
        prompt_logits,
        greedy_logits,
        greedy_tokens,
        argmax_tokens,
        taps,
        prefill_logits,
        prefill_decision,
        generated,
        stats,
        seconds,
    }
}

fn assert_bits_eq(actual: &[f32], expected: &[f32], what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: length mismatch");
    if let Some(index) = actual
        .iter()
        .zip(expected)
        .position(|(a, b)| a.to_bits() != b.to_bits())
    {
        panic!(
            "{what}: bit mismatch at {index}: {:?} != {:?}",
            actual[index].to_bits(),
            expected[index].to_bits()
        );
    }
}

fn assert_rows_bits_eq(actual: &[Vec<f32>], expected: &[Vec<f32>], what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: row count mismatch");
    for (index, (a, b)) in actual.iter().zip(expected).enumerate() {
        assert_bits_eq(a, b, &format!("{what}[{index}]"));
    }
}

fn device_or_skip() -> Option<Cuda> {
    match Cuda::new() {
        Ok(cuda) => Some(cuda),
        Err(error) if error.is_unavailable() => {
            mantle_testkit::skip!("skipping graph replay parity: {error}");
            None
        }
        Err(error) => panic!("CUDA device exists but initialization failed: {error}"),
    }
}

#[test]
fn quantized_ffn_graph_replay_matches_direct() {
    let _gpu_guard = mantle_testkit::gpu_lock();
    let _guard = GPU_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let path = PathBuf::from(MODEL_PATH);
    if !path.exists() {
        mantle_testkit::skip!(
            "skipping graph replay parity: model {} does not exist",
            path.display()
        );
        return;
    }
    let Some(probe) = device_or_skip() else {
        return;
    };
    drop(probe);

    let on = run_model(&path, true);
    let off = run_model(&path, false);

    assert_bits_eq(&on.prompt_logits, &off.prompt_logits, "prompt logits");
    assert_rows_bits_eq(&on.greedy_logits, &off.greedy_logits, "greedy logits");
    assert_eq!(on.greedy_tokens, off.greedy_tokens, "greedy token ids");
    assert_eq!(
        on.argmax_tokens, off.argmax_tokens,
        "forward_token_argmax token ids"
    );
    assert_rows_bits_eq(&on.taps, &off.taps, "forward_token_with_taps taps");
    assert_bits_eq(&on.prefill_logits, &off.prefill_logits, "prefill logits");
    assert_eq!(
        on.prefill_decision, off.prefill_decision,
        "last_prefill decision"
    );
    assert_eq!(
        on.generated, off.generated,
        "generator output before and after reset"
    );

    assert!(
        on.stats.graph_launches > 0,
        "graph-on run never launched a graph: {:?}",
        on.stats
    );
    assert!(
        on.stats.fallback_reasons.is_empty(),
        "graph-on run fell back: {:?}",
        on.stats.fallback_reasons
    );
    assert_eq!(
        off.stats.graph_launches, 0,
        "graph-off run launched a graph: {:?}",
        off.stats
    );
    assert!(
        off.stats.direct_launches > 0,
        "graph-off run never launched directly: {:?}",
        off.stats
    );
    assert!(
        off.stats.fallback_reasons.is_empty(),
        "graph-off run recorded a fallback: {:?}",
        off.stats.fallback_reasons
    );

    eprintln!(
        "Qwen3-0.6B.k4 graph-on: {TIMED_STEPS} argmax steps {:.3}s ({:.1} tok/s), \
         {} graph launches, {} direct launches, {} fallbacks; graph-off: {:.3}s ({:.1} tok/s), \
         {} direct launches",
        on.seconds,
        TIMED_STEPS as f64 / on.seconds,
        on.stats.graph_launches,
        on.stats.direct_launches,
        on.stats.fallback_reasons.len(),
        off.seconds,
        TIMED_STEPS as f64 / off.seconds,
        off.stats.direct_launches,
    );
}
